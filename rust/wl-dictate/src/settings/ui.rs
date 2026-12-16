//! The slint side of the settings window: renders `Form` pages into the
//! `SettingsWindow` component and forwards its callbacks to the form.

use std::cell::{Cell, RefCell};
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use slint::winit_030::{EventResult, WinitWindowAccessor, winit};
use slint::{ComponentHandle, ModelRc, SharedString, VecModel};
use wldictate_core::config::defaults;
use wldictate_engines::gpus::{DRM, NVIDIA_INFO, list_gpus};
use wldictate_io::audio::list_inputs;
use wldictate_io::config_file::{config_path, load_from, state_dir};

use super::form::{Dynamic, Effect, Files, Form, SaveResult};
use super::keymap::{Capture, Held, capture, capture_keysym};
use super::view::{GroupView, PageView, RowView};

slint::include_modules!();

/// Qt's application name in the Python app (Wayland app id).
pub const APP_ID: &str = "wl-dictate";
/// Set to print the first-frame time on stderr.
const TIMING_ENV: &str = "WLD_UI_TIMING";
/// Start on this page (0-based sidebar index); for screenshot runs.
const PAGE_ENV: &str = "WLD_SETTINGS_PAGE";

fn shared(items: Vec<String>) -> ModelRc<SharedString> {
    ModelRc::new(VecModel::from(
        items
            .into_iter()
            .map(SharedString::from)
            .collect::<Vec<_>>(),
    ))
}

fn row(r: RowView) -> Row {
    Row {
        id: r.id,
        kind: r.kind.into(),
        label: r.label.into(),
        help: r.help.into(),
        text: r.text.into(),
        on: r.on,
        choices: shared(r.choices),
        index: r.index,
        placeholder: r.placeholder.into(),
        secret: r.secret,
        caption: r.caption.into(),
    }
}

fn group(g: GroupView) -> Group {
    let rows: Vec<Row> = g.rows.into_iter().map(row).collect();
    Group {
        title: g.title.into(),
        plain: g.plain,
        rows: ModelRc::new(VecModel::from(rows)),
    }
}

/// Input devices by name, deduplicated, in index order.
fn input_device_names() -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (_, name, _) in list_inputs() {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

fn dynamic() -> Dynamic {
    let gpus = list_gpus(std::path::Path::new(DRM), std::path::Path::new(NVIDIA_INFO));
    Dynamic {
        devices: input_device_names(),
        gpus: gpus.iter().map(|g| (g.pci.clone(), g.label())).collect(),
    }
}

type Shared = Rc<RefCell<Form>>;

thread_local! {
    /// The hotkey field the capture overlay is filling.
    static CAPTURING: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Tell the tray (stdout, one JSON line) that capture started or ended:
/// it lifts its own binds meanwhile so they cannot swallow the key.
fn report_capture(on: bool) {
    println!("{}", serde_json::json!({ "event": "capture", "on": on }));
}

fn end_capture(win: &SettingsWindow) {
    CAPTURING.with(|c| c.set(None));
    win.set_capture_open(false);
    win.invoke_refocus();
    report_capture(false);
}

fn on_key(win: &SettingsWindow, form: &Shared, text: &str, held: Held) {
    finish_capture(win, form, || capture(text, held));
}

/// While the overlay is capturing, act on one interpreted press; `press`
/// runs only then.
fn finish_capture(win: &SettingsWindow, form: &Shared, press: impl FnOnce() -> Capture) {
    let Some(id) = CAPTURING.with(Cell::get) else {
        return;
    };
    let combo = match press() {
        Capture::Ignore => return,
        Capture::Cancel => None,
        Capture::Off => Some(String::new()),
        Capture::Combo(c) => Some(c),
    };
    end_capture(win);
    if let Some(combo) = combo {
        let effect = form.borrow_mut().hotkey_captured(id, &combo);
        apply(win, form, effect);
    }
}

fn held_from(mods: winit::keyboard::ModifiersState) -> Held {
    Held {
        ctrl: mods.control_key(),
        alt: mods.alt_key(),
        shift: mods.shift_key(),
        meta: mods.super_key(),
    }
}

/// Keys winit has no name for (laptop hotkey rows: XF86NotificationCenter,
/// XF86PickupPhone, ...) reach winit as `Key::Unidentified(Xkb(keysym))`
/// with no text, and slint drops those before any callback runs. Read them
/// from the raw winit event instead, so "Set…" can capture them on any
/// compositor. Every event still propagates: slint ignores these anyway.
/// [IV][CA]
fn wire_raw_keys(win: &SettingsWindow, form: &Shared) {
    use winit::event::{ElementState, KeyEvent, WindowEvent};
    use winit::keyboard::{Key, ModifiersState, NativeKey};

    let (w, f) = (win.as_weak(), form.clone());
    let mods = Cell::new(ModifiersState::empty());
    win.window().on_winit_window_event(move |_, event| {
        match event {
            WindowEvent::ModifiersChanged(m) => mods.set(m.state()),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        logical_key: Key::Unidentified(NativeKey::Xkb(sym)),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                is_synthetic: false,
                ..
            } => {
                if let Some(win) = w.upgrade() {
                    let held = held_from(mods.get());
                    finish_capture(&win, &f, || capture_keysym(*sym, held));
                }
            }
            _ => {}
        }
        EventResult::Propagate
    });
}

fn render(win: &SettingsWindow, form: &Shared) {
    let view: PageView = form.borrow_mut().view(win.get_page() as usize);
    win.set_page_title(view.title.into());
    win.set_page_subtitle(view.subtitle.into());
    let groups: Vec<Group> = view.groups.into_iter().map(group).collect();
    win.set_groups(ModelRc::new(VecModel::from(groups)));
}

fn refresh_status(win: &SettingsWindow, form: &Shared) {
    let (text, can_save) = form.borrow().status();
    win.set_status(text.into());
    win.set_status_error(false);
    win.set_can_save(can_save);
}

fn open_path(path: &str) {
    let spawned = Command::new("xdg-open")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    if let Err(e) = spawned {
        eprintln!("wl-dictate: could not open {path}: {e}");
    }
}

/// Show the portal's file dialog off the UI thread; the answer comes back
/// through the window's `file-picked` callback.
fn browse(win: &SettingsWindow, start_dir: &str) {
    static OPEN: AtomicBool = AtomicBool::new(false);
    if OPEN.swap(true, Ordering::SeqCst) {
        return; // one dialog at a time (the portal request token is fixed)
    }
    let (weak, dir) = (win.as_weak(), start_dir.to_owned());
    let spawned = std::thread::Builder::new()
        .name("file-dialog".into())
        .spawn(move || {
            let answer = super::portal::choose_file(&dir);
            OPEN.store(false, Ordering::SeqCst);
            match answer {
                Ok(Some(path)) => {
                    let _ = weak.upgrade_in_event_loop(move |w| w.invoke_file_picked(path.into()));
                }
                Ok(None) => {}
                Err(e) => eprintln!("wl-dictate: file dialog: {e}"),
            }
        });
    if let Err(e) = spawned {
        OPEN.store(false, Ordering::SeqCst);
        eprintln!("wl-dictate: could not start the file dialog: {e}");
    }
}

fn apply(win: &SettingsWindow, form: &Shared, effect: Effect) {
    match effect {
        Effect::None => {}
        Effect::AskName => win.set_prompt_open(true),
        Effect::Rebuild => render(win, form),
        Effect::Open(path) => open_path(&path),
        Effect::Browse(dir) => browse(win, &dir),
        Effect::CaptureKey(id) => {
            CAPTURING.with(|c| c.set(Some(id)));
            win.set_capture_open(true);
            report_capture(true);
        }
    }
    refresh_status(win, form);
}

/// stdout line after each successful save (see `docs/rust-port-log.md`).
fn report_saved(saved: &super::save::Saved) {
    let line = serde_json::json!({
        "event": "saved",
        "changed": saved.changed,
        "restart": saved.restart,
    });
    println!("{line}");
}

fn on_save(win: &SettingsWindow, form: &Shared) {
    let result = form.borrow_mut().save(&config_path());
    match result {
        SaveResult::NothingToSave => {}
        SaveResult::Saved(saved) => {
            report_saved(&saved);
            refresh_status(win, form);
            win.set_status("Saved.".into());
        }
        SaveResult::Failed(msg) => {
            win.set_status(msg.into());
            win.set_status_error(true);
        }
    }
}

fn wire_edits(win: &SettingsWindow, form: &Shared) {
    let (w, f) = (win.as_weak(), form.clone());
    win.on_toggled(move |id, on| {
        f.borrow_mut().toggled(id, on);
        refresh_status(&w.unwrap(), &f);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_number_edited(move |id, t| {
        f.borrow_mut().number_edited(id, &t);
        refresh_status(&w.unwrap(), &f);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_number_commit(move |id, t| {
        let shown = f.borrow_mut().number_commit(id, &t);
        refresh_status(&w.unwrap(), &f);
        shown.into()
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_number_step(move |id, dir| {
        let shown = f.borrow_mut().number_step(id, dir);
        refresh_status(&w.unwrap(), &f);
        shown.into()
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_text_edited(move |id, t| {
        f.borrow_mut().text_edited(id, &t);
        refresh_status(&w.unwrap(), &f);
    });
}

fn wire_actions(win: &SettingsWindow, form: &Shared) {
    let (w, f) = (win.as_weak(), form.clone());
    win.on_chosen(move |id, i| {
        let effect = f.borrow_mut().chosen(id, i);
        apply(&w.unwrap(), &f, effect);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_pressed(move |id| {
        let effect = f.borrow_mut().pressed(id);
        apply(&w.unwrap(), &f, effect);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_prompt_accepted(move |name| {
        let effect = f.borrow_mut().add_profile(&name);
        apply(&w.unwrap(), &f, effect);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_file_picked(move |path| {
        let effect = f.borrow_mut().words_file_picked(&path);
        apply(&w.unwrap(), &f, effect);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_key_captured(move |text, ctrl, alt, shift, meta| {
        let held = Held {
            ctrl,
            alt,
            shift,
            meta,
        };
        on_key(&w.unwrap(), &f, &text, held);
    });
    let w = win.as_weak();
    win.on_capture_cancelled(move || end_capture(&w.unwrap()));
    let (w, f) = (win.as_weak(), form.clone());
    win.on_page_selected(move |page| {
        let w = w.unwrap();
        w.set_page(page);
        render(&w, &f);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_reset_page(move || {
        let w = w.unwrap();
        f.borrow_mut().reset_page(w.get_page() as usize);
        render(&w, &f);
        refresh_status(&w, &f);
    });
    let (w, f) = (win.as_weak(), form.clone());
    win.on_save(move || on_save(&w.unwrap(), &f));
    win.on_close_window(|| {
        let _ = slint::quit_event_loop();
    });
}

fn first_frame_timer(win: &SettingsWindow, t0: Instant) {
    if std::env::var_os(TIMING_ENV).is_none() {
        return;
    }
    let mut seen = false;
    let _ = win.window().set_rendering_notifier(move |state, _| {
        if matches!(state, slint::RenderingState::AfterRendering) && !seen {
            seen = true;
            eprintln!("first_frame_ms {:.1}", t0.elapsed().as_secs_f64() * 1e3);
        }
    });
}

fn lap(label: &str, t0: Instant) {
    if std::env::var_os(TIMING_ENV).is_some() {
        eprintln!("{label}_ms {:.1}", t0.elapsed().as_secs_f64() * 1e3);
    }
}

/// `wl-dictate --settings`: show the window until it is closed.
pub fn run() -> Result<(), slint::PlatformError> {
    let t0 = Instant::now();
    let original = load_from(&config_path(), &[]).config;
    let files = Files {
        config: config_path().display().to_string(),
        log: state_dir().join("worker.log").display().to_string(),
    };
    lap("config", t0);
    let dynamic = dynamic();
    lap("devices", t0);
    let form = Form::new(original, defaults::config(), &dynamic, files);
    let nav = form.nav();
    let form: Shared = Rc::new(RefCell::new(form));
    let win = SettingsWindow::new()?;
    lap("window_new", t0);
    slint::set_xdg_app_id(APP_ID)?;
    if let Some(page) = std::env::var(PAGE_ENV).ok().and_then(|p| p.parse().ok()) {
        win.set_page(page); // for screenshots of every page
    }
    win.set_nav(shared(nav));
    win.set_version(env!("CARGO_PKG_VERSION").into());
    wire_edits(&win, &form);
    wire_actions(&win, &form);
    wire_raw_keys(&win, &form);
    render(&win, &form);
    refresh_status(&win, &form);
    first_frame_timer(&win, t0);
    lap("shown", t0);
    win.show()?;
    slint::run_event_loop()
}
