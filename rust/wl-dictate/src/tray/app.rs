//! The tray's app thread: owns the config, the worker and the tray item;
//! one loop over [`Msg`]s replaces Qt's event loop and timers
//! (`DictationTrayApp`). Rules live in `core.rs`; this file performs the
//! effects they return.

use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use ksni::blocking::{Handle, TrayMethods};
use wldictate_core::config::raw::Map;
use wldictate_core::ipc;
use wldictate_io::config_file::{self, legacy_paths, socket_path};

use super::core::{Act, Core, Mode};
use super::item::TrayItem;
use super::menu::{self, Action, Device};
use super::msg::{Child, Msg};
use super::pill::Pill;
use super::wlog::WorkerLog;
use super::worker::Worker;
use super::{hyprland, mic, socket, toast, view};

/// How often the idle auto-stop is checked while dictating.
const IDLE_POLL: Duration = Duration::from_millis(100);
/// Nothing is due: wake rarely.
const QUIET_POLL: Duration = Duration::from_secs(5);

pub struct App {
    pub tx: Sender<Msg>,
    rx: Receiver<Msg>,
    pub core: Core,
    pub config: Map,
    pub worker: Option<Worker>,
    serial: u64,
    pub log: WorkerLog,
    item: Option<Handle<TrayItem>>,
    pub devices: Vec<Device>,
    pub pill: Pill,
    restart_at: Option<Instant>,
    pub children: [bool; 2],
    socket: Option<std::path::PathBuf>,
}

impl App {
    pub fn new(tx: Sender<Msg>, rx: Receiver<Msg>, ui_ok: bool) -> Self {
        let loaded = config_file::load(&legacy_paths());
        for w in &loaded.warnings {
            eprintln!("config: {w}");
        }
        let core = Core::new(view::live(&loaded.config), Instant::now());
        let pill = Pill::new(ui_ok && view::flag(&loaded.config, "ui.osd"));
        Self {
            tx,
            rx,
            core,
            config: loaded.config,
            worker: None,
            serial: 0,
            log: WorkerLog::new(),
            item: None,
            devices: vec![],
            pill,
            restart_at: None,
            children: [false; 2],
            socket: None,
        }
    }

    pub fn run(mut self) -> i32 {
        match socket::listen(&socket_path(), self.tx.clone()) {
            Ok(p) => self.socket = Some(p),
            Err(e) => eprintln!("Could not start socket listener: {e}"),
        }
        if self.pill.enabled {
            hyprland::ensure_osd_rules();
        }
        hyprland::ensure_binds(view::flag(&self.config, "contextual.enabled"));
        self.devices = mic::devices();
        match TrayItem::new(self.tx.clone()).spawn() {
            Ok(h) => self.item = Some(h),
            Err(e) => eprintln!("could not register the tray icon: {e}"),
        }
        self.redraw();
        self.prewarm();
        while self.step() {}
        self.cleanup();
        0
    }

    /// Handle one message (or a timeout); false to quit.
    fn step(&mut self) -> bool {
        match self.rx.recv_timeout(self.wait()) {
            Ok(msg) => {
                if !self.handle(msg) {
                    return false;
                }
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return false,
        }
        self.tick();
        true
    }

    fn wait(&self) -> Duration {
        let base = if self.core.is_dictating() {
            IDLE_POLL
        } else {
            QUIET_POLL
        };
        let now = Instant::now();
        [self.restart_at, self.pill.next_deadline()]
            .into_iter()
            .flatten()
            .map(|t| t.saturating_duration_since(now))
            .fold(base, Duration::min)
    }

    fn tick(&mut self) {
        let now = Instant::now();
        if self.restart_at.is_some_and(|t| t <= now) {
            self.restart_at = None;
            if self.core.restart_due() {
                self.ensure_worker();
            }
        }
        self.pill.tick(now, &self.config);
        let acts = self.core.tick(now);
        self.perform(acts);
    }

    fn handle(&mut self, msg: Msg) -> bool {
        let now = Instant::now();
        match msg {
            Msg::Event(serial, ev) if serial == self.serial => {
                let acts = self.core.on_event(&ev, now);
                self.perform(acts);
            }
            Msg::Exit(serial, code) if serial == self.serial => {
                self.worker = None;
                let acts = self.core.on_exit(code, now);
                self.perform(acts);
            }
            Msg::Verb(v) => self.verb(&v),
            Msg::Action(a) => return self.action(a),
            Msg::ChildExited(kind) => self.child_exited(kind),
            Msg::Signal => return false,
            Msg::Event(..) | Msg::Exit(..) => {} // a worker we already replaced
        }
        true
    }

    /// A toggle-socket verb (`_socket_ready`).
    fn verb(&mut self, verb: &str) {
        let acts = match verb {
            "toggle" => self.core.toggle(Mode::Standard),
            "toggle-contextual" => self.core.toggle(Mode::Contextual),
            "hold-start" => self.core.hold_start(Mode::Standard),
            "hold-start-contextual" => self.core.hold_start(Mode::Contextual),
            "hold-stop" => self.core.hold_stop(),
            _ => return,
        };
        self.perform(acts);
    }

    fn action(&mut self, action: Action) -> bool {
        match action {
            Action::Toggle(m) => {
                let acts = self.core.toggle(m);
                self.perform(acts);
            }
            Action::Apply(path, value) => self.apply_change(&path, value),
            Action::SetWake(on) => self.set_wake_word(on),
            Action::SetDevice(i) => self.set_input_device(i),
            Action::ReloadDevices | Action::RestartService => super::spawn::restart_service(),
            Action::OpenSettings => self.open_settings(),
            Action::OpenWordFix => self.open_word_fix(),
            Action::OpenLog => super::spawn::open_path(&self.log.path()),
            Action::Quit => return false,
        }
        true
    }

    pub fn perform(&mut self, acts: Vec<Act>) {
        for act in acts {
            match act {
                Act::Notify(t) => toast(&t),
                Act::Log(t) => self.log.write(&t),
                Act::Start { mode, hold } => self.start_dictation(mode, hold),
                Act::SendStop => {
                    let _ = self.send(&ipc::format_command("stop", None, None, None));
                }
                Act::SendQuit => {
                    if self
                        .send(&ipc::format_command("quit", None, None, None))
                        .is_err()
                    {
                        let acts = self.core.quit_failed();
                        self.perform(acts);
                    }
                }
                Act::Cue(kind) => super::spawn::play_cue(kind),
                Act::RestartAfter(d) => self.restart_at = Some(Instant::now() + d),
                Act::RestartNow => self.ensure_worker(),
                Act::Redraw => self.redraw(),
            }
        }
    }

    pub fn send(&self, line: &str) -> Result<(), String> {
        match &self.worker {
            Some(w) => w.send(line),
            None => Err("dictation worker is not running".into()),
        }
    }

    fn prewarm(&mut self) {
        let stamp = super::timestamp();
        self.log
            .write(&format!("\n--- worker prewarm at {stamp} ---\n"));
        self.ensure_worker();
    }

    pub fn ensure_worker(&mut self) {
        if self.worker.as_ref().is_some_and(Worker::is_alive) {
            return;
        }
        self.serial += 1;
        match Worker::spawn(self.serial, self.tx.clone(), &self.log) {
            Ok(w) => {
                self.worker = Some(w);
                self.core.spawned(Instant::now());
            }
            Err(e) => self.log.write(&format!("worker restart failed: {e}\n")),
        }
    }

    fn start_dictation(&mut self, mode: Mode, hold: bool) {
        if self.core.is_dictating() {
            return;
        }
        let (resolved, changed) = mic::resolve_start_device(&mut self.config);
        if changed {
            self.save_config();
        }
        let dev = match resolved {
            Ok(d) => d,
            Err(msg) => return toast(msg),
        };
        let stamp = super::timestamp();
        self.log.write(&format!(
            "\n--- dictation started ({}) at {stamp} (device {}: {}) ---\n",
            mode.as_str(),
            dev.idx,
            dev.name
        ));
        let was_ready = self.core.worker_ready;
        self.ensure_worker();
        let idx = dev.idx.to_string();
        let line = ipc::format_command("start", Some(&idx), Some(&dev.name), Some(mode.as_str()));
        if let Err(e) = self.send(&line) {
            return toast(&format!("Failed to start dictation: {e}"));
        }
        let acts = self
            .core
            .started(mode, hold, was_ready, dev.notice, Instant::now());
        self.perform(acts);
    }

    /// Icon, tooltip, menu and pill follow the core state.
    pub fn redraw(&mut self) {
        let state = view::menu_state(&self.config, &self.core, &self.devices);
        let (tip, active) = (
            view::tooltip(&self.config, &self.core),
            self.core.is_dictating(),
        );
        if let Some(h) = &self.item {
            h.update(|t| {
                t.entries = menu::build(&state);
                t.tooltip = tip;
                t.active = active;
            });
        }
        match self.core.active_mode {
            Some(mode) => self.pill.show(mode, Instant::now()),
            None => {
                if self.pill.hide(&mut self.config) {
                    self.save_config();
                }
            }
        }
    }

    pub fn save_config(&self) {
        if let Err(e) = config_file::save(&self.config) {
            eprintln!("could not save config: {e}");
        }
    }

    fn child_exited(&mut self, kind: Child) {
        self.children[kind as usize] = false;
        self.reload_from_disk();
    }

    /// `cleanup`: stop dictating, quit the worker, free the socket.
    fn cleanup(&mut self) {
        self.core.shutting_down = true;
        let acts = self.core.stop();
        self.perform(acts);
        if let Some(p) = self.socket.take() {
            let _ = std::fs::remove_file(p);
        }
        if let Some(w) = self.worker.take() {
            w.stop();
        }
        self.log.close();
        if let Some(h) = self.item.take() {
            h.shutdown().wait();
        }
        self.pill.destroy();
    }
}
