//! The recording pill (`_StatusOsd`): a frameless slint window with the
//! title [`TITLE`]. Hyprland window rules (see `hyprland.rs`) make it float,
//! pin to every workspace and take no focus; `app.rs` places it through
//! Hyprland IPC after it maps. Dragging follows the cursor over IPC (the
//! compositor would focus the pill at the end of a system move).
//!
//! slint owns the main thread: [`run_loop`] blocks there, and the other
//! functions post work to it from any thread.

use std::cell::RefCell;
use std::time::Duration;

use slint::{ComponentHandle, Timer, TimerMode};

use super::hypripc;

/// Window title the Hyprland rules and IPC calls match on.
pub const TITLE: &str = "wl-dictate-osd";
/// Pill drag: follow the cursor at ~60 Hz.
const DRAG_STEP: Duration = Duration::from_millis(16);

slint::slint! {
    #[edition = "1.19"]
    export component Pill inherits Window {
        title: "wl-dictate-osd";
        no-frame: true;
        always-on-top: true;
        background: transparent;
        in property <string> label;
        callback pressed();
        callback released();
        Rectangle {
            background: rgba(18, 18, 22, 235);
            border-radius: 14px;
            HorizontalLayout {
                padding-left: 16px;
                padding-right: 16px;
                padding-top: 7px;
                padding-bottom: 7px;
                Text {
                    text: root.label;
                    color: rgb(232, 232, 240);
                    font-size: 13px;
                    font-weight: 600;
                }
            }
            TouchArea {
                pointer-event(e) => {
                    if (e.button == PointerEventButton.left) {
                        if (e.kind == PointerEventKind.down) { root.pressed(); }
                        if (e.kind == PointerEventKind.up) { root.released(); }
                    }
                }
            }
        }
    }
}

/// Pill drag in progress: grab offset inside the pill, last position set.
struct Drag {
    grab: (i64, i64),
    at: (i64, i64),
    _timer: Timer,
}

thread_local! {
    static PILL: RefCell<Option<Pill>> = const { RefCell::new(None) };
    static DRAG: RefCell<Option<Drag>> = const { RefCell::new(None) };
}

fn drag_step() {
    DRAG.with_borrow_mut(|d| {
        let Some(d) = d else { return };
        let Some(cursor) = hypripc::cursor_position() else {
            return;
        };
        let at = (cursor.0 - d.grab.0, cursor.1 - d.grab.1);
        if at != d.at && hypripc::move_window(TITLE, at.0, at.1) {
            d.at = at;
        }
    });
}

fn drag_start() {
    let (Some(cursor), Some(at)) = (hypripc::cursor_position(), hypripc::window_position(TITLE))
    else {
        return; // not Hyprland: no drag
    };
    let timer = Timer::default();
    timer.start(TimerMode::Repeated, DRAG_STEP, drag_step);
    let grab = (cursor.0 - at.0, cursor.1 - at.1);
    DRAG.with_borrow_mut(|d| {
        *d = Some(Drag {
            grab,
            at,
            _timer: timer,
        })
    });
}

fn drag_end() {
    if DRAG.with_borrow(Option::is_none) {
        return;
    }
    drag_step();
    DRAG.with_borrow_mut(|d| *d = None);
    // The click focused the pill: hand focus back to the app dictated into.
    hypripc::refocus_previous(TITLE);
}

fn make_pill() -> Result<Pill, slint::PlatformError> {
    let pill = Pill::new()?;
    pill.on_pressed(drag_start);
    pill.on_released(drag_end);
    Ok(pill)
}

fn with_pill(f: impl FnOnce(&Pill)) {
    PILL.with_borrow_mut(|slot| {
        if slot.is_none() {
            *slot = make_pill().ok();
        }
        if let Some(p) = slot.as_ref() {
            f(p);
        }
    });
}

/// Show the pill with `label` (creates the window on first use).
pub fn show(label: String) {
    let _ = slint::invoke_from_event_loop(move || {
        with_pill(|p| {
            p.set_label(label.into());
            let _ = p.show();
        });
    });
}

pub fn hide() {
    let _ = slint::invoke_from_event_loop(|| {
        DRAG.with_borrow_mut(|d| *d = None);
        PILL.with_borrow(|p| {
            if let Some(p) = p {
                let _ = p.hide();
            }
        });
    });
}

/// Drop the window (`ui.osd` turned off).
pub fn destroy() {
    let _ = slint::invoke_from_event_loop(|| {
        DRAG.with_borrow_mut(|d| *d = None);
        PILL.with_borrow_mut(|p| *p = None);
    });
}

/// Run the UI loop on the calling (main) thread until [`quit`].
pub fn run_loop() -> Result<(), slint::PlatformError> {
    slint::run_event_loop_until_quit()
}

pub fn quit() {
    let _ = slint::quit_event_loop();
}
