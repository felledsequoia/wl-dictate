//! System I/O for wl-dictate, loaded from Python as `wldictate_io`.
//!
//! Step 2 of docs/rust-rewrite.md: the parts that touch the system move to
//! Rust one by one, each behind a thin Python wrapper.
//!
//! `notify`: desktop notifications over D-Bus (org.freedesktop.Notifications)
//! instead of starting a `notify-send` process per toast.

use std::sync::{Condvar, Mutex};
use std::thread;
use std::time::Duration;

use notify_rust::{Notification, Timeout};
use pyo3::prelude::*;

/// App name the notification server shows and groups by.
const APP_NAME: &str = "wl-dictate";
/// Default title, same as the Python version.
const DEFAULT_TITLE: &str = "Dictation Tool";
/// Default display time, same as the Python version.
const DEFAULT_TIMEOUT_MS: u32 = 3000;

/// Toasts still being sent. A short-lived process (`wl-dictate --toggle`)
/// calls `flush` at exit so its last toast is not killed with it.
static PENDING: Mutex<usize> = Mutex::new(0);
static PENDING_DONE: Condvar = Condvar::new();

fn pending_add(delta: isize) {
    let mut n = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    *n = n.saturating_add_signed(delta);
    if *n == 0 {
        PENDING_DONE.notify_all();
    }
}

/// Wait until every toast is sent or `timeout` passes. True when none is left.
fn wait_pending(timeout: Duration) -> bool {
    let n = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let (n, _) = PENDING_DONE
        .wait_timeout_while(n, timeout, |n| *n > 0)
        .unwrap_or_else(|e| e.into_inner());
    *n == 0
}

/// Build the notification. Separate from sending so it can be tested
/// without a D-Bus session.
fn build(message: &str, title: &str, timeout_ms: u32) -> Notification {
    let mut n = Notification::new();
    n.appname(APP_NAME)
        .summary(title)
        .body(message)
        .timeout(Timeout::Milliseconds(timeout_ms));
    n
}

/// Show a desktop notification. Returns at once: the D-Bus call runs on its
/// own thread. Best effort: no session bus or no notification server means
/// no toast, never an error (the caller is often the Qt main thread).
#[pyfunction]
#[pyo3(signature = (message, *, title = DEFAULT_TITLE, timeout_ms = DEFAULT_TIMEOUT_MS))]
fn notify(message: &str, title: &str, timeout_ms: u32) {
    let n = build(message, title, timeout_ms);
    pending_add(1);
    let spawned = thread::Builder::new()
        .name("wl-dictate-notify".into())
        .spawn(move || {
            let _ = n.show(); // best effort, see above
            pending_add(-1);
        });
    if spawned.is_err() {
        pending_add(-1); // thread limit reached: skip this toast
    }
}

/// Wait up to `timeout_ms` for toasts still being sent. Returns True when
/// none is left. The GIL is released while waiting.
#[pyfunction]
#[pyo3(signature = (timeout_ms = 1000))]
fn flush(py: Python<'_>, timeout_ms: u64) -> bool {
    py.detach(|| wait_pending(Duration::from_millis(timeout_ms)))
}

#[pymodule]
fn wldictate_io(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(notify, m)?)?;
    m.add_function(wrap_pyfunction!(flush, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_sets_all_fields() {
        let n = build("hello", "Title", 1500);
        assert_eq!(n.appname, APP_NAME);
        assert_eq!(n.summary, "Title");
        assert_eq!(n.body, "hello");
        assert_eq!(n.timeout, Timeout::Milliseconds(1500));
    }

    #[test]
    fn wait_pending_returns_when_counter_drops_or_times_out() {
        assert!(wait_pending(Duration::ZERO));
        pending_add(1);
        assert!(!wait_pending(Duration::from_millis(20)));
        let t = thread::spawn(|| {
            thread::sleep(Duration::from_millis(30));
            pending_add(-1);
        });
        assert!(wait_pending(Duration::from_secs(5)));
        t.join().unwrap();
    }
}
