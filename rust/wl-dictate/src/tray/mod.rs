//! The tray: default mode of `wl-dictate` (`wldictate/tray.py`,
//! `tray_menu.py`, `osd.py`). StatusNotifierItem over D-Bus (ksni), the
//! recording pill in slint, the worker as this same executable with
//! `--worker`.
//!
//! Threads: main runs the slint loop (the pill); `app` owns all state and
//! reacts to [`msg::Msg`]s; ksni, the toggle socket, the worker relay and
//! monitor, and the signal waiter each feed that one channel.

mod app;
mod apply;
mod backoff;
pub(crate) mod binds;
mod core;
mod events;
mod hypripc;
mod hyprland;
mod item;
mod menu;
mod mic;
mod msg;
mod notices;
mod osd;
mod pill;
mod schema;
mod socket;
mod spawn;
mod update;
mod view;
mod wlog;
mod worker;

use std::process::ExitCode;
use std::sync::mpsc::{Sender, channel};
use std::thread;

use wldictate_io::config_file::{APP_NAME, runtime_dir};
use wldictate_io::notify::{DEFAULT_TIMEOUT_MS, DEFAULT_TITLE, flush, notify};
use wldictate_io::single_instance::already_running;

use msg::Msg;

/// A desktop toast.
pub fn toast(message: &str) {
    notify(message, DEFAULT_TITLE, DEFAULT_TIMEOUT_MS);
}

/// `time.strftime("%Y-%m-%d %H:%M:%S")` in local time.
pub fn timestamp() -> String {
    // SAFETY: localtime_r and strftime write only into the buffers given.
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&now, &mut tm);
        let mut buf = [0u8; 32];
        let n = libc::strftime(
            buf.as_mut_ptr().cast(),
            buf.len(),
            c"%Y-%m-%d %H:%M:%S".as_ptr(),
            &tm,
        );
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }
}

/// Block SIGINT/SIGTERM in every thread (call before spawning any), and
/// wait for them on one thread that posts [`Msg::Signal`].
fn forward_signals(tx: Sender<Msg>) -> std::io::Result<()> {
    // SAFETY: plain sigset / pthread_sigmask / sigwait calls on a local set.
    let set = unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    };
    thread::Builder::new()
        .name("signals".into())
        .spawn(move || {
            let mut sig = 0;
            // SAFETY: `set` is the blocked set above.
            unsafe { libc::sigwait(&set, &mut sig) };
            let _ = tx.send(Msg::Signal);
        })?;
    Ok(())
}

/// Become the program an update just put in place: same process, so systemd
/// (or whoever started the tray) notices nothing. Returns only on failure.
fn relaunch(exe: &std::path::Path) -> ExitCode {
    use std::os::unix::process::CommandExt;
    let e = std::process::Command::new(exe)
        .env(update::UPDATED_FROM_ENV, update::VERSION)
        .exec();
    eprintln!("wl-dictate: restart after the update: {e}");
    ExitCode::FAILURE
}

/// The version an update replaced, once: helpers must not inherit it.
fn take_updated_from() -> Option<String> {
    let from = std::env::var(update::UPDATED_FROM_ENV).ok()?;
    // SAFETY: start of the tray's `main`; no other thread exists yet.
    unsafe { std::env::remove_var(update::UPDATED_FROM_ENV) };
    Some(from)
}

pub fn main() -> ExitCode {
    let updated_from = take_updated_from();
    let lock = runtime_dir().join(format!("{APP_NAME}.lock"));
    match already_running(&lock.to_string_lossy()) {
        Ok(true) => {
            eprintln!("wl-dictate is already running.");
            return ExitCode::SUCCESS;
        }
        Ok(false) => {}
        Err(e) => {
            eprintln!("wl-dictate: instance lock {}: {e}", lock.display());
            return ExitCode::FAILURE;
        }
    }
    let (tx, rx) = channel();
    if let Err(e) = forward_signals(tx.clone()) {
        eprintln!("wl-dictate: signal thread: {e}");
        return ExitCode::FAILURE;
    }
    if let Some(from) = updated_from {
        toast(&format!("Updated from {from} to {}", update::VERSION));
    }
    // slint's platform must be created on this (main) thread.
    let ui_ok = slint::BackendSelector::new()
        .backend_name("winit".into())
        .renderer_name("software".into())
        .select()
        .is_ok();
    let app = thread::Builder::new().name("app".into()).spawn(move || {
        let relaunch = app::App::new(tx, rx, ui_ok).run();
        osd::quit();
        relaunch
    });
    let Ok(app) = app else {
        return ExitCode::FAILURE;
    };
    if ui_ok && osd::run_loop().is_err() {
        eprintln!("wl-dictate: pill window system failed; running without it");
    }
    let ended = app.join();
    flush(std::time::Duration::from_secs(1));
    match ended {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(exe)) => relaunch(&exe),
        Err(_) => ExitCode::FAILURE,
    }
}
