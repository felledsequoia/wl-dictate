//! When the tray looks for, downloads and installs a new release
//! (`auto_update`). The download and its checks are in
//! `wldictate_engines::update`; the swap waits until nobody is dictating.

use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::thread;
use std::time::{Duration, Instant};

use wldictate_engines::update::{self, Release, Staged};

use super::app::App;
use super::msg::Msg;
use super::{toast, view};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Set for the restarted tray: the version it replaced.
pub const UPDATED_FROM_ENV: &str = "WL_DICTATE_UPDATED_FROM";
/// Leave login alone: the model loads and the network comes up first.
const FIRST_CHECK: Duration = Duration::from_secs(60);
const CHECK_EVERY: Duration = Duration::from_secs(24 * 3600);
/// After a failed look (offline, rate limit).
const RETRY: Duration = Duration::from_secs(3600);
/// No dictation for this long before an automatic restart.
const QUIET: Duration = Duration::from_secs(60);
/// The same after a click: only lets the last words get typed.
const QUIET_CLICKED: Duration = Duration::from_secs(3);

/// What the update thread found.
#[derive(Debug)]
pub enum News {
    UpToDate,
    Available(Release),
    Ready(Staged),
    /// The look itself failed.
    CheckFailed(String),
    /// The release exists but could not be downloaded or checked.
    StageFailed(Release, String),
}

#[derive(Debug)]
enum Phase {
    Idle,
    Working,
    Available(Release),
    Ready(Staged),
}

pub struct Updater {
    phase: Phase,
    next_check: Instant,
    /// The user clicked: answer with toasts, install without the long wait.
    clicked: bool,
    last_busy: Instant,
    /// This program's path, read before a swap can change it; `None` for
    /// builds that must not replace themselves.
    exe: Option<PathBuf>,
    /// Version already announced.
    told: Option<String>,
}

/// Release assets are x86_64; a cargo `target/` build is a developer's.
fn updatable(exe: &Path) -> bool {
    cfg!(target_arch = "x86_64")
        && !cfg!(debug_assertions)
        && !exe.components().any(|c| c.as_os_str() == "target")
}

fn work(known: Option<Release>, install: bool, exe: &Path) -> News {
    let release = match known.map_or_else(|| update::latest(VERSION), |r| Ok(Some(r))) {
        Ok(Some(r)) => r,
        Ok(None) => return News::UpToDate,
        Err(e) => return News::CheckFailed(e),
    };
    if !install {
        return News::Available(release);
    }
    match update::stage(&release, exe) {
        Ok(s) => News::Ready(s),
        Err(e) => News::StageFailed(release, e),
    }
}

impl Updater {
    pub fn new(now: Instant) -> Self {
        Self {
            phase: Phase::Idle,
            next_check: now + FIRST_CHECK,
            clicked: false,
            last_busy: now,
            exe: std::env::current_exe().ok().filter(|p| updatable(p)),
            told: None,
        }
    }

    /// The tray menu entry: label, and whether a click does anything.
    pub fn menu_label(&self) -> (String, bool) {
        match &self.phase {
            Phase::Idle => ("Check for Updates".into(), true),
            Phase::Working => ("Checking for Updates…".into(), false),
            Phase::Available(r) => (format!("Update to {}", r.version), true),
            Phase::Ready(s) => (format!("Restart to Update to {}", s.version), true),
        }
    }

    fn due(&self, now: Instant) -> bool {
        self.exe.is_some()
            && now >= self.next_check
            && matches!(self.phase, Phase::Idle | Phase::Available(_))
    }

    fn may_install(&self, mode: &str, busy: bool, now: Instant) -> bool {
        let quiet = if self.clicked { QUIET_CLICKED } else { QUIET };
        matches!(self.phase, Phase::Ready(_))
            && (self.clicked || mode == "install")
            && !busy
            && now.saturating_duration_since(self.last_busy) >= quiet
    }

    fn start(&mut self, known: Option<Release>, install: bool, tx: Sender<Msg>) {
        let Some(exe) = self.exe.clone() else { return };
        self.phase = Phase::Working;
        self.next_check = Instant::now() + CHECK_EVERY;
        let failed = tx.clone();
        let spawned = thread::Builder::new().name("update".into()).spawn(move || {
            let _ = tx.send(Msg::Update(work(known, install, &exe)));
        });
        if let Err(e) = spawned {
            let _ = failed.send(Msg::Update(News::CheckFailed(e.to_string())));
        }
    }

    /// Take the thread's answer; the toast to show, if any.
    fn news(&mut self, news: News, now: Instant) -> Option<String> {
        let clicked = self.clicked;
        // A click waits for its install; any other answer ends it.
        self.clicked = clicked && matches!(news, News::Ready(_));
        match news {
            News::UpToDate => {
                self.phase = Phase::Idle;
                clicked.then(|| format!("wl-dictate {VERSION} is the latest version."))
            }
            News::CheckFailed(e) => {
                eprintln!("update check: {e}");
                self.phase = Phase::Idle;
                self.next_check = now + RETRY;
                clicked.then(|| format!("Could not check for updates: {e}"))
            }
            News::Available(r) => {
                let text = format!(
                    "wl-dictate {} is out. Install it from the tray menu.",
                    r.version
                );
                self.offer(r, text, clicked)
            }
            News::StageFailed(r, e) => {
                eprintln!("update to {}: {e}", r.version);
                let text = format!("Could not update to {}: {e}", r.version);
                self.offer(r, text, clicked)
            }
            News::Ready(s) => {
                self.phase = Phase::Ready(s);
                None
            }
        }
    }

    /// Keep `r` in the menu; announce each version once, or after a click.
    fn offer(&mut self, r: Release, text: String, clicked: bool) -> Option<String> {
        let new = self.told.as_ref() != Some(&r.version);
        self.told = Some(r.version.clone());
        self.phase = Phase::Available(r);
        (new || clicked).then_some(text)
    }
}

impl App {
    fn update_mode(&self) -> String {
        view::text(&self.config, "auto_update").to_owned()
    }

    /// The menu entry: check now, download a known release, or install it.
    pub fn update_clicked(&mut self) {
        if self.updater.exe.is_none() {
            return toast("This build does not update itself.");
        }
        self.updater.clicked = true;
        let install = self.update_mode() == "install";
        match std::mem::replace(&mut self.updater.phase, Phase::Idle) {
            Phase::Idle => {
                toast("Checking for updates…");
                self.updater.start(None, install, self.tx.clone());
            }
            Phase::Available(r) => {
                toast(&format!("Downloading wl-dictate {}…", r.version));
                self.updater.start(Some(r), true, self.tx.clone());
            }
            busy @ (Phase::Working | Phase::Ready(_)) => self.updater.phase = busy,
        }
        self.redraw();
    }

    pub fn update_news(&mut self, news: News) {
        if let Some(text) = self.updater.news(news, Instant::now()) {
            toast(&text);
        }
        self.redraw();
    }

    /// Each tick: a due check, or the swap once nobody is dictating and no
    /// helper window is open. After the swap `relaunch` ends the loop.
    pub fn tick_update(&mut self, now: Instant) {
        let busy = self.core.is_dictating() || self.children.contains(&true);
        if busy {
            self.updater.last_busy = now;
        }
        let mode = self.update_mode();
        if mode != "off" && self.updater.due(now) {
            self.updater.start(None, mode == "install", self.tx.clone());
            self.redraw();
        }
        if self.updater.may_install(&mode, busy, now) {
            self.install_update();
        }
    }

    fn install_update(&mut self) {
        let Phase::Ready(staged) = std::mem::replace(&mut self.updater.phase, Phase::Idle) else {
            return;
        };
        self.updater.clicked = false;
        let version = staged.version.clone();
        match staged.install() {
            Ok(()) => {
                eprintln!("updated {VERSION} -> {version}; restarting");
                self.relaunch = self.updater.exe.clone();
            }
            Err(e) => {
                eprintln!("update to {version}: {e}");
                toast(&format!("Could not update to {version}: {e}"));
                self.redraw();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn updater(now: Instant) -> Updater {
        let mut u = Updater::new(now);
        u.exe = Some("/x/wl-dictate".into());
        u
    }

    #[test]
    fn cargo_builds_never_replace_themselves() {
        assert!(!updatable(Path::new("/p/target/release/wl-dictate")));
        assert_eq!(
            updatable(Path::new("/h/.local/bin/wl-dictate")),
            !cfg!(debug_assertions)
        );
    }

    #[test]
    fn checks_are_spaced_and_failures_retry_sooner() {
        let t0 = Instant::now();
        let mut u = updater(t0);
        assert!(!u.due(t0) && u.due(t0 + FIRST_CHECK));
        u.next_check = t0 + CHECK_EVERY;
        assert_eq!(u.news(News::CheckFailed("offline".into()), t0), None);
        assert!(!u.due(t0) && u.due(t0 + RETRY));
        u.phase = Phase::Working;
        assert!(!u.due(t0 + CHECK_EVERY));
        u.phase = Phase::Idle;
        u.exe = None;
        assert!(!u.due(t0 + CHECK_EVERY));
    }

    #[test]
    fn a_click_always_gets_an_answer() {
        let t0 = Instant::now();
        let mut u = updater(t0);
        assert_eq!(u.news(News::UpToDate, t0), None);
        u.clicked = true;
        assert!(u.news(News::UpToDate, t0).unwrap().contains(VERSION));
        assert!(!u.clicked);
        u.clicked = true;
        let said = u.news(News::CheckFailed("offline".into()), t0);
        assert!(said.unwrap().contains("offline"));
    }
}
