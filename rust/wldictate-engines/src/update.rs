//! Self-update from GitHub releases: find the latest release, download its
//! binaries next to the running one, check them, swap them in. [SFT][REH]
//!
//! Trust: HTTPS to GitHub plus the sha256 GitHub lists for each asset (the
//! same trust as a download by hand). Nothing is replaced before the size
//! and sha256 match and the new program has run and named its version.

use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Map, Value};

use crate::addons::{Error, Pin, fetch};
use crate::http;

const API_URL: &str = "https://api.github.com/repos/felledsequoia/wl-dictate/releases/latest";
const ASSET_PREFIX: &str = "https://github.com/felledsequoia/wl-dictate/releases/download/";
/// Test hook: `<value>/latest.json` replaces the API, assets live under it.
const URL_ENV: &str = "WL_DICTATE_UPDATE_URL";
const API_TIMEOUT_S: f64 = 10.0;
const MAIN: &str = "wl-dictate";
const TOGGLE: &str = "wl-dictate-toggle";
/// A release asset larger than this is not ours.
const MAX_ASSET_BYTES: u64 = 512 << 20;
/// How long the new program gets to print its version.
const PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const PROBE_POLL: Duration = Duration::from_millis(20);
/// "Text file busy": a child forked meanwhile can hold the file for a moment.
const BUSY_TRIES: u32 = 10;
const BUSY_WAIT: Duration = Duration::from_millis(100);
const EXE_MODE: u32 = 0o755;

/// A published release this machine can install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Release {
    /// Without the tag's `v`.
    pub version: String,
    main: Pin,
    toggle: Option<Pin>,
}

/// A downloaded, checked release waiting next to the program it replaces.
#[derive(Debug)]
pub struct Staged {
    pub version: String,
    /// `(checked download, program it replaces)`; the main program is first.
    files: Vec<(PathBuf, PathBuf)>,
}

/// `v2.3.1` or `2.3.1` as numbers; anything else is not a release version.
fn parse_version(s: &str) -> Option<[u64; 3]> {
    let mut parts = s.strip_prefix('v').unwrap_or(s).split('.');
    let mut next = || {
        let p = parts.next()?;
        let digits = !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit());
        digits.then(|| p.parse().ok()).flatten()
    };
    let v = [next()?, next()?, next()?];
    parts.next().is_none().then_some(v)
}

fn pin(assets: &[Value], name: &str, prefix: &str) -> Result<Option<Pin>, String> {
    let Some(a) = assets.iter().find(|a| a["name"].as_str() == Some(name)) else {
        return Ok(None);
    };
    let sha = a["digest"].as_str().and_then(|d| d.strip_prefix("sha256:"));
    let sha = sha
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| format!("{name}: the release lists no sha256"))?;
    let url = a["browser_download_url"]
        .as_str()
        .filter(|u| u.starts_with(prefix))
        .ok_or_else(|| format!("{name}: unexpected download address"))?;
    let size = a["size"]
        .as_u64()
        .filter(|n| (1..=MAX_ASSET_BYTES).contains(n))
        .ok_or_else(|| format!("{name}: unexpected size"))?;
    Ok(Some(Pin {
        url: url.into(),
        sha256: sha.to_ascii_lowercase(),
        size,
    }))
}

/// The API reply as a [`Release`]; `None` when it is not newer than `current`.
fn parse(
    reply: &Map<String, Value>,
    current: &str,
    prefix: &str,
) -> Result<Option<Release>, String> {
    let tag = reply.get("tag_name").and_then(Value::as_str).unwrap_or("");
    let (Some(new), Some(cur)) = (parse_version(tag), parse_version(current)) else {
        return Err(format!("cannot compare versions {tag:?} and {current:?}"));
    };
    if new <= cur {
        return Ok(None);
    }
    let none = Vec::new();
    let assets = reply
        .get("assets")
        .and_then(Value::as_array)
        .unwrap_or(&none);
    let main = pin(assets, MAIN, prefix)?.ok_or_else(|| format!("{tag} has no {MAIN} file"))?;
    Ok(Some(Release {
        version: tag.trim_start_matches('v').into(),
        main,
        toggle: pin(assets, TOGGLE, prefix)?,
    }))
}

/// The latest release (no drafts or pre-releases), if newer than `current`.
pub fn latest(current: &str) -> Result<Option<Release>, String> {
    let (api, prefix) = match std::env::var(URL_ENV) {
        Ok(base) if !base.is_empty() => (format!("{base}/latest.json"), format!("{base}/")),
        _ => (API_URL.into(), ASSET_PREFIX.into()),
    };
    let reply = http::get_json(&api, API_TIMEOUT_S).map_err(|e| e.to_string())?;
    parse(&reply, current, &prefix)
}

/// `.<name>.update` next to `target`: same file system, so a rename swaps it.
fn staging_path(target: &Path) -> PathBuf {
    let name = target.file_name().unwrap_or_default().to_string_lossy();
    target.with_file_name(format!(".{name}.update"))
}

fn download(pin: &Pin, target: &Path) -> Result<PathBuf, String> {
    let dest = staging_path(target);
    let limit = pin.size;
    let mut progress = |name: &str, done: u64, _: u64| {
        if done > limit {
            return Err(Error::AddOn(format!("{name}: larger than announced")));
        }
        Ok(())
    };
    let mut sleep = |s: f64| {
        std::thread::sleep(Duration::from_secs_f64(s));
        Ok(())
    };
    fetch::download(pin, &dest, &mut progress, &mut sleep).map_err(|e| match e {
        Error::AddOn(m) => m,
        Error::Io(e) => e.to_string(),
        Error::Aborted => "aborted".into(),
    })?;
    let seal = || -> io::Result<()> {
        fs::set_permissions(&dest, fs::Permissions::from_mode(EXE_MODE))?;
        File::open(&dest)?.sync_all()
    };
    seal().map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(dest)
}

/// Run `<exe> --version`: proves it starts on this system (glibc, CPU).
fn probe(exe: &Path) -> Result<String, String> {
    let mut tries = 0;
    let mut child = loop {
        let spawned = Command::new(exe)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn();
        match spawned {
            Ok(c) => break c,
            Err(e) if e.kind() == io::ErrorKind::ExecutableFileBusy && tries < BUSY_TRIES => {
                tries += 1;
                std::thread::sleep(BUSY_WAIT);
            }
            Err(e) => return Err(format!("it does not start here: {e}")),
        }
    };
    let end = Instant::now() + PROBE_TIMEOUT;
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if Instant::now() < end => std::thread::sleep(PROBE_POLL),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("it does not answer".into());
            }
        }
    };
    if !status.success() {
        return Err(format!("it does not run here ({status})"));
    }
    let mut out = String::new();
    if let Some(mut pipe) = child.stdout.take() {
        pipe.read_to_string(&mut out).map_err(|e| e.to_string())?;
    }
    Ok(out.trim().to_owned())
}

/// Download `release` next to `exe` and check it. Nothing is replaced yet.
/// `wl-dictate-toggle` is updated too when it sits next to `exe`.
pub fn stage(release: &Release, exe: &Path) -> Result<Staged, String> {
    let dir = exe.parent().ok_or("the program has no folder")?;
    rustix::fs::access(
        dir,
        rustix::fs::Access::WRITE_OK | rustix::fs::Access::EXEC_OK,
    )
    .map_err(|e| format!("cannot write to {}: {e}", dir.display()))?;
    let mut wanted = vec![(&release.main, exe.to_owned())];
    let toggle = dir.join(TOGGLE);
    if let Some(pin) = release.toggle.as_ref().filter(|_| toggle.is_file()) {
        wanted.push((pin, toggle));
    }
    let staged = fetch_all(release, &wanted);
    if staged.is_err() {
        for (_, target) in &wanted {
            let _ = fs::remove_file(staging_path(target));
        }
    }
    staged
}

fn fetch_all(release: &Release, wanted: &[(&Pin, PathBuf)]) -> Result<Staged, String> {
    let mut files = Vec::new();
    for (pin, target) in wanted {
        files.push((download(pin, target)?, target.clone()));
    }
    let said = probe(&files[0].0)?;
    if said != format!("{MAIN} {}", release.version) {
        return Err(format!("the download calls itself {said:?}"));
    }
    Ok(Staged {
        version: release.version.clone(),
        files,
    })
}

/// Where [`Staged::install`] keeps the replaced program.
pub fn previous_path(exe: &Path) -> PathBuf {
    let name = exe.file_name().unwrap_or_default().to_string_lossy();
    exe.with_file_name(format!("{name}.previous"))
}

impl Staged {
    /// Swap the files in (atomic renames); the old program stays as
    /// `<name>.previous`. The caller restarts.
    pub fn install(self) -> Result<(), String> {
        for (new, target) in &self.files {
            let at = |e: io::Error| format!("{}: {e}", target.display());
            let old = previous_path(target);
            let _ = fs::remove_file(&old);
            fs::hard_link(target, &old)
                .or_else(|_| fs::copy(target, &old).map(drop))
                .map_err(at)?;
            fs::rename(new, target).map_err(at)?;
        }
        if let Some(dir) = self.files.first().and_then(|(_, t)| t.parent()) {
            let _ = File::open(dir).and_then(|d| d.sync_all()); // best effort
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
