//! `worker.log` in the state dir: worker stdout/stderr, rotated past 512 KB
//! at open and while the tray runs (`_open_log_file` / `_write_worker_log`;
//! Python rotated at open only). Shared by the relay thread and the app
//! thread.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use wldictate_io::config_file::state_dir;

pub const ROTATE_BYTES: u64 = 512 * 1024;
/// Rotated copies kept: `worker.log.1` .. `worker.log.3`.
const KEEP: u32 = 3;

/// The open log and its size, so it can rotate while the tray runs.
struct Open {
    file: File,
    len: u64,
}

#[derive(Clone)]
pub struct WorkerLog {
    dir: PathBuf,
    file: Arc<Mutex<Option<Open>>>,
}

fn numbered(path: &Path, n: u32) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{n}"));
    PathBuf::from(name)
}

/// Shift `.2`->`.3`, `.1`->`.2`, current->`.1` once the log is too big.
fn rotate(path: &Path) {
    let big = fs::metadata(path).is_ok_and(|m| m.len() > ROTATE_BYTES);
    if !big {
        return;
    }
    for i in (1..KEEP).rev() {
        let (src, dst) = (numbered(path, i), numbered(path, i + 1));
        if src.exists() {
            let _ = fs::rename(src, dst);
        }
    }
    let _ = fs::rename(path, numbered(path, 1));
}

impl WorkerLog {
    pub fn new() -> Self {
        Self::in_dir(state_dir())
    }

    pub fn in_dir(dir: PathBuf) -> Self {
        Self {
            dir,
            file: Arc::default(),
        }
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join("worker.log")
    }

    fn open(&self) -> std::io::Result<Open> {
        fs::create_dir_all(&self.dir)?;
        rotate(&self.path());
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.path())?;
        let len = file.metadata().map_or(0, |m| m.len());
        Ok(Open { file, len })
    }

    /// Append `text`; best effort (a full disk must not kill the tray).
    /// Past [`ROTATE_BYTES`] the file is reopened, which rotates it: the
    /// tray runs for days, and a check at open alone let the log grow
    /// without a bound.
    pub fn write(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut slot = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|o| o.len > ROTATE_BYTES) {
            *slot = None;
        }
        if slot.is_none() {
            *slot = self.open().ok();
        }
        if let Some(o) = slot.as_mut()
            && o.file.write_all(text.as_bytes()).is_ok()
        {
            o.len += text.len() as u64;
        }
    }

    pub fn close(&self) {
        *self.file.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("wld-wlog-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn appends_and_creates_the_state_dir() {
        let d = scratch("a");
        let log = WorkerLog::in_dir(d.clone());
        log.write("one\n");
        log.write("two\n");
        assert_eq!(
            fs::read_to_string(d.join("worker.log")).unwrap(),
            "one\ntwo\n"
        );
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn rotates_a_big_log_on_open_and_shifts_old_copies() {
        let d = scratch("b");
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("worker.log"), vec![b'x'; ROTATE_BYTES as usize + 1]).unwrap();
        fs::write(d.join("worker.log.1"), "old1").unwrap();
        let log = WorkerLog::in_dir(d.clone());
        log.write("fresh\n");
        assert_eq!(fs::read_to_string(d.join("worker.log")).unwrap(), "fresh\n");
        assert_eq!(
            fs::metadata(d.join("worker.log.1")).unwrap().len(),
            ROTATE_BYTES + 1
        );
        assert_eq!(fs::read_to_string(d.join("worker.log.2")).unwrap(), "old1");
        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn rotates_once_the_open_log_passes_the_limit() {
        let d = scratch("c");
        let log = WorkerLog::in_dir(d.clone());
        log.write("first\n");
        log.write(&"x".repeat(ROTATE_BYTES as usize));
        log.write("next\n");
        assert_eq!(fs::read_to_string(d.join("worker.log")).unwrap(), "next\n");
        assert_eq!(
            fs::metadata(d.join("worker.log.1")).unwrap().len(),
            ROTATE_BYTES + 6
        );
        let _ = fs::remove_dir_all(d);
    }
}
