//! `worker.log` in the state dir: worker stdout/stderr, rotated at 512 KB
//! (`_open_log_file` / `_write_worker_log`). Shared by the relay thread and
//! the app thread.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use wldictate_io::config_file::state_dir;

pub const ROTATE_BYTES: u64 = 512 * 1024;
/// Rotated copies kept: `worker.log.1` .. `worker.log.3`.
const KEEP: u32 = 3;

#[derive(Clone)]
pub struct WorkerLog {
    dir: PathBuf,
    file: Arc<Mutex<Option<File>>>,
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

    fn open(&self) -> std::io::Result<File> {
        fs::create_dir_all(&self.dir)?;
        rotate(&self.path());
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.path())
    }

    /// Append `text`; best effort (a full disk must not kill the tray).
    pub fn write(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        let mut slot = self.file.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = self.open().ok();
        }
        if let Some(f) = slot.as_mut() {
            let _ = f.write_all(text.as_bytes()).and_then(|()| f.flush());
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
}
