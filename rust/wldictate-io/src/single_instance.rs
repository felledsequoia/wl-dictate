//! One tray per user session (`wldictate/single_instance.py`).
//!
//! The tray holds an exclusive `flock` on a file in the runtime dir for its
//! whole life. A second tray sees the lock taken and exits instead of
//! stealing the toggle socket. The kernel drops the lock when the process
//! dies, so a crash never leaves a stale lock behind.

use std::io;
use std::os::fd::OwnedFd;
use std::sync::Mutex;

use rustix::fs::{FlockOperation, Mode, OFlags, flock, open};

/// Lock fds kept open for the life of the process.
static HELD: Mutex<Vec<OwnedFd>> = Mutex::new(Vec::new());

/// `os.path.dirname`.
pub fn dirname(path: &str) -> &str {
    let head = &path[..path.rfind('/').map_or(0, |i| i + 1)];
    if !head.is_empty() && head.bytes().any(|b| b != b'/') {
        head.trim_end_matches('/')
    } else {
        head
    }
}

/// `os.makedirs(os.path.dirname(path), exist_ok=True)`: an empty dirname
/// is an error, as in Python.
fn make_parent(path: &str) -> io::Result<()> {
    let parent = dirname(path);
    if parent.is_empty() {
        return Err(io::Error::from_raw_os_error(
            rustix::io::Errno::NOENT.raw_os_error(),
        ));
    }
    std::fs::create_dir_all(parent)
}

/// Take the instance lock. True if another process already holds it.
pub fn already_running(path: &str) -> io::Result<bool> {
    make_parent(path)?;
    let flags = OFlags::RDWR | OFlags::CREATE | OFlags::CLOEXEC;
    let fd = open(path, flags, Mode::from_raw_mode(0o600))?;
    match flock(&fd, FlockOperation::NonBlockingLockExclusive) {
        Ok(()) => {}
        Err(e) if e == rustix::io::Errno::WOULDBLOCK => return Ok(true), // fd closes
        Err(e) => return Err(e.into()),
    }
    HELD.lock().unwrap_or_else(|p| p.into_inner()).push(fd);
    Ok(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_lock_in_process_is_refused() {
        let dir = std::env::temp_dir().join(format!("wld-lock-{}", std::process::id()));
        let path = dir.join("sub/x.lock");
        let path = path.to_str().unwrap();
        assert!(!already_running(path).unwrap());
        assert!(already_running(path).unwrap());
        assert!(already_running("rel.lock").is_err());
        assert_eq!(
            [
                dirname("a/b/"),
                dirname("/x"),
                dirname("//x"),
                dirname("x"),
                dirname("a//b")
            ],
            ["a/b", "/", "//", "", "a"]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
