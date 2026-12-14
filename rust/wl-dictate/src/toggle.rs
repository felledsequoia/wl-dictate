//! `--toggle`, `--toggle-contextual`, `--hold-*` (`wldictate/toggle.py`):
//! send one verb to the tray over its Unix socket.

use std::io::{Error, ErrorKind, Write};
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use wldictate_io::config_file::socket_path;
use wldictate_io::notify::{flush, notify};
use wldictate_io::vkbd::py_oserror;

const LEGACY_SOCKET: &str = ".dictation.sock";
/// `sock.settimeout(1.0)`.
const TIMEOUT: Duration = Duration::from_secs(1);
const NOTIFY_MS: u32 = 3000;
/// Longest the process waits at exit for its toast (`notify.py`).
const FLUSH_AT_EXIT: Duration = Duration::from_millis(1000);

/// The XDG socket, then the old one next to this executable.
fn candidates() -> Vec<PathBuf> {
    let mut paths = vec![socket_path()];
    let exe = std::env::current_exe().ok();
    if let Some(dir) = exe.as_deref().and_then(|p| p.parent()) {
        paths.push(dir.join(LEGACY_SOCKET));
    }
    paths
}

/// `sock.settimeout(1.0); sock.connect(path)`: a non-blocking connect that
/// waits at most [`TIMEOUT`] when the daemon's backlog is busy. A full
/// backlog answers `EAGAIN` at once, as it does in Python.
fn connect(path: &PathBuf) -> std::io::Result<UnixStream> {
    let bytes = path.as_os_str().as_bytes();
    // SAFETY: a zeroed sockaddr_un is valid; the length is checked below.
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if bytes.len() >= addr.sun_path.len() || bytes.contains(&0) {
        return UnixStream::connect(path); // std reports the bad path
    }
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (d, s) in addr.sun_path.iter_mut().zip(bytes) {
        *d = *s as libc::c_char;
    }
    // SAFETY: plain socket(2); the fd is owned right below.
    let fd = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            0,
        )
    };
    if fd < 0 {
        return Err(Error::last_os_error());
    }
    // SAFETY: `fd` is a fresh, open descriptor nobody else owns.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };
    let len = std::mem::size_of::<libc::sockaddr_un>() as libc::socklen_t;
    // SAFETY: `addr` is a valid sockaddr_un of `len` bytes.
    let rc = unsafe { libc::connect(fd, (&raw const addr).cast(), len) };
    if rc < 0 {
        let e = Error::last_os_error();
        if e.raw_os_error() != Some(libc::EINPROGRESS) {
            return Err(e);
        }
        wait_connected(fd)?;
    }
    let stream = UnixStream::from(owned);
    stream.set_nonblocking(false)?;
    Ok(stream)
}

/// Wait for a pending connect (poll for writability, then `SO_ERROR`).
fn wait_connected(fd: i32) -> std::io::Result<()> {
    let mut p = libc::pollfd {
        fd,
        events: libc::POLLOUT,
        revents: 0,
    };
    let ms = TIMEOUT.as_millis() as libc::c_int;
    // SAFETY: one valid pollfd.
    let n = unsafe { libc::poll(&raw mut p, 1, ms) };
    if n == 0 {
        return Err(Error::new(ErrorKind::TimedOut, "timed out"));
    }
    if n < 0 {
        return Err(Error::last_os_error());
    }
    let mut err: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: `err`/`len` are valid for SO_ERROR.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ERROR,
            (&raw mut err).cast(),
            &raw mut len,
        )
    };
    match (rc, err) {
        (0, 0) => Ok(()),
        (0, e) => Err(Error::from_raw_os_error(e)),
        _ => Err(Error::last_os_error()),
    }
}

fn send(path: &PathBuf, verb: &str) -> std::io::Result<()> {
    let mut stream = connect(path)?;
    stream.set_write_timeout(Some(TIMEOUT))?;
    stream.write_all(verb.as_bytes())
}

pub fn main(verb: &str) -> ExitCode {
    let mut last_error = None;
    for path in candidates().iter().filter(|p| p.exists()) {
        match send(path, verb) {
            Ok(()) => return ExitCode::SUCCESS,
            Err(e) => last_error = Some(e),
        }
    }
    match last_error {
        Some(e) => notify(
            &format!("Dictation toggle failed: {}", py_oserror(&e)),
            "Dictation Error",
            NOTIFY_MS,
        ),
        None => notify("Tray app is not running", "Dictation", NOTIFY_MS),
    }
    flush(FLUSH_AT_EXIT);
    ExitCode::FAILURE
}
