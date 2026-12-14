//! The toggle socket (`_start_socket_listener`, `_socket_ready`): a Unix
//! stream socket in `$XDG_RUNTIME_DIR`, mode 0600, one short verb per
//! connection, accepted only from the same uid (SO_PEERCRED).

use std::io::Read;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::thread;
use std::time::Duration;

use rustix::net::sockopt::socket_peercred;

use super::msg::Msg;

/// `conn.settimeout(0.5)`.
const READ_TIMEOUT: Duration = Duration::from_millis(500);
/// `conn.recv(64)`.
const MAX_VERB: usize = 64;
/// The verbs the toggle clients send (`toggle.rs`).
pub const VERBS: [&str; 5] = [
    "toggle",
    "toggle-contextual",
    "hold-start",
    "hold-start-contextual",
    "hold-stop",
];

/// Bind the socket and serve it on a thread. Returns the path (to unlink at
/// exit). An old socket file is replaced: the instance lock already proved
/// no other tray owns it.
pub fn listen(path: &Path, tx: Sender<Msg>) -> std::io::Result<PathBuf> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let _ = std::fs::remove_file(path);
    let listener = UnixListener::bind(path)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))?;
    thread::Builder::new()
        .name("toggle-socket".into())
        .spawn(move || {
            for conn in listener.incoming().flatten() {
                if let Some(verb) = read_verb(conn)
                    && tx.send(Msg::Verb(verb)).is_err()
                {
                    return;
                }
            }
        })?;
    Ok(path.to_path_buf())
}

/// `_peer_is_same_user`.
fn same_user(conn: &UnixStream) -> bool {
    socket_peercred(conn).is_ok_and(|c| c.uid.as_raw() == rustix::process::getuid().as_raw())
}

/// One verb, or None for a foreign peer, a timeout or an unknown word.
fn read_verb(mut conn: UnixStream) -> Option<String> {
    if !same_user(&conn) {
        return None;
    }
    conn.set_read_timeout(Some(READ_TIMEOUT)).ok()?;
    let mut buf = [0u8; MAX_VERB];
    let n = conn.read(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf[..n]).trim().to_owned();
    VERBS.contains(&text.as_str()).then_some(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::mpsc::channel;

    #[test]
    fn same_user_verbs_arrive_and_junk_is_dropped() {
        let dir = std::env::temp_dir().join(format!("wld-sock-{}", std::process::id()));
        let path = dir.join("t.sock");
        let (tx, rx) = channel();
        listen(&path, tx).unwrap();
        assert_eq!(
            std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
            0o600
        );
        for word in ["bogus", "hold-stop\n"] {
            UnixStream::connect(&path)
                .unwrap()
                .write_all(word.as_bytes())
                .unwrap();
        }
        let Msg::Verb(v) = rx.recv_timeout(Duration::from_secs(2)).unwrap() else {
            panic!("verb")
        };
        assert_eq!(v, "hold-stop");
        assert!(rx.try_recv().is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
