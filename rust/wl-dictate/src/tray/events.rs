//! Hyprland's event socket (socket2): tell the tray when the compositor
//! reloaded its config, which drops every runtime bind. [REH]

use std::io::{BufRead, BufReader};
use std::os::unix::net::UnixStream;
use std::sync::mpsc::Sender;
use std::thread;
use std::time::Instant;

use super::backoff::Backoff;
use super::hypripc;
use super::msg::Msg;

const RELOADED: &str = "configreloaded>>";

/// Is this event line the config-reload notice?
pub fn is_reload(line: &str) -> bool {
    line.starts_with(RELOADED)
}

/// One connection: forward reloads until the socket drops or the tray is
/// gone (false).
fn pump(stream: UnixStream, tx: &Sender<Msg>) -> bool {
    for line in BufReader::new(stream).lines() {
        let Ok(line) = line else { break };
        if is_reload(&line) && tx.send(Msg::ConfigReloaded).is_err() {
            return false;
        }
    }
    true
}

/// Listen in the background; reconnects with backoff when Hyprland's
/// socket goes away. No-op outside Hyprland.
pub fn spawn_reload_listener(tx: Sender<Msg>) {
    if hypripc::event_socket().is_none() {
        return;
    }
    let spawned = thread::Builder::new()
        .name("hypr-events".into())
        .spawn(move || {
            let mut backoff = Backoff::default();
            loop {
                let started = Instant::now();
                let stream = hypripc::event_socket().and_then(|p| UnixStream::connect(p).ok());
                if stream.is_some_and(|s| !pump(s, &tx)) {
                    return;
                }
                thread::sleep(backoff.next_delay(started.elapsed()));
            }
        });
    if let Err(e) = spawned {
        eprintln!("could not start the Hyprland event listener: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_the_reload_event() {
        assert!(is_reload("configreloaded>>"));
        assert!(!is_reload("activewindow>>x,y"));
        assert!(!is_reload("configreloaded"));
    }
}
