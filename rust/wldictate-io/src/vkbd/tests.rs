//! Connection tests against a minimal fake compositor.

use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::net::UnixListener;
use std::thread;

use super::wire::{marshal_string, u32s};
use super::*;

/// Accepts one client, advertises a seat and the manager, answers every
/// `wl_display.sync`, and returns everything the client sent.
fn fake_compositor(path: &std::path::Path) -> thread::JoinHandle<Vec<u8>> {
    let listener = UnixListener::bind(path).unwrap();
    thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let mut got = Vec::new();
        let mut buf = vec![0u8; 65536];
        let mut pos = 0;
        loop {
            let n = s.read(&mut buf).unwrap_or(0);
            if n == 0 {
                return got;
            }
            got.extend_from_slice(&buf[..n]);
            while got.len() - pos >= 8 {
                let obj = u32::from_le_bytes(got[pos..pos + 4].try_into().unwrap());
                let so = u32::from_le_bytes(got[pos + 4..pos + 8].try_into().unwrap());
                let size = (so >> 16) as usize;
                if got.len() - pos < size {
                    break;
                }
                let arg = got
                    .get(pos + 8..pos + 12)
                    .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()));
                if obj == 1 && so & 0xFFFF == 1 {
                    for (name, iface) in [(1, "wl_seat"), (2, "zwp_virtual_keyboard_manager_v1")] {
                        let mut p = u32s(&[name]);
                        p.extend(marshal_string(iface));
                        p.extend(u32s(&[7]));
                        let mut ev = u32s(&[arg, ((8 + p.len() as u32) << 16)]);
                        ev.extend(p);
                        s.write_all(&ev).unwrap();
                    }
                } else if obj == 1 && so & 0xFFFF == 0 {
                    s.write_all(&u32s(&[arg, (12 << 16), 0])).unwrap(); // done
                }
                pos += size;
            }
        }
    })
}

#[test]
fn connects_types_and_closes() {
    let dir = std::env::temp_dir().join(format!("vkbd-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("wayland-9");
    let _ = std::fs::remove_file(&path);
    let server = fake_compositor(&path);
    let mut c = Connection::connect(path.to_str().unwrap(), 3.0).unwrap();
    c.type_backspaces(2, 0).unwrap();
    c.type_text("Hé!", 0).unwrap();
    c.press_named("Return", 0).unwrap();
    c.ctrl_tap('v').unwrap();
    assert_eq!(c.keys_sent, 2 + 3 + 1 + 1);
    assert_eq!(c.keymap().sym_code().len(), 1); // é took a slot
    c.close();
    let sent = server.join().unwrap();
    assert!(sent.len() > 100);
    assert!(c.type_text("x", 0).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn socket_path_rules() {
    let env = |pairs: &[(&str, &str)]| -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    assert_eq!(
        socket_path(&env(&[
            ("WAYLAND_DISPLAY", "/abs/w"),
            ("XDG_RUNTIME_DIR", "/r")
        ])),
        Ok("/abs/w".into())
    );
    assert_eq!(
        socket_path(&env(&[
            ("WAYLAND_DISPLAY", "wayland-1"),
            ("XDG_RUNTIME_DIR", "/r")
        ])),
        Ok("/r/wayland-1".into())
    );
    assert_eq!(
        socket_path(&env(&[("WAYLAND_DISPLAY", "wayland-1")])),
        Err(Error::Unavailable("XDG_RUNTIME_DIR not set".into()))
    );
}

#[test]
fn unavailable_without_socket() {
    match Connection::connect("/nonexistent/wayland-0", 1.0) {
        Err(Error::Unavailable(m)) => assert!(m.contains("[Errno 2]"), "{m}"),
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn discovery_skips_foreign_sockets() {
    assert!(is_display_name("wayland-1"));
    assert!(!is_display_name("wayland-1-awww-daemon.sock"));
    assert!(!is_display_name("wayland-1.lock"));
    assert!(!is_display_name("wayland-"));
    let dir = std::env::temp_dir().join(format!("vkbd-disc-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for n in ["wayland-1-awww-daemon.sock", "wayland-1.lock", "wayland-1"] {
        std::fs::write(dir.join(n), b"").unwrap();
    }
    let env = HashMap::from([(
        "XDG_RUNTIME_DIR".to_string(),
        dir.to_string_lossy().into_owned(),
    )]);
    assert_eq!(
        socket_path(&env),
        Ok(dir.join("wayland-1").to_string_lossy().into_owned())
    );
    let _ = std::fs::remove_dir_all(&dir);
}
