//! One long-lived `zwp_virtual_keyboard_v1` over a raw Wayland socket.

use std::collections::{HashMap, HashSet};
use std::io::{ErrorKind, IoSlice, Read, Write};
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::thread;
use std::time::{Duration, Instant};

use rustix::fs::{MemfdFlags, memfd_create};
use rustix::net::{SendAncillaryBuffer, SendAncillaryMessage, SendFlags, sendmsg};
use rustix::time::{ClockId, clock_gettime};

use super::keymap::{Keymap, MOD_CONTROL, evdev_code};
use super::wire::{Event, WL_DISPLAY, marshal_string, parse_event, request, u32s};
use super::{Error, py_oserror};

const KEY_STATE_RELEASED: u32 = 0;
const KEY_STATE_PRESSED: u32 = 1;
const KEYMAP_FORMAT_XKB_V1: u32 = 1;
const RECV_CHUNK: usize = 65536;
const MANAGER: &str = "zwp_virtual_keyboard_manager_v1";

pub struct Connection {
    sock: Option<UnixStream>,
    timeout: Duration,
    out: Vec<u8>,
    in_buf: Vec<u8>,
    next_id: u32,
    callbacks: HashSet<u32>,
    done_callbacks: HashSet<u32>,
    /// interface -> (name, version).
    globals: HashMap<String, (u32, u32)>,
    registry: u32,
    vk: u32,
    keymap: Keymap,
    /// Total key events delivered on this connection.
    pub keys_sent: u64,
}

fn write_err(e: impl std::fmt::Display) -> Error {
    Error::Runtime(format!("wayland write failed: {e}"))
}

impl Connection {
    /// Connect, bind the seat and the virtual-keyboard manager, upload the
    /// static keymap and surface protocol errors before first use.
    pub fn connect(path: &str, timeout_s: f64) -> Result<Self, Error> {
        let sock = UnixStream::connect(path).map_err(|e| {
            Error::Unavailable(format!("cannot connect to {path}: {}", py_oserror(&e)))
        })?;
        let timeout = Duration::from_secs_f64(timeout_s);
        let mut c = Self {
            sock: Some(sock),
            timeout,
            out: Vec::new(),
            in_buf: Vec::new(),
            next_id: 2,
            callbacks: HashSet::new(),
            done_callbacks: HashSet::new(),
            globals: HashMap::new(),
            registry: 0,
            vk: 0,
            keymap: Keymap::default(),
            keys_sent: 0,
        };
        c.handshake()?; // on error `c` drops: the socket closes
        Ok(c)
    }

    fn handshake(&mut self) -> Result<(), Error> {
        let s = self.sock()?;
        s.set_write_timeout(Some(self.timeout)).map_err(write_err)?;
        self.registry = self.new_id();
        self.req(WL_DISPLAY, 1, &u32s(&[self.registry]));
        self.roundtrip()?; // collect globals
        if !self.globals.contains_key(MANAGER) {
            return Err(Error::Unavailable(format!("compositor lacks {MANAGER}")));
        }
        if !self.globals.contains_key("wl_seat") {
            return Err(Error::Unavailable("no wl_seat advertised".into()));
        }
        let seat = self.bind("wl_seat", 4);
        let manager = self.bind(MANAGER, 1);
        self.vk = self.new_id();
        self.req(manager, 0, &u32s(&[seat, self.vk]));
        // The static block covers all printable ASCII, so ordinary
        // dictation never re-uploads the keymap; only exotic unicode does.
        self.upload_keymap()?;
        self.roundtrip()
    }

    fn sock(&self) -> Result<&UnixStream, Error> {
        self.sock
            .as_ref()
            .ok_or_else(|| write_err("[Errno 9] Bad file descriptor"))
    }

    fn new_id(&mut self) -> u32 {
        self.next_id += 1;
        self.next_id - 1
    }

    fn req(&mut self, obj: u32, opcode: u16, args: &[u8]) {
        request(&mut self.out, obj, opcode, args);
    }

    fn flush(&mut self, fd: Option<&OwnedFd>) -> Result<(), Error> {
        if self.out.is_empty() && fd.is_none() {
            return Ok(());
        }
        let data = std::mem::take(&mut self.out);
        let mut s = self.sock()?;
        let mut rest: &[u8] = &data;
        if let Some(fd) = fd {
            let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(1))];
            let mut anc = SendAncillaryBuffer::new(&mut space);
            let fds = [fd.as_fd()];
            anc.push(SendAncillaryMessage::ScmRights(&fds));
            let sent = sendmsg(s, &[IoSlice::new(rest)], &mut anc, SendFlags::NOSIGNAL)
                .map_err(|e| write_err(py_oserror(&e.into())))?;
            rest = &rest[sent..];
        }
        s.write_all(rest).map_err(|e| write_err(py_oserror(&e)))
    }

    fn bind(&mut self, interface: &str, want: u32) -> u32 {
        let (name, advertised) = self.globals[interface];
        let oid = self.new_id();
        let mut args = u32s(&[name]);
        args.extend(marshal_string(interface));
        args.extend(u32s(&[want.min(advertised), oid]));
        self.req(self.registry, 0, &args);
        oid
    }

    fn roundtrip(&mut self) -> Result<(), Error> {
        let cb = self.new_id();
        self.callbacks.insert(cb);
        self.req(WL_DISPLAY, 0, &u32s(&[cb]));
        self.flush(None)?;
        let deadline = Instant::now() + self.timeout;
        let timed_out = || Error::Runtime("wayland roundtrip timed out".into());
        while !self.done_callbacks.contains(&cb) {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(timed_out());
            }
            let mut s = self.sock()?;
            s.set_read_timeout(Some(left)).map_err(write_err)?;
            let mut chunk = vec![0u8; RECV_CHUNK];
            let n = match s.read(&mut chunk) {
                Ok(n) => n,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    return Err(timed_out());
                }
                Err(e) => return Err(read_err(&e)),
            };
            self.received(&chunk[..n])?;
        }
        self.done_callbacks.remove(&cb);
        self.callbacks.remove(&cb);
        Ok(())
    }

    /// Non-blocking read of queued events (surfaces protocol errors).
    pub fn drain(&mut self) -> Result<(), Error> {
        let s = self.sock()?.try_clone().map_err(|e| read_err(&e))?;
        s.set_nonblocking(true).map_err(|e| read_err(&e))?;
        let out = self.drain_from(&s);
        s.set_nonblocking(false).map_err(|e| read_err(&e))?;
        out
    }

    fn drain_from(&mut self, mut s: &UnixStream) -> Result<(), Error> {
        let mut chunk = vec![0u8; RECV_CHUNK];
        loop {
            let n = match s.read(&mut chunk) {
                Ok(n) => n,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                    return Ok(());
                }
                Err(e) => return Err(read_err(&e)),
            };
            self.received(&chunk[..n])?;
        }
    }

    /// Append read bytes (0 = peer closed) and handle complete events.
    fn received(&mut self, chunk: &[u8]) -> Result<(), Error> {
        if chunk.is_empty() {
            return Err(Error::Runtime("wayland connection closed".into()));
        }
        self.in_buf.extend_from_slice(chunk);
        let buf = std::mem::take(&mut self.in_buf);
        let mut pos = 0;
        let result = loop {
            if buf.len() - pos < 8 {
                break Ok(());
            }
            let obj = u32::from_le_bytes(buf[pos..pos + 4].try_into().expect("4 bytes"));
            let sizeop = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().expect("4 bytes"));
            let size = (sizeop >> 16) as usize;
            if size < 8 || buf.len() - pos < size {
                break Ok(());
            }
            let payload = &buf[pos + 8..pos + size];
            pos += size;
            if let Err(e) = self.handle_event(obj, (sizeop & 0xFFFF) as u16, payload) {
                break Err(e);
            }
        };
        // As Python: an event error leaves the buffer unconsumed.
        self.in_buf = if result.is_ok() {
            buf[pos..].to_vec()
        } else {
            buf
        };
        result
    }

    fn handle_event(&mut self, obj: u32, opcode: u16, payload: &[u8]) -> Result<(), Error> {
        match parse_event(obj, opcode, payload, self.registry, &self.callbacks) {
            Err(e) | Ok(Event::Error(e)) => Err(Error::Runtime(e)),
            Ok(Event::Global {
                name,
                interface,
                version,
            }) => {
                self.globals.insert(interface, (name, version));
                Ok(())
            }
            Ok(Event::Done(cb)) => {
                self.done_callbacks.insert(cb);
                Ok(())
            }
            Ok(Event::Ignored) => Ok(()),
        }
    }

    // ── Keymap ───────────────────────────────────────────────────────────

    pub fn keymap(&self) -> &Keymap {
        &self.keymap
    }

    pub fn upload_keymap(&mut self) -> Result<(), Error> {
        let text = self.keymap.keymap_text();
        let fd = memfd_create("wl-dictate-keymap", MemfdFlags::CLOEXEC)
            .map_err(|e| Error::Runtime(py_oserror(&e.into())))?;
        let mut file = std::fs::File::from(fd);
        file.write_all(text.as_bytes())
            .map_err(|e| Error::Runtime(py_oserror(&e)))?;
        self.req(
            self.vk,
            0,
            &u32s(&[KEYMAP_FORMAT_XKB_V1, text.len() as u32]),
        );
        let fd = OwnedFd::from(file);
        self.flush(Some(&fd)) // fd closes on drop
    }

    fn maybe_upload(&mut self, changed: bool) -> Result<(), Error> {
        if changed {
            self.upload_keymap()
        } else {
            Ok(())
        }
    }

    // ── Typing ───────────────────────────────────────────────────────────

    fn now_ms() -> u32 {
        let t = clock_gettime(ClockId::Monotonic);
        (t.tv_sec as u64 * 1000 + t.tv_nsec as u64 / 1_000_000) as u32
    }

    fn key_event(&mut self, code: u16, state: u32) {
        self.req(self.vk, 1, &u32s(&[Self::now_ms(), code as u32, state]));
    }

    fn tap(&mut self, code: u16, delay_ms: u64, mods: u32) -> Result<(), Error> {
        if mods != 0 {
            self.req(self.vk, 2, &u32s(&[mods, 0, 0, 0]));
        }
        self.key_event(code, KEY_STATE_PRESSED);
        self.key_event(code, KEY_STATE_RELEASED);
        if mods != 0 {
            self.req(self.vk, 2, &u32s(&[0, 0, 0, 0]));
        }
        self.keys_sent += 1;
        if delay_ms > 0 {
            self.flush(None)?;
            thread::sleep(Duration::from_millis(delay_ms));
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Error> {
        self.flush(None)?;
        self.drain()
    }

    /// (wire code, modifier mask) for one character, uploading the keymap
    /// when an exotic slot was (re)assigned.
    pub fn char_plan(&mut self, ch: char) -> Result<(u16, u32), Error> {
        let (code, mods, changed) = self.keymap.char_plan(ch);
        self.maybe_upload(changed)?;
        Ok((code, mods))
    }

    pub fn type_backspaces(&mut self, count: i64, delay_ms: u64) -> Result<(), Error> {
        if count <= 0 {
            return Ok(());
        }
        let code = evdev_code("BackSpace").expect("static key");
        for _ in 0..count {
            self.tap(code, delay_ms, 0)?;
        }
        self.finish()
    }

    pub fn type_text(&mut self, text: &str, delay_ms: u64) -> Result<(), Error> {
        if text.is_empty() {
            return Ok(());
        }
        for ch in text.chars() {
            let (code, mods) = self.char_plan(ch)?;
            self.tap(code, delay_ms, mods)?;
        }
        self.finish()
    }

    /// Tap one named xkb keysym (e.g. "Return", "Tab", "Escape").
    pub fn press_named(&mut self, keysym: &str, delay_ms: u64) -> Result<(), Error> {
        let (code, changed) = self.keymap.named_code(keysym);
        self.maybe_upload(changed)?;
        self.tap(code, delay_ms, 0)?;
        self.finish()
    }

    /// Tap Control+<ch> (e.g. the paste chord Ctrl+V) at its real scancode.
    pub fn ctrl_tap(&mut self, ch: char) -> Result<(), Error> {
        let (code, _) = self.char_plan(ch)?;
        self.tap(code, 0, MOD_CONTROL)?;
        self.finish()
    }

    /// Destroy the virtual keyboard and close the socket (best effort).
    pub fn close(&mut self) {
        if self.sock.is_some() {
            self.req(self.vk, 3, &[]);
            let _ = self.flush(None);
        }
        self.sock = None;
    }
}

fn read_err(e: &std::io::Error) -> Error {
    Error::Runtime(format!("wayland read failed: {}", py_oserror(e)))
}
