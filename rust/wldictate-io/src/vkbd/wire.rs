//! Wayland wire format: request encoding and the few events we read.

use std::collections::HashSet;

/// The fixed singleton `wl_display` object id.
pub const WL_DISPLAY: u32 = 1;

/// Pad to a 4-byte boundary with NULs.
pub fn pad(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    out.resize(data.len().next_multiple_of(4), 0);
    out
}

/// A wire string: u32 length (including the NUL), bytes, NUL, padding.
pub fn marshal_string(s: &str) -> Vec<u8> {
    let mut raw = s.as_bytes().to_vec();
    raw.push(0);
    let mut out = (raw.len() as u32).to_le_bytes().to_vec();
    out.extend(pad(&raw));
    out
}

/// Little-endian u32 arguments.
pub fn u32s(args: &[u32]) -> Vec<u8> {
    args.iter().flat_map(|a| a.to_le_bytes()).collect()
}

/// Append one request (header + args) to `out`.
pub fn request(out: &mut Vec<u8>, obj: u32, opcode: u16, args: &[u8]) {
    let size = (8 + args.len()) as u32;
    out.extend(obj.to_le_bytes());
    out.extend(((size << 16) | opcode as u32).to_le_bytes());
    out.extend_from_slice(args);
}

/// An event this client acts on.
#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    /// `wl_display.error`: "wayland protocol error {code}: {message}".
    Error(String),
    /// `wl_registry.global(name, interface, version)`.
    Global {
        name: u32,
        interface: String,
        version: u32,
    },
    /// `wl_callback.done` on this callback id.
    Done(u32),
    /// Anything else (delete_id, seat capabilities, global_remove, ...).
    Ignored,
}

fn u32_at(p: &[u8], at: usize) -> Result<u32, String> {
    p.get(at..at + 4)
        .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")))
        .ok_or_else(|| format!("malformed wayland event ({} bytes)", p.len()))
}

/// `payload[start:start + max(0, len - 1)]` decoded with replacement.
fn wire_str(p: &[u8], start: usize, len: u32) -> String {
    let end = (start + (len as usize).saturating_sub(1)).min(p.len());
    String::from_utf8_lossy(p.get(start..end).unwrap_or_default()).into_owned()
}

/// Decode one event. Err: a short payload (Python raised struct.error).
pub fn parse_event(
    obj: u32,
    opcode: u16,
    p: &[u8],
    registry: u32,
    callbacks: &HashSet<u32>,
) -> Result<Event, String> {
    if obj == WL_DISPLAY {
        if opcode != 0 {
            return Ok(Event::Ignored); // delete_id: ids are allocated monotonically
        }
        let code = u32_at(p, 4)?;
        let msg = wire_str(p, 12, u32_at(p, 8)?);
        return Ok(Event::Error(format!(
            "wayland protocol error {code}: {msg}"
        )));
    }
    if obj == registry && opcode == 0 {
        let name = u32_at(p, 0)?;
        let len = u32_at(p, 4)?;
        let padded = ((len as usize) + 3) & !3;
        return Ok(Event::Global {
            name,
            interface: wire_str(p, 8, len),
            version: u32_at(p, 8 + padded)?,
        });
    }
    if callbacks.contains(&obj) && opcode == 0 {
        return Ok(Event::Done(obj));
    }
    Ok(Event::Ignored)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_pad() {
        assert_eq!(marshal_string("hi"), [3, 0, 0, 0, b'h', b'i', 0, 0]);
        assert_eq!(pad(b"abc"), b"abc\0");
        assert_eq!(pad(b"abcd"), b"abcd");
    }

    #[test]
    fn events() {
        let mut p = u32s(&[7]);
        p.extend(marshal_string("wl_seat"));
        p.extend(u32s(&[9]));
        let none = HashSet::new();
        assert_eq!(
            parse_event(2, 0, &p, 2, &none),
            Ok(Event::Global {
                name: 7,
                interface: "wl_seat".into(),
                version: 9
            })
        );
        let mut e = u32s(&[3, 1]);
        e.extend(marshal_string("bad object"));
        assert_eq!(
            parse_event(1, 0, &e, 2, &none),
            Ok(Event::Error("wayland protocol error 1: bad object".into()))
        );
        assert!(parse_event(1, 0, &[0; 4], 2, &none).is_err());
        assert_eq!(
            parse_event(5, 0, &[], 2, &HashSet::from([5])),
            Ok(Event::Done(5))
        );
    }
}
