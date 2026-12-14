//! "Browse…": the XDG desktop portal's FileChooser over D-Bus, so the
//! dialog is the desktop's own (GTK, KDE, ...) and nothing is linked for it.
//! Uses `zbus`, which the tray (`ksni`) and the window (`winit`) already pull in.
//!
//! Flow (portal docs, "Request"): subscribe to the `Response` signal of the
//! request object whose path we can compute from our bus name and a handle
//! token, then call `OpenFile`, then wait for the signal.

use std::collections::HashMap;

use zbus::blocking::{Connection, MessageIterator, Proxy};
use zbus::message::Type;
use zbus::zvariant::{OwnedValue, Value};
use zbus::{MatchRule, Message};

const DESTINATION: &str = "org.freedesktop.portal.Desktop";
const OBJECT: &str = "/org/freedesktop/portal/desktop";
const CHOOSER: &str = "org.freedesktop.portal.FileChooser";
const REQUEST: &str = "org.freedesktop.portal.Request";
const TITLE: &str = "Choose a words file";
const TOKEN: &str = "wldictate_words";
/// Response code 0 = the user picked something (1 = cancelled, 2 = other).
const RESPONSE_OK: u32 = 0;

/// What can go wrong; shown on stderr only (a cancelled dialog is not one).
#[derive(Debug)]
pub enum PortalError {
    Bus(zbus::Error),
    Failed(u32),
}

impl From<zbus::Error> for PortalError {
    fn from(e: zbus::Error) -> Self {
        Self::Bus(e)
    }
}

impl std::fmt::Display for PortalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Bus(e) => write!(f, "{e}"),
            Self::Failed(c) => write!(f, "the file dialog failed (code {c})"),
        }
    }
}

/// `/org/freedesktop/portal/desktop/request/SENDER/TOKEN`.
pub(crate) fn request_path(unique_name: &str, token: &str) -> String {
    let sender = unique_name.trim_start_matches(':').replace('.', "_");
    format!("{OBJECT}/request/{sender}/{token}")
}

/// `file:///a%20b` -> `/a b`; `None` for any other scheme.
pub fn uri_to_path(uri: &str) -> Option<String> {
    let rest = uri.strip_prefix("file://")?;
    let rest = rest.find('/').map_or("", |i| &rest[i..]); // drop the host
    let bytes = rest.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = bytes
            .get(i + 1..i + 3)
            .and_then(|h| std::str::from_utf8(h).ok());
        match (bytes[i], hex.and_then(|h| u8::from_str_radix(h, 16).ok())) {
            (b'%', Some(b)) => {
                out.push(b);
                i += 3;
            }
            (c, _) => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok().filter(|p| !p.is_empty())
}

fn options(start_dir: &str) -> HashMap<&'static str, Value<'static>> {
    let mut o = HashMap::new();
    o.insert("handle_token", Value::from(TOKEN));
    o.insert("modal", Value::from(true));
    let filters = vec![
        ("Text files", vec![(0u32, "*.txt")]),
        ("All files", vec![(0u32, "*")]),
    ];
    o.insert("filters", Value::new(filters));
    if !start_dir.is_empty() {
        // `current_folder` is a NUL-terminated byte string.
        let mut dir = start_dir.as_bytes().to_vec();
        dir.push(0);
        o.insert("current_folder", Value::new(dir));
    }
    o
}

fn picked(reply: &Message) -> Result<Option<String>, PortalError> {
    let (code, results): (u32, HashMap<String, OwnedValue>) = reply.body().deserialize()?;
    match code {
        RESPONSE_OK => {}
        1 => return Ok(None),
        other => return Err(PortalError::Failed(other)),
    }
    let uris: Vec<String> = results
        .get("uris")
        .and_then(|v| Vec::<String>::try_from(v.try_clone().ok()?).ok())
        .unwrap_or_default();
    Ok(uris.first().and_then(|u| uri_to_path(u)))
}

/// Show the dialog and wait for it: the chosen file, or `None` if cancelled.
/// Blocks until the user answers; call it from a worker thread.
pub fn choose_file(start_dir: &str) -> Result<Option<String>, PortalError> {
    let conn = Connection::session()?;
    let me = conn.unique_name().map_or(String::new(), |n| n.to_string());
    let rule = MatchRule::builder()
        .msg_type(Type::Signal)
        .interface(REQUEST)?
        .member("Response")?
        .path(request_path(&me, TOKEN))?
        .build();
    // Subscribed before the call, so a fast answer cannot be missed.
    let mut responses = MessageIterator::for_match_rule(rule, &conn, Some(1))?;
    let proxy = Proxy::new(&conn, DESTINATION, OBJECT, CHOOSER)?;
    let _handle: zbus::zvariant::OwnedObjectPath =
        proxy.call("OpenFile", &("", TITLE, options(start_dir)))?;
    match responses.next() {
        Some(msg) => picked(&msg?),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_path_follows_the_portal_rule() {
        assert_eq!(
            request_path(":1.84", "tok"),
            "/org/freedesktop/portal/desktop/request/1_84/tok"
        );
    }

    #[test]
    fn uris_become_paths() {
        assert_eq!(
            uri_to_path("file:///home/a/my%20words.txt").unwrap(),
            "/home/a/my words.txt"
        );
        assert_eq!(uri_to_path("file://host/x/y").unwrap(), "/x/y");
        assert_eq!(uri_to_path("file:///caf%C3%A9").unwrap(), "/café");
        assert_eq!(uri_to_path("file:///100%"), Some("/100%".into()));
        assert_eq!(uri_to_path("https://x/y"), None);
        assert_eq!(uri_to_path("file://"), None);
    }
}
