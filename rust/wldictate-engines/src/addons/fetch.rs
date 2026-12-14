//! Download one pin with retries, resuming a partial file with an HTTP
//! Range request when the server allows it; sha256 is computed while
//! writing.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::time::Duration;

use ring::digest::{Context, SHA256};
use ureq::Agent;

use super::{Error, Pin, Progress};
use crate::http;

/// Seconds per socket operation (connect / each read), not for the file.
pub const NET_TIMEOUT_S: u64 = 10;
pub const DOWNLOAD_ATTEMPTS: u32 = 3;
pub const CHUNK: usize = 1 << 20;
const USER_AGENT: &str = "wl-dictate";
const MAX_REDIRECTS: u32 = 10;

fn agent() -> Agent {
    let t = Some(Duration::from_secs(NET_TIMEOUT_S));
    Agent::config_builder()
        .user_agent(USER_AGENT)
        .max_redirects(MAX_REDIRECTS)
        .timeout_connect(t)
        .timeout_per_read(t)
        .timeout_per_write(t)
        .tls_config(http::tls_config())
        .build()
        .into()
}

/// Bytes written so far and their running hash, kept across attempts.
struct Partial {
    done: u64,
    sha: Context,
}

/// A retryable failure (network or local I/O).
enum Attempt {
    Retry(String),
    Abort(Error),
}

impl From<io::Error> for Attempt {
    fn from(e: io::Error) -> Self {
        Attempt::Retry(e.to_string())
    }
}

/// Fetch `pin` into `dest` with retries (backoff + jitter); check sha256.
pub fn download(
    pin: &Pin,
    dest: &Path,
    progress: &mut Progress<'_>,
    sleep: &mut dyn FnMut(f64) -> Result<(), Error>,
) -> Result<(), Error> {
    let name = pin.filename();
    let mut part = Partial {
        done: 0,
        sha: Context::new(&SHA256),
    };
    for attempt in 1..=DOWNLOAD_ATTEMPTS {
        match fetch(pin, dest, &mut part, progress) {
            Ok(()) => {
                let digest = hex(part.sha.finish().as_ref());
                if digest != pin.sha256 {
                    return Err(Error::AddOn(format!("{name}: sha256 mismatch ({digest})")));
                }
                return Ok(());
            }
            Err(Attempt::Abort(e)) => return Err(e),
            Err(Attempt::Retry(e)) if attempt == DOWNLOAD_ATTEMPTS => {
                return Err(Error::AddOn(format!("download of {name} failed: {e}")));
            }
            Err(Attempt::Retry(_)) => {
                sleep(2f64.powi(attempt as i32) + http::uniform())?; // jitter, not crypto
            }
        }
    }
    unreachable!("the last attempt returns")
}

fn fetch(
    pin: &Pin,
    dest: &Path,
    part: &mut Partial,
    progress: &mut Progress<'_>,
) -> Result<(), Attempt> {
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(dest)?;
    let (mut body, resumed): (Box<dyn Read>, bool) = match pin.url.strip_prefix("file://") {
        Some(path) => open_file(&percent_decode(path), part.done)?,
        None => open_http(&pin.url, part.done)?,
    };
    if !resumed {
        part.done = 0;
        part.sha = Context::new(&SHA256);
    }
    // Drop anything past the hashed prefix (a write cut short).
    out.set_len(part.done)?;
    out.seek(SeekFrom::Start(part.done))?;
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = read_full(&mut body, &mut buf)?;
        if n == 0 {
            return Ok(());
        }
        out.write_all(&buf[..n])?;
        part.sha.update(&buf[..n]);
        part.done += n as u64;
        progress(&pin.filename(), part.done, pin.size).map_err(Attempt::Abort)?;
    }
}

/// Fill `buf` (up to EOF), like `resp.read(n)`: progress per full chunk.
fn read_full(r: &mut dyn Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(n)
}

fn open_file(path: &str, from: u64) -> Result<(Box<dyn Read>, bool), Attempt> {
    let mut f = File::open(path)?;
    f.seek(SeekFrom::Start(from))?;
    Ok((Box::new(f), true))
}

/// GET, asking for the bytes after `from`; `true` when the server sent
/// exactly that range (206 starting at `from`).
fn open_http(url: &str, from: u64) -> Result<(Box<dyn Read>, bool), Attempt> {
    let mut req = agent().get(url);
    if from > 0 {
        req = req.header("Range", format!("bytes={from}-"));
    }
    let resp = req.call().map_err(|e| Attempt::Retry(e.to_string()))?;
    let resumed = from == 0
        || (resp.status().as_u16() == 206
            && resp
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| v.starts_with(&format!("bytes {from}-"))));
    let reader = resp.into_body().into_with_config().limit(u64::MAX).reader();
    Ok((Box::new(reader), resumed))
}

/// `%XX` escapes of a `file://` URL path (`Path.as_uri()` writes them).
pub fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hexval = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%'
            && let (Some(h), Some(l)) = (
                b.get(i + 1).and_then(|&c| hexval(c)),
                b.get(i + 2).and_then(|&c| hexval(c)),
            )
        {
            out.push((h * 16 + l) as u8);
            i += 3;
            continue;
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// sha256 of a file, hex.
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut f = File::open(path)?;
    let mut sha = Context::new(&SHA256);
    let mut buf = vec![0u8; CHUNK];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            return Ok(hex(sha.finish().as_ref()));
        }
        sha.update(&buf[..n]);
    }
}
