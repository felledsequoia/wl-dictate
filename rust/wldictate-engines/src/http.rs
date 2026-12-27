//! Small JSON-over-HTTPS client (`wldictate/httpclient.py`), on `ureq`
//! with rustls (ring) and the system CA store, as Python's `urllib` used.
//!
//! Errors never contain request headers, so API keys do not reach logs or
//! notifications.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use serde_json::{Map, Value};
use ureq::Agent;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

pub const USER_AGENT: &str = concat!("wl-dictate/", env!("CARGO_PKG_VERSION"));
pub const JSON_TYPE: &str = "application/json";
/// Status codes worth one more try: timeout, conflict, rate limit, server.
pub const RETRYABLE_STATUS: [u16; 7] = [408, 409, 429, 500, 502, 503, 504];
/// Backoff before retry n (0-based) is BASE * 2**n, plus up to JITTER of it.
pub const RETRY_BASE_S: f64 = 0.5;
pub const RETRY_JITTER: f64 = 0.25;
pub const RETRY_MAX_S: f64 = 8.0;
/// Longest error-body excerpt kept in the exception message.
pub const ERROR_SNIPPET_CHARS: usize = 300;
/// urllib's redirect limit.
const MAX_REDIRECTS: u32 = 10;

/// A request failed: network error, timeout, or a non-2xx reply.
/// `status` is None for network errors and timeouts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpError {
    pub message: String,
    pub status: Option<u16>,
}

impl HttpError {
    fn new(message: impl Into<String>, status: Option<u16>) -> Self {
        Self {
            message: message.into(),
            status,
        }
    }

    pub fn retryable(&self) -> bool {
        self.status.is_none_or(|s| RETRYABLE_STATUS.contains(&s))
    }
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for HttpError {}

/// Python's `format(x, "g")` for the timeout in messages.
pub fn fmt_g(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if !x.is_finite() {
        return if x.is_nan() {
            "nan".into()
        } else if x > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let exp = format!("{x:.5e}");
    let (mant, e) = exp.split_once('e').unwrap_or((&exp, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    if (-4..6).contains(&e) {
        let decimals = (5 - e).max(0) as usize;
        trim_zeros(&format!("{x:.decimals$}"))
    } else {
        let sign = if e < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim_zeros(mant), e.abs())
    }
}

fn trim_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

/// The API's own error text when it sends one (OpenAI and Anthropic both
/// use `{"error": {"message": ...}}`), else the start of the body.
pub fn error_message(body: &[u8]) -> String {
    let text = String::from_utf8_lossy(body);
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(&text) {
        match obj.get("error") {
            Some(Value::Object(err)) => {
                if let Some(m) = err.get("message").filter(|m| truthy(m)) {
                    return py_str(m);
                }
            }
            Some(Value::String(s)) if !s.is_empty() => return s.clone(),
            _ => {}
        }
    }
    let snippet: String = text.chars().take(ERROR_SNIPPET_CHARS).collect();
    wldictate_core::pycompat::strip(&snippet).to_string()
}

/// Python truthiness of a JSON value.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `str(value)` for the JSON scalars an error message can be.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => other.to_string(),
    }
}

/// rustls (ring) with the system CA store; shared by every agent.
pub(crate) fn tls_config() -> TlsConfig {
    // ring, not aws-lc-rs: no C toolchain/cmake, about a third of the size.
    // rustls deprecates it only for lacking post-quantum key exchange.
    #[allow(deprecated)]
    static RING: OnceLock<Arc<rustls::crypto::CryptoProvider>> = OnceLock::new();
    #[allow(deprecated)]
    let ring = RING.get_or_init(|| Arc::new(rustls::crypto::ring::default_provider()));
    TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .unversioned_rustls_crypto_provider(Arc::clone(ring))
        .root_certs(RootCerts::PlatformVerifier)
        .build()
}

fn duration(timeout_s: f64) -> Option<Duration> {
    Some(Duration::try_from_secs_f64(timeout_s).unwrap_or(Duration::ZERO))
}

/// For streamed replies: urllib's timeout covers each socket read, so a
/// long generation that keeps sending never times out as a whole.
pub(crate) fn stream_agent(timeout_s: f64) -> Agent {
    let t = duration(timeout_s);
    Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(MAX_REDIRECTS)
        .user_agent(USER_AGENT)
        .timeout_connect(t)
        .timeout_send_request(t)
        .timeout_send_body(t)
        .timeout_recv_response(t)
        .timeout_per_read(t)
        .tls_config(tls_config())
        .build()
        .into()
}

fn agent(timeout_s: f64) -> Agent {
    let t = duration(timeout_s);
    let tls = tls_config();
    Agent::config_builder()
        .http_status_as_error(false)
        .max_redirects(MAX_REDIRECTS)
        .user_agent(USER_AGENT)
        // urllib's timeout applies to each socket operation.
        .timeout_connect(t)
        .timeout_send_request(t)
        .timeout_send_body(t)
        .timeout_recv_response(t)
        .timeout_recv_body(t)
        .tls_config(tls)
        .build()
        .into()
}

fn netloc(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    rest.split(['/', '?', '#']).next().unwrap_or("")
}

fn map_error(e: ureq::Error, url: &str, timeout_s: f64) -> HttpError {
    match e {
        ureq::Error::Timeout(ureq::Timeout::RecvBody) => {
            HttpError::new("timed out reading the reply", None)
        }
        ureq::Error::Timeout(_) => {
            HttpError::new(format!("timed out after {} s", fmt_g(timeout_s)), None)
        }
        ureq::Error::Io(io) if io.kind() == std::io::ErrorKind::TimedOut => {
            HttpError::new(format!("timed out after {} s", fmt_g(timeout_s)), None)
        }
        other => HttpError::new(format!("cannot reach {}: {other}", netloc(url)), None),
    }
}

/// Send a POST; a non-2xx reply becomes an HttpError carrying the API's
/// own error text.
pub(crate) fn send(
    agent: &Agent,
    url: &str,
    body: &[u8],
    headers: &[(String, String)],
    timeout_s: f64,
) -> Result<ureq::http::Response<ureq::Body>, HttpError> {
    let mut req = agent.post(url);
    for (k, v) in headers {
        req = req.header(k.as_str(), v.as_str());
    }
    let mut resp = req.send(body).map_err(|e| map_error(e, url, timeout_s))?;
    let status = resp.status().as_u16();
    if (200..300).contains(&status) {
        return Ok(resp);
    }
    let data = resp
        .body_mut()
        .with_config()
        .limit(u64::MAX)
        .read_to_vec()
        .map_err(|e| map_error(e, url, timeout_s))?;
    let detail = error_message(&data);
    Err(HttpError::new(
        format!("HTTP {status}: {detail}"),
        Some(status),
    ))
}

fn with_type(content_type: &str, headers: &[(String, String)]) -> Vec<(String, String)> {
    let mut all = vec![("Content-Type".to_owned(), content_type.to_owned())];
    all.extend_from_slice(headers);
    all
}

/// POST `body`; return the reply JSON object (2xx) or an HttpError.
fn post(
    url: &str,
    body: &[u8],
    content_type: &str,
    headers: &[(String, String)],
    timeout_s: f64,
) -> Result<Map<String, Value>, HttpError> {
    let headers = with_type(content_type, headers);
    let mut resp = send(&agent(timeout_s), url, body, &headers, timeout_s)?;
    let data = resp
        .body_mut()
        .with_config()
        .limit(u64::MAX)
        .read_to_vec()
        .map_err(|e| map_error(e, url, timeout_s))?;
    match serde_json::from_slice::<Value>(&data) {
        Ok(Value::Object(obj)) => Ok(obj),
        Ok(_) => Err(HttpError::new("reply is not a JSON object", None)),
        Err(e) => Err(HttpError::new(format!("reply is not JSON: {e}"), None)),
    }
}

/// POST a JSON body (already serialized) and return the JSON reply.
pub fn post_json(
    url: &str,
    body: &[u8],
    headers: &[(String, String)],
    timeout_s: f64,
) -> Result<Map<String, Value>, HttpError> {
    post(url, body, JSON_TYPE, headers, timeout_s)
}

/// GET a JSON object (2xx) or an HttpError.
pub fn get_json(url: &str, timeout_s: f64) -> Result<Map<String, Value>, HttpError> {
    let mut resp = agent(timeout_s)
        .get(url)
        .header("Accept", JSON_TYPE)
        .call()
        .map_err(|e| map_error(e, url, timeout_s))?;
    let status = resp.status().as_u16();
    // ureq's default limit (10 MB) bounds the reply.
    let data = resp
        .body_mut()
        .read_to_vec()
        .map_err(|e| map_error(e, url, timeout_s))?;
    if !(200..300).contains(&status) {
        let message = format!("HTTP {status}: {}", error_message(&data));
        return Err(HttpError::new(message, Some(status)));
    }
    match serde_json::from_slice::<Value>(&data) {
        Ok(Value::Object(obj)) => Ok(obj),
        Ok(_) => Err(HttpError::new("reply is not a JSON object", None)),
        Err(e) => Err(HttpError::new(format!("reply is not JSON: {e}"), None)),
    }
}

/// One file part of a multipart upload.
pub struct FilePart<'a> {
    pub field: &'a str,
    pub filename: &'a str,
    pub content: &'a [u8],
    pub content_type: &'a str,
}

/// The `multipart/form-data` body, byte for byte as httpclient.py built it.
pub fn multipart_body(
    boundary: &str,
    fields: &[(String, String)],
    files: &[FilePart<'_>],
) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, value) in fields {
        out.extend(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
            )
            .as_bytes(),
        );
    }
    for f in files {
        out.extend(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\nContent-Type: {}\r\n\r\n",
                f.field, f.filename, f.content_type
            )
            .as_bytes(),
        );
        out.extend(f.content);
        out.extend(b"\r\n");
    }
    out.extend(format!("--{boundary}--\r\n").as_bytes());
    out
}

pub use crate::sse::{SseStream, stream_sse};

pub(crate) fn random_bytes<const N: usize>() -> [u8; N] {
    let mut buf = [0u8; N];
    let mut filled = 0;
    while filled < N {
        match rustix::rand::getrandom(&mut buf[filled..], rustix::rand::GetRandomFlags::empty()) {
            Ok(n) => filled += n,
            Err(_) => break, // never on Linux >= 3.17; a weak boundary still works
        }
    }
    buf
}

/// A random 32-hex-digit boundary (`uuid.uuid4().hex`'s shape).
fn boundary() -> String {
    random_bytes::<16>()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// POST `multipart/form-data` and return the JSON reply.
pub fn post_multipart(
    url: &str,
    fields: &[(String, String)],
    files: &[FilePart<'_>],
    headers: &[(String, String)],
    timeout_s: f64,
) -> Result<Map<String, Value>, HttpError> {
    let b = boundary();
    let body = multipart_body(&b, fields, files);
    let ctype = format!("multipart/form-data; boundary={b}");
    post(url, &body, &ctype, headers, timeout_s)
}

/// Uniform in [0, 1).
pub(crate) fn uniform() -> f64 {
    (u64::from_le_bytes(random_bytes::<8>()) >> 11) as f64 / (1u64 << 53) as f64
}

/// Backoff before retry `attempt` (0-based), jitter included.
pub fn backoff(attempt: u32) -> f64 {
    let delay = (RETRY_BASE_S * 2f64.powi(attempt as i32)).min(RETRY_MAX_S);
    delay * (1.0 + uniform() * RETRY_JITTER)
}

/// Run `call`; on a retryable error try again up to `retries` more times
/// with exponential backoff plus jitter.
pub fn with_retries<T>(
    mut call: impl FnMut() -> Result<T, HttpError>,
    retries: u32,
    mut sleep: impl FnMut(f64),
) -> Result<T, HttpError> {
    let mut attempt = 0;
    loop {
        match call() {
            Ok(v) => return Ok(v),
            Err(e) if attempt >= retries || !e.retryable() => return Err(e),
            Err(_) => {
                sleep(backoff(attempt));
                attempt += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_format() {
        for (x, want) in [
            (10.0, "10"),
            (2.5, "2.5"),
            (0.1, "0.1"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (1.0 / 3.0, "0.333333"),
        ] {
            assert_eq!(fmt_g(x), want, "{x}");
        }
    }

    #[test]
    fn error_texts() {
        assert_eq!(
            error_message(br#"{"error": {"message": "bad key"}}"#),
            "bad key"
        );
        assert_eq!(error_message(br#"{"error": "nope"}"#), "nope");
        assert_eq!(
            error_message(br#"{"error": {"message": ""}}"#),
            r#"{"error": {"message": ""}}"#
        );
        assert_eq!(error_message(b"  <html>oops</html>\n"), "<html>oops</html>");
        assert_eq!(error_message(b"[1]"), "[1]");
    }

    #[test]
    fn retries_only_transient() {
        let mut calls = 0;
        let mut sleeps = Vec::new();
        let r = with_retries(
            || {
                calls += 1;
                if calls < 2 {
                    Err(HttpError::new("HTTP 503: busy", Some(503)))
                } else {
                    Ok(1)
                }
            },
            1,
            |s| sleeps.push(s),
        );
        assert_eq!(r, Ok(1));
        assert!(sleeps.len() == 1 && (0.5..=0.625).contains(&sleeps[0]));
        let r: Result<(), _> =
            with_retries(|| Err(HttpError::new("HTTP 401", Some(401))), 3, |_| {});
        assert_eq!(r.unwrap_err().status, Some(401));
    }

    #[test]
    fn netloc_of_urls() {
        assert_eq!(netloc("https://api.groq.com/openai/v1/x"), "api.groq.com");
        assert_eq!(netloc("http://127.0.0.1:9/none"), "127.0.0.1:9");
    }
}
