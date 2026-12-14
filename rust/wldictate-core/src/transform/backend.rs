//! LLM backends (`wldictate/transform.py`, part 4): OpenAI-compatible chat
//! completions and the Anthropic Messages API. Request bodies, reply and
//! stream parsing, endpoint and key rules.
//!
//! Replies are host objects (Python dicts while Python is the host) read
//! through [`Host`] with Python's semantics, so malformed replies fail
//! exactly as before; the transport stays with the host.

use crate::pycompat::strip;

pub const ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
pub const ANTHROPIC_VERSION: &str = "2023-06-01";
const LOCAL_PREFIXES: [&str; 2] = ["http://127.", "http://localhost"];
const TRUNCATED: &str = "output hit max_output_tokens mid-rewrite";

/// A JSON-shaped request body; `Host` is a host object put in as is.
#[derive(Debug, Clone, PartialEq)]
pub enum J<O> {
    Str(String),
    Int(i64),
    Bool(bool),
    List(Vec<J<O>>),
    Obj(Vec<(&'static str, J<O>)>),
    Host(O),
}

fn obj<O>(fields: Vec<(&'static str, J<O>)>) -> J<O> {
    J::Obj(fields)
}

fn s<O>(v: &str) -> J<O> {
    J::Str(v.to_owned())
}

/// Python operations on host reply objects.
pub trait Host {
    type O;
    type Err;
    /// `o.get(key)`.
    fn get(&mut self, o: &Self::O, key: &str) -> Result<Self::O, Self::Err>;
    /// `o.get(key, default)`.
    fn get_or(&mut self, o: &Self::O, key: &str, default: &Self::O) -> Result<Self::O, Self::Err>;
    /// `o[key]`.
    fn item(&mut self, o: &Self::O, key: &str) -> Result<Self::O, Self::Err>;
    /// `o[0]`.
    fn first(&mut self, o: &Self::O) -> Result<Self::O, Self::Err>;
    fn truthy(&mut self, o: &Self::O) -> Result<bool, Self::Err>;
    /// `o is None`.
    fn is_none(&mut self, o: &Self::O) -> bool;
    /// `o == s`.
    fn eq_str(&mut self, o: &Self::O, s: &str) -> Result<bool, Self::Err>;
    /// `list(o)`.
    fn iter(&mut self, o: &Self::O) -> Result<Vec<Self::O>, Self::Err>;
    /// `str(o)`.
    fn to_str(&mut self, o: &Self::O) -> Result<String, Self::Err>;
    fn text(&mut self, s: &str) -> Self::O;
    fn none(&mut self) -> Self::O;
    /// `"".join(parts)`.
    fn join(&mut self, parts: Vec<Self::O>) -> Result<Self::O, Self::Err>;
    /// `TransformTruncated(msg)`.
    fn truncated(&mut self, msg: &str) -> Self::Err;
    /// `httpclient.HttpError(msg)`.
    fn http_error(&mut self, msg: String) -> Self::Err;
}

// ── endpoints and keys ─────────────────────────────────────────────────────

/// An OpenAI-compatible endpoint's settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenAiEndpoint {
    pub is_openrouter: bool,
    /// Prewarm only makes sense (and is free) against a local server; the
    /// screenshot privacy default ("local") also keys off this.
    pub is_local: bool,
    pub url: String,
    pub headers: Vec<(String, String)>,
}

pub fn is_local(base_url: &str) -> bool {
    LOCAL_PREFIXES.iter().any(|p| base_url.starts_with(p))
}

pub fn openai_endpoint(base_url: &str, api_key: &str) -> OpenAiEndpoint {
    let mut headers = vec![];
    if !api_key.is_empty() {
        // Local llama-server needs no key; send none rather than a dummy.
        headers.push(("Authorization".into(), format!("Bearer {api_key}")));
    }
    OpenAiEndpoint {
        is_openrouter: base_url.contains("openrouter.ai"),
        is_local: is_local(base_url),
        url: base_url.trim_end_matches('/').to_owned() + "/chat/completions",
        headers,
    }
}

pub fn anthropic_headers(api_key: &str) -> Vec<(String, String)> {
    vec![
        ("x-api-key".into(), api_key.into()),
        ("anthropic-version".into(), ANTHROPIC_VERSION.into()),
    ]
}

/// Where a key comes from and how it is read.
pub trait KeySource {
    type Err;
    /// `os.path.expanduser`, then `open(path).read()`: `Ok(None)` on
    /// OSError (other errors propagate).
    fn read_file(&mut self, path: &str) -> Result<Option<String>, Self::Err>;
    /// `os.environ.get(name, "")`.
    fn env(&mut self, name: &str) -> Result<String, Self::Err>;
}

/// Key file wins over env; "" when neither is configured.
pub fn resolve_api_key<K: KeySource>(k: &mut K, file: &str, env: &str) -> Result<String, K::Err> {
    if !file.is_empty()
        && let Some(text) = k.read_file(file)?
    {
        let key = strip(&text);
        if !key.is_empty() {
            return Ok(key.to_owned());
        }
    }
    if env.is_empty() {
        return Ok(String::new());
    }
    Ok(strip(&k.env(env)?).to_owned())
}

/// Which backend a profile gets.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Choice {
    Anthropic,
    OpenAi,
    /// `TransformUnavailable(msg)`.
    Unavailable(String),
}

fn or<'a>(v: &'a str, placeholder: &'a str) -> &'a str {
    if v.is_empty() { placeholder } else { v }
}

/// `make_backend`'s decision for a resolved `key`.
pub fn choose(backend: &str, base_url: &str, key: &str, key_env: &str, key_file: &str) -> Choice {
    if backend == "anthropic" {
        if key.is_empty() {
            return Choice::Unavailable(format!(
                "no Anthropic API key: set ${} or write it to {}",
                or(key_env, "ANTHROPIC_API_KEY"),
                or(key_file, "an api_key_file")
            ));
        }
        return Choice::Anthropic;
    }
    let key_source_configured = !key_env.is_empty() || !key_file.is_empty();
    if key.is_empty() && key_source_configured && !is_local(base_url) {
        // A key source is configured but resolves empty and the endpoint is
        // remote; fail up-front with a clear message instead of a 401 later.
        // Local servers need no key.
        return Choice::Unavailable(format!(
            "no API key for endpoint {base_url}: set ${} or write it to {}",
            or(key_env, "<api_key_env>"),
            or(key_file, "an api_key_file")
        ));
    }
    Choice::OpenAi
}

// ── request bodies ─────────────────────────────────────────────────────────

pub fn openai_body<O>(
    system: &str,
    messages: Vec<O>,
    model: &str,
    max_tokens: i64,
    openrouter: bool,
) -> J<O> {
    let mut all = vec![obj(vec![("role", s("system")), ("content", s(system))])];
    all.extend(messages.into_iter().map(J::Host));
    let mut fields = vec![
        ("model", s(model)),
        ("max_tokens", J::Int(max_tokens)),
        ("messages", J::List(all)),
    ];
    if openrouter {
        // Reasoning models (e.g. nemotron ...:reasoning) must not leak
        // their chain of thought into the typed text.
        fields.push(("reasoning", obj(vec![("exclude", J::Bool(true))])));
    }
    J::Obj(fields)
}

fn ephemeral<O>() -> J<O> {
    obj(vec![("type", s("ephemeral"))])
}

pub fn anthropic_body<O>(system: &str, messages: O, model: &str, max_tokens: i64) -> J<O> {
    // The system prompt is stable for the whole session (Transformer builds
    // it once), so every transform after the first reads it from cache.
    let system = obj(vec![
        ("type", s("text")),
        ("text", s(system)),
        ("cache_control", ephemeral()),
    ]);
    J::Obj(vec![
        ("model", s(model)),
        ("max_tokens", J::Int(max_tokens)),
        ("system", J::List(vec![system])),
        ("messages", J::Host(messages)),
    ])
}

/// Add `"stream": true` (last, as Python's `body["stream"] = True`).
pub fn streaming<O>(body: J<O>) -> J<O> {
    match body {
        J::Obj(mut f) => {
            f.push(("stream", J::Bool(true)));
            J::Obj(f)
        }
        other => other,
    }
}

/// `base64.standard_b64encode`.
pub fn b64(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            if i <= c.len() {
                out.push(A[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// OpenAI user content: the text, or image first so the text template
/// stays a stable suffix and the prewarm request's KV prefix matches.
pub fn openai_user_content<O>(prefix: &str, transcript: &str, screenshot: Option<&[u8]>) -> J<O> {
    let text = format!("{prefix}{transcript}");
    let Some(png) = screenshot else {
        return J::Str(text);
    };
    let url = format!("data:image/png;base64,{}", b64(png));
    J::List(vec![
        obj(vec![
            ("type", s("image_url")),
            ("image_url", obj(vec![("url", J::Str(url))])),
        ]),
        obj(vec![("type", s("text")), ("text", J::Str(text))]),
    ])
}

/// Anthropic user content: split blocks so the context prefix is
/// cache-shareable between the prewarm request (no transcript block) and
/// the real one: the prefix block carries the breakpoint.
pub fn anthropic_user_content<O>(
    prefix: &str,
    transcript: &str,
    screenshot: Option<&[u8]>,
) -> J<O> {
    let mut blocks = vec![];
    if let Some(png) = screenshot {
        let source = obj(vec![
            ("type", s("base64")),
            ("media_type", s("image/png")),
            ("data", J::Str(b64(png))),
        ]);
        blocks.push(obj(vec![("type", s("image")), ("source", source)]));
    }
    blocks.push(obj(vec![
        ("type", s("text")),
        ("text", s(prefix)),
        ("cache_control", ephemeral()),
    ]));
    if !transcript.is_empty() {
        blocks.push(obj(vec![("type", s("text")), ("text", s(transcript))]));
    }
    J::List(blocks)
}

// ── replies ────────────────────────────────────────────────────────────────

/// `(o.get(key) or {}).get(inner)`.
fn get_in<H: Host>(h: &mut H, o: &H::O, key: &str, inner: &str) -> Result<H::O, H::Err> {
    let v = h.get(o, key)?;
    if h.truthy(&v)? {
        h.get(&v, inner)
    } else {
        Ok(h.none())
    }
}

/// The text of a chat-completions reply.
pub fn openai_complete<H: Host>(h: &mut H, reply: &H::O) -> Result<H::O, H::Err> {
    let choices = h.get(reply, "choices")?;
    if !h.truthy(&choices)? {
        return Ok(h.text(""));
    }
    let choice = h.first(&choices)?;
    if h.is_none(&choice) {
        return Ok(h.text(""));
    }
    let finish = h.get(&choice, "finish_reason")?;
    if h.eq_str(&finish, "length")? {
        return Err(h.truncated(TRUNCATED));
    }
    let content = get_in(h, &choice, "message", "content")?;
    if h.truthy(&content)? {
        Ok(content)
    } else {
        Ok(h.text(""))
    }
}

/// The text of a Messages reply.
pub fn anthropic_complete<H: Host>(h: &mut H, reply: &H::O) -> Result<H::O, H::Err> {
    let stop = h.get(reply, "stop_reason")?;
    if h.eq_str(&stop, "max_tokens")? {
        return Err(h.truncated(TRUNCATED));
    }
    let content = h.get(reply, "content")?;
    let blocks = if h.truthy(&content)? {
        h.iter(&content)?
    } else {
        vec![]
    };
    let empty = h.text("");
    let mut parts = vec![];
    for b in blocks {
        let kind = h.get(&b, "type")?;
        if h.eq_str(&kind, "text")? {
            parts.push(h.get_or(&b, "text", &empty)?);
        }
    }
    h.join(parts)
}

/// A chat-completions stream: feed each chunk, then [`Self::finish`].
pub struct OpenAiStream<O> {
    /// The last truthy `finish_reason`.
    pub reason: Option<O>,
}

impl<O> Default for OpenAiStream<O> {
    fn default() -> Self {
        Self { reason: None }
    }
}

impl<O> OpenAiStream<O> {
    /// The text delta in `chunk`, if any.
    pub fn step<H: Host<O = O>>(&mut self, h: &mut H, chunk: &O) -> Result<Option<O>, H::Err> {
        let err = h.get(chunk, "error")?;
        if h.truthy(&err)? {
            let err = h.item(chunk, "error")?;
            let msg = format!("stream error: {}", h.to_str(&err)?);
            return Err(h.http_error(msg));
        }
        let choices = h.get(chunk, "choices")?;
        if !h.truthy(&choices)? {
            return Ok(None);
        }
        let choice = h.first(&choices)?;
        let finish = h.get(&choice, "finish_reason")?;
        if h.truthy(&finish)? {
            self.reason = Some(h.item(&choice, "finish_reason")?);
        }
        let content = get_in(h, &choice, "delta", "content")?;
        Ok(if h.truthy(&content)? {
            Some(content)
        } else {
            None
        })
    }

    pub fn finish<H: Host<O = O>>(&mut self, h: &mut H) -> Result<(), H::Err> {
        match self.reason.take() {
            Some(f) if h.eq_str(&f, "length")? => Err(h.truncated(TRUNCATED)),
            _ => Ok(()),
        }
    }
}

/// A Messages stream: feed each `(event, data)`, then [`Self::finish`].
pub struct AnthropicStream<O> {
    /// The last truthy `stop_reason`.
    pub reason: Option<O>,
}

impl<O> Default for AnthropicStream<O> {
    fn default() -> Self {
        Self { reason: None }
    }
}

impl<O> AnthropicStream<O> {
    fn error<H: Host<O = O>>(h: &mut H, data: &O) -> Result<H::Err, H::Err> {
        let err = h.get(data, "error")?;
        let msg = if h.truthy(&err)? {
            let m = h.get_or(&err, "message", &err)?;
            h.to_str(&m)?
        } else {
            "{}".to_owned() // `{}.get("message", {})`
        };
        Ok(h.http_error(format!("stream error: {msg}")))
    }

    /// The text delta in this event, if any.
    pub fn step<H: Host<O = O>>(
        &mut self,
        h: &mut H,
        event: &O,
        data: &O,
    ) -> Result<Option<O>, H::Err> {
        let kind = h.get_or(data, "type", event)?;
        if h.eq_str(&kind, "error")? {
            return Err(Self::error(h, data)?);
        }
        if h.eq_str(&kind, "content_block_delta")? {
            let delta = h.get(data, "delta")?;
            if !h.truthy(&delta)? {
                return Ok(None);
            }
            let t = h.get(&delta, "type")?;
            if h.eq_str(&t, "text_delta")? {
                let text = h.get(&delta, "text")?;
                if h.truthy(&text)? {
                    return Ok(Some(h.item(&delta, "text")?));
                }
            }
        } else if h.eq_str(&kind, "message_delta")? {
            let stop = get_in(h, data, "delta", "stop_reason")?;
            if h.truthy(&stop)? {
                self.reason = Some(stop);
            }
        }
        Ok(None)
    }

    pub fn finish<H: Host<O = O>>(&mut self, h: &mut H) -> Result<(), H::Err> {
        match self.reason.take() {
            Some(s) if h.eq_str(&s, "max_tokens")? => Err(h.truncated(TRUNCATED)),
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_like_python() {
        assert_eq!(b64(b""), "");
        assert_eq!(b64(b"f"), "Zg==");
        assert_eq!(b64(b"fo"), "Zm8=");
        assert_eq!(b64(b"foobar"), "Zm9vYmFy");
        assert_eq!(b64(&[0xff, 0xfe, 0xfd, 0x00]), "//79AA==");
    }

    #[test]
    fn endpoints_and_choices() {
        let e = openai_endpoint("https://openrouter.ai/api/v1//", "k");
        assert!(e.is_openrouter && !e.is_local);
        assert_eq!(e.url, "https://openrouter.ai/api/v1/chat/completions");
        assert_eq!(
            e.headers,
            [("Authorization".to_owned(), "Bearer k".to_owned())]
        );
        assert!(
            openai_endpoint("http://localhost:8890/v1", "")
                .headers
                .is_empty()
        );
        assert_eq!(
            choose("openai", "http://127.0.0.1:1/v1", "", "E", ""),
            Choice::OpenAi
        );
        assert!(
            matches!(choose("openai", "https://x/v1", "", "E", ""), Choice::Unavailable(m) if m.contains("$E"))
        );
        assert!(
            matches!(choose("anthropic", "", "", "", ""), Choice::Unavailable(m) if m.contains("ANTHROPIC_API_KEY"))
        );
    }
}
