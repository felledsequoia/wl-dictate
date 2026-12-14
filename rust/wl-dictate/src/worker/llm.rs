//! The LLM backends of contextual dictation (`OpenAICompatBackend`,
//! `AnthropicBackend` in `wldictate/transform.py`): request bodies, reply
//! parsing and streaming are `wldictate-core::transform::backend`; this
//! module is the transport (`wldictate-engines::{http,sse}`) and the host
//! reading JSON replies with Python's rules, so malformed replies fail
//! with the same exception names.

use std::fmt;

use serde_json::{Map, Value};
use wldictate_core::pycompat::py_repr;
use wldictate_core::transform::backend::{
    self as be, ANTHROPIC_URL, AnthropicStream, Host, J, OpenAiEndpoint, OpenAiStream,
};
use wldictate_engines::{http, sse};

/// A backend failure, as the Python exception it was.
#[derive(Debug)]
pub enum TErr {
    /// `TransformTruncated` (a `TransformError`: passed through unwrapped).
    Truncated(String),
    /// `httpclient.HttpError`.
    Http(String),
    /// Any other exception: (type name, message).
    Py(&'static str, String),
}

impl fmt::Display for TErr {
    /// `TransformError(f"{type}: {msg}")` text (`transform_wrap_error`).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TErr::Truncated(m) => f.write_str(m),
            TErr::Http(m) => write!(f, "HttpError: {m}"),
            TErr::Py(t, m) => write!(f, "{t}: {m}"),
        }
    }
}

fn http_err(e: http::HttpError) -> TErr {
    TErr::Http(e.message)
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python `str(v)` / `repr(v)` of a JSON value.
fn py_str(v: &Value, top: bool) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) if top => s.clone(),
        Value::String(s) => py_repr(s),
        Value::Array(a) => {
            let items: Vec<String> = a.iter().map(|x| py_str(x, false)).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(m) => {
            let items: Vec<String> = m
                .iter()
                .map(|(k, x)| format!("{}: {}", py_repr(k), py_str(x, false)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// JSON replies read with Python's operations.
struct Json;

fn no_get(o: &Value) -> TErr {
    TErr::Py(
        "AttributeError",
        format!("'{}' object has no attribute 'get'", type_name(o)),
    )
}

impl Host for Json {
    type O = Value;
    type Err = TErr;
    fn get(&mut self, o: &Value, key: &str) -> Result<Value, TErr> {
        match o {
            Value::Object(m) => Ok(m.get(key).cloned().unwrap_or(Value::Null)),
            _ => Err(no_get(o)),
        }
    }
    fn get_or(&mut self, o: &Value, key: &str, default: &Value) -> Result<Value, TErr> {
        match o {
            Value::Object(m) => Ok(m.get(key).unwrap_or(default).clone()),
            _ => Err(no_get(o)),
        }
    }
    fn item(&mut self, o: &Value, key: &str) -> Result<Value, TErr> {
        match o {
            Value::Object(m) => m
                .get(key)
                .cloned()
                .ok_or_else(|| TErr::Py("KeyError", py_repr(key))),
            _ => Err(TErr::Py(
                "TypeError",
                format!(
                    "{} indices must be integers or slices, not str",
                    type_name(o)
                ),
            )),
        }
    }
    fn first(&mut self, o: &Value) -> Result<Value, TErr> {
        match o {
            Value::Array(a) => a
                .first()
                .cloned()
                .ok_or(TErr::Py("IndexError", "list index out of range".into())),
            Value::String(s) => s
                .chars()
                .next()
                .map(|c| Value::String(c.to_string()))
                .ok_or(TErr::Py("IndexError", "string index out of range".into())),
            Value::Object(_) => Err(TErr::Py("KeyError", "0".into())),
            _ => Err(TErr::Py(
                "TypeError",
                format!("'{}' object is not subscriptable", type_name(o)),
            )),
        }
    }
    fn truthy(&mut self, o: &Value) -> Result<bool, TErr> {
        Ok(match o {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Number(n) => n.as_f64() != Some(0.0),
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(m) => !m.is_empty(),
        })
    }
    fn is_none(&mut self, o: &Value) -> bool {
        o.is_null()
    }
    fn eq_str(&mut self, o: &Value, s: &str) -> Result<bool, TErr> {
        Ok(o.as_str() == Some(s))
    }
    fn iter(&mut self, o: &Value) -> Result<Vec<Value>, TErr> {
        match o {
            Value::Array(a) => Ok(a.clone()),
            Value::Object(m) => Ok(m.keys().map(|k| Value::String(k.clone())).collect()),
            Value::String(s) => Ok(s.chars().map(|c| Value::String(c.to_string())).collect()),
            _ => Err(TErr::Py(
                "TypeError",
                format!("'{}' object is not iterable", type_name(o)),
            )),
        }
    }
    fn to_str(&mut self, o: &Value) -> Result<String, TErr> {
        Ok(py_str(o, true))
    }
    fn text(&mut self, s: &str) -> Value {
        Value::String(s.to_owned())
    }
    fn none(&mut self) -> Value {
        Value::Null
    }
    fn join(&mut self, parts: Vec<Value>) -> Result<Value, TErr> {
        let mut out = String::new();
        for (i, p) in parts.iter().enumerate() {
            let Value::String(s) = p else {
                let msg = format!(
                    "sequence item {i}: expected str instance, {} found",
                    type_name(p)
                );
                return Err(TErr::Py("TypeError", msg));
            };
            out.push_str(s);
        }
        Ok(Value::String(out))
    }
    fn truncated(&mut self, msg: &str) -> TErr {
        TErr::Truncated(msg.to_owned())
    }
    fn http_error(&mut self, msg: String) -> TErr {
        TErr::Http(msg)
    }
}

/// A request body as JSON (host values go in as they are).
fn value(j: J<Value>) -> Value {
    match j {
        J::Str(s) => Value::String(s),
        J::Int(i) => Value::from(i),
        J::Bool(b) => Value::Bool(b),
        J::List(items) => Value::Array(items.into_iter().map(value).collect()),
        J::Obj(fields) => Value::Object(
            fields
                .into_iter()
                .map(|(k, v)| (k.to_owned(), value(v)))
                .collect::<Map<String, Value>>(),
        ),
        J::Host(v) => v,
    }
}

pub enum Backend {
    OpenAi(OpenAiEndpoint),
    Anthropic(Vec<(String, String)>),
}

/// The text of a reply; a non-string is Python's later `TypeError`.
fn as_text(v: Value) -> Result<String, TErr> {
    match v {
        Value::String(s) => Ok(s),
        other => Err(TErr::Py(
            "TypeError",
            format!("expected string, got {}", type_name(&other)),
        )),
    }
}

impl Backend {
    /// Local servers only: remote calls cost money (OpenAI-compatible);
    /// Anthropic is never local.
    pub fn is_local(&self) -> bool {
        matches!(self, Backend::OpenAi(e) if e.is_local)
    }

    fn url_headers(&self) -> (&str, &[(String, String)]) {
        match self {
            Backend::OpenAi(e) => (&e.url, &e.headers),
            Backend::Anthropic(h) => (ANTHROPIC_URL, h),
        }
    }

    fn body(
        &self,
        system: &str,
        messages: Vec<Value>,
        model: &str,
        max: i64,
        stream: bool,
    ) -> Value {
        let j = match self {
            Backend::OpenAi(e) => be::openai_body(system, messages, model, max, e.is_openrouter),
            Backend::Anthropic(_) => be::anthropic_body(system, Value::Array(messages), model, max),
        };
        value(if stream { be::streaming(j) } else { j })
    }

    fn post(&self, body: &Value, timeout_s: f64) -> Result<Value, TErr> {
        let (url, headers) = self.url_headers();
        let bytes = serde_json::to_vec(body).map_err(|e| TErr::Py("TypeError", e.to_string()))?;
        http::post_json(url, &bytes, headers, timeout_s)
            .map(Value::Object)
            .map_err(http_err)
    }

    /// The user message content (`user_content` of each backend).
    pub fn user_content(&self, prefix: &str, transcript: &str, shot: Option<&[u8]>) -> Value {
        value(match self {
            Backend::OpenAi(_) => be::openai_user_content(prefix, transcript, shot),
            Backend::Anthropic(_) => be::anthropic_user_content(prefix, transcript, shot),
        })
    }

    /// Speculative prefill (`prewarm`): a 1-token (llama.cpp, local only)
    /// or `max_tokens: 0` (Anthropic) request whose reply is ignored.
    pub fn prewarm(&self, system: &str, messages: Vec<Value>, model: &str, timeout_s: f64) {
        let max = match self {
            Backend::OpenAi(e) if e.is_local => 1,
            Backend::OpenAi(_) => return,
            Backend::Anthropic(_) => 0,
        };
        let _ = self.post(&self.body(system, messages, model, max, false), timeout_s);
    }

    pub fn complete(
        &self,
        system: &str,
        messages: Vec<Value>,
        model: &str,
        max_tokens: i64,
        timeout_s: f64,
    ) -> Result<String, TErr> {
        let body = self.body(system, messages, model, max_tokens, false);
        let reply = self.post(&body, timeout_s)?;
        as_text(match self {
            Backend::OpenAi(_) => be::openai_complete(&mut Json, &reply)?,
            Backend::Anthropic(_) => be::anthropic_complete(&mut Json, &reply)?,
        })
    }

    /// `complete_stream`: each text delta goes to `sink`.
    pub fn complete_stream(
        &self,
        system: &str,
        messages: Vec<Value>,
        model: &str,
        max_tokens: i64,
        timeout_s: f64,
        sink: &mut dyn FnMut(String),
    ) -> Result<(), TErr> {
        let body = self.body(system, messages, model, max_tokens, true);
        let (url, headers) = self.url_headers();
        let bytes = serde_json::to_vec(&body).map_err(|e| TErr::Py("TypeError", e.to_string()))?;
        let mut stream = sse::stream_sse(url, &bytes, headers, timeout_s).map_err(http_err)?;
        let mut openai = OpenAiStream::default();
        let mut anthropic = AnthropicStream::default();
        while let Some((event, data)) = stream.next_event().map_err(http_err)? {
            let delta = match self {
                Backend::OpenAi(_) => openai.step(&mut Json, &data)?,
                Backend::Anthropic(_) => {
                    let ev = event.map_or(Value::Null, Value::String);
                    anthropic.step(&mut Json, &ev, &data)?
                }
            };
            if let Some(Value::String(t)) = delta {
                sink(t);
            }
        }
        match self {
            Backend::OpenAi(_) => openai.finish(&mut Json),
            Backend::Anthropic(_) => anthropic.finish(&mut Json),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn replies_parse_and_fail_like_python() {
        let ok = json!({"choices": [{"message": {"content": "Hi."}}]});
        let r = be::openai_complete(&mut Json, &ok).unwrap();
        assert_eq!(r, json!("Hi."));
        let cut = json!({"choices": [{"finish_reason": "length"}]});
        let e = be::openai_complete(&mut Json, &cut).unwrap_err();
        assert_eq!(e.to_string(), "output hit max_output_tokens mid-rewrite");
        let e = be::openai_complete(&mut Json, &json!([])).unwrap_err();
        assert_eq!(
            e.to_string(),
            "AttributeError: 'list' object has no attribute 'get'"
        );
        let e = be::openai_complete(&mut Json, &json!({"choices": []})).unwrap();
        assert_eq!(e, json!(""));
    }

    #[test]
    fn bodies_carry_stream_flag_and_openrouter_reasoning() {
        let b = Backend::OpenAi(be::openai_endpoint("https://openrouter.ai/api/v1", "k"));
        let v = b.body(
            "sys",
            vec![json!({"role": "user", "content": "x"})],
            "m",
            5,
            true,
        );
        assert_eq!(v["stream"], json!(true));
        assert_eq!(v["reasoning"], json!({"exclude": true}));
        assert_eq!(v["messages"][0]["role"], json!("system"));
        assert!(!b.is_local());
        assert_eq!(py_str(&json!({"a": ["x", 1]}), true), "{'a': ['x', 1]}");
    }
}
