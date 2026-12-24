//! `Transformer` (`wldictate/transform.py`): resolves the active profile
//! and turns transcripts into final text. Decisions (profile checks, the
//! system prompt, app hints, screenshot policy) are
//! `wldictate-core::transform::transformer`; the call flow is here.

use wldictate_core::config::raw::{Map, Raw};
use wldictate_core::transform::backend::{self as be, Choice, J};
use wldictate_core::transform::prompt::{self, Context, clean_output};
use wldictate_core::transform::transformer as tf;
use wldictate_io::context::{self as ctx, Out as CtxOut, Read, ScreenContext};

use super::emit::{Env, focused_window, guess_wayland_env};
use super::llm::{Backend, TErr, dumps};
use super::load::Keys;
use super::proc::{self, Fail};
use crate::cfg::{at, ctx_key, f64_at, i64_at, map_at, str_at, strs_at};

/// One chat message as `json.dumps({"role": ..., "content": ...})`.
fn message(role: &str, content: J<String>) -> String {
    dumps(J::Obj(vec![
        ("role", J::Str(role.to_owned())),
        ("content", content),
    ]))
}

/// Prior (transcript, output) exchanges as chat turns, so follow-up
/// commands ("make that shorter") can resolve what "that" is.
fn history_messages(history: &[(String, String)]) -> Vec<String> {
    let turn = |role: &str, content: &str| message(role, J::Str(content.to_owned()));
    history
        .iter()
        .flat_map(|(t, o)| [turn("user", t), turn("assistant", o)])
        .collect()
}

/// Commands for the context capture, run with the guessed Wayland env.
struct CtxHost(Env);

impl ctx::Host for CtxHost {
    type Err = String;
    fn run(&mut self, argv: &[String], timeout: f64, read: Read) -> Result<(i64, CtxOut), String> {
        let d = proc::run(argv, None, &self.0, timeout).map_err(|f| match f {
            Fail::Timeout(m) | Fail::NotFound(m) | Fail::Os(m) => m,
        })?;
        let out = match read {
            Read::Bytes => CtxOut::Bytes(d.stdout_raw),
            _ => CtxOut::Text(d.stdout),
        };
        Ok((d.code, out))
    }
    fn focused_window(&mut self) -> Result<(String, String), String> {
        Ok(focused_window(&self.0))
    }
}

pub struct Transformer {
    model: String,
    backend: Backend,
    system: String,
    hints: Vec<(String, String)>,
    screenshot: bool,
    max_chars: i64,
    max_tokens: i64,
    timeout_s: f64,
}

impl Transformer {
    /// Err is `TransformUnavailable(msg)`.
    pub fn new(cfg: &Map) -> Result<Self, String> {
        let name = str_at(cfg, &["contextual", "profile"]);
        let profile = ["contextual", "profiles", name];
        let exists = matches!(at(cfg, &profile), Some(Raw::Map(_)));
        let field = |f: &str| str_at(cfg, &["contextual", "profiles", name, f]);
        if let Some(e) = tf::profile_error(name, exists, field("model")) {
            return Err(e);
        }
        let key = be::resolve_api_key(&mut Keys, field("api_key_file"), field("api_key_env"))
            .unwrap_or_default();
        let (base, kenv, kfile) = (
            field("base_url"),
            field("api_key_env"),
            field("api_key_file"),
        );
        let backend = match be::choose(field("backend"), base, &key, kenv, kfile) {
            Choice::Unavailable(msg) => return Err(msg),
            Choice::Anthropic => Backend::Anthropic(be::anthropic_headers(&key)),
            Choice::OpenAi => Backend::OpenAi(be::openai_endpoint(base, &key)),
        };
        let hints = map_at(cfg, &["contextual", "app_hints"])
            .iter()
            .map(|(k, v)| (k.text.clone(), v.as_str().to_owned()))
            .collect();
        Ok(Self {
            model: field("model").to_owned(),
            screenshot: tf::include_screenshot(
                str_at(cfg, &ctx_key("screenshot")),
                backend.is_local(),
            ),
            backend,
            system: tf::system_prompt(
                str_at(cfg, &ctx_key("persona")),
                &strs_at(cfg, &ctx_key("vocabulary")),
            ),
            hints: tf::lower_hints(hints),
            max_chars: i64_at(cfg, &ctx_key("context_max_chars"), 4000),
            max_tokens: i64_at(cfg, &ctx_key("max_output_tokens"), 1000),
            timeout_s: f64_at(cfg, &ctx_key("timeout_s"), 10.0),
        })
    }

    /// Capture screen context now (runs on the transform thread).
    pub fn prefetch_context(&self) -> ScreenContext {
        let mut env: Env = super::proc::process_env();
        guess_wayland_env(&mut env);
        ctx::capture_context(&mut CtxHost(env), self.max_chars, self.screenshot).unwrap_or_default()
    }

    /// The user message: the prefix (window/selection/clipboard/app hint,
    /// ending at "TRANSCRIPT:") is byte-identical between the prewarm
    /// request and the real one, so backend prompt caches cover all but
    /// the words actually spoken.
    fn user_message(&self, c: &ScreenContext, transcript: &str) -> String {
        let view = Context {
            window_class: &c.window_class,
            window_title: &c.window_title,
            selection: &c.selection,
            clipboard: &c.clipboard,
        };
        let hint = tf::app_hint(&self.hints, &c.window_class);
        let prefix = prompt::user_prefix(&view, hint);
        let content = self
            .backend
            .user_content(&prefix, transcript, c.screenshot.as_deref());
        message("user", J::Host(content))
    }

    fn messages(&self, history: &[(String, String)], c: &ScreenContext, t: &str) -> Vec<String> {
        let mut m = history_messages(history);
        m.push(self.user_message(c, t));
        m
    }

    /// Best-effort speculative prefill: everything but the transcript.
    pub fn prewarm(&self, c: &ScreenContext, history: &[(String, String)]) {
        let m = self.messages(history, c, "");
        self.backend
            .prewarm(&self.system, &m, &self.model, self.timeout_s);
    }

    fn context(&self, given: Option<ScreenContext>) -> ScreenContext {
        given.unwrap_or_else(|| self.prefetch_context())
    }

    pub fn transform(
        &self,
        transcript: &str,
        given: Option<ScreenContext>,
        history: &[(String, String)],
    ) -> Result<String, String> {
        let m = self.messages(history, &self.context(given), transcript);
        let raw = self
            .backend
            .complete(
                &self.system,
                &m,
                &self.model,
                self.max_tokens,
                self.timeout_s,
            )
            .map_err(|e| e.to_string())?;
        let text = clean_output(&raw);
        if text.is_empty() {
            return Err(tf::EMPTY_OUTPUT.to_owned());
        }
        Ok(text)
    }

    /// Raw output deltas as they generate (the caller cleans/applies);
    /// `sink` returns false to abandon the stream.
    pub fn transform_stream(
        &self,
        transcript: &str,
        given: Option<ScreenContext>,
        history: &[(String, String)],
        sink: &mut dyn FnMut(String) -> bool,
    ) -> Result<(), String> {
        let m = self.messages(history, &self.context(given), transcript);
        self.backend
            .complete_stream(
                &self.system,
                &m,
                &self.model,
                self.max_tokens,
                self.timeout_s,
                sink,
            )
            .map_err(|e: TErr| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use wldictate_core::config::{defaults, raw::section, raw::set};

    /// A one-shot HTTP server: reads a request, sends `reply`; returns the
    /// URL and the request text.
    fn serve(
        content_type: &'static str,
        reply: &'static str,
    ) -> (String, std::thread::JoinHandle<String>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", l.local_addr().unwrap());
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = vec![0u8; 65536];
            let mut got = 0;
            loop {
                got += s.read(&mut buf[got..]).unwrap();
                let text = String::from_utf8_lossy(&buf[..got]).into_owned();
                let Some((head, body)) = text.split_once("\r\n\r\n") else {
                    continue;
                };
                let len = head
                    .lines()
                    .find_map(|l| {
                        l.to_lowercase()
                            .strip_prefix("content-length: ")
                            .map(|v| v.parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                if body.len() >= len {
                    break;
                }
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                reply.len()
            );
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(reply.as_bytes()).unwrap();
            String::from_utf8_lossy(&buf[..got]).into_owned()
        });
        (url, t)
    }

    fn transformer(url: &str) -> Transformer {
        let mut cfg = defaults::config();
        let c = section(&mut cfg, "contextual");
        set(
            section(section(c, "profiles"), "local"),
            "base_url",
            Raw::str(url),
        );
        Transformer::new(&cfg).unwrap()
    }

    #[test]
    fn transform_and_stream_against_a_local_server() {
        let ok = r#"{"choices":[{"message":{"content":"<think>x</think>Hello there."},"finish_reason":"stop"}]}"#;
        let (url, req) = serve("application/json", ok);
        let t = transformer(&url);
        let out = t
            .transform(
                "hello there",
                Some(ScreenContext::default()),
                &[("a".into(), "b".into())],
            )
            .unwrap();
        assert_eq!(out, "Hello there.");
        let req = req.join().unwrap();
        assert!(req.starts_with("POST /v1/chat/completions"), "{req}");
        assert!(
            req.contains("\"role\": \"assistant\"") && req.contains("TRANSCRIPT:\\nhello there")
        );

        let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\" you\"},\"finish_reason\":\"length\"}]}\n\ndata: [DONE]\n\n";
        let (url, req) = serve("text/event-stream", sse);
        let mut got = vec![];
        let r = transformer(&url).transform_stream(
            "hi",
            Some(ScreenContext::default()),
            &[],
            &mut |d| {
                got.push(d);
                true
            },
        );
        assert_eq!(got, ["Hi", " you"]);
        assert_eq!(r.unwrap_err(), "output hit max_output_tokens mid-rewrite");
        assert!(req.join().unwrap().contains("\"stream\": true"));
    }

    #[test]
    fn unavailable_profiles_report_like_python() {
        let mut cfg = defaults::config();
        set(section(&mut cfg, "contextual"), "profile", Raw::str("nope"));
        assert_eq!(
            Transformer::new(&cfg).err().unwrap(),
            "unknown contextual profile 'nope'"
        );
    }
}
