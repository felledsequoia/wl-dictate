//! Server-sent events over a JSON POST (`httpclient.stream_sse`): chat
//! completions and Anthropic messages with `stream: true`.

use std::io::{BufRead, BufReader};

use serde_json::Value;
use ureq::BodyReader;

use crate::http::{HttpError, JSON_TYPE, send, stream_agent};
use wldictate_core::pycompat::{is_space, strip};

/// OpenAI-style end of stream.
pub const SSE_DONE: &str = "[DONE]";
const EVENT_STREAM: &str = "text/event-stream";

/// One server-sent event: (event name, data).
pub type Event = (Option<String>, String);

/// (event, data) pairs from SSE lines, as `httpclient._sse_events` read
/// them: a blank line ends an event, `:` lines are comments, `data:` lines
/// join with newlines.
#[derive(Debug, Default)]
pub struct SseParser {
    event: Option<String>,
    data: Vec<String>,
}

impl SseParser {
    /// Feed one raw line (its line ending included or not).
    pub fn line(&mut self, raw: &[u8]) -> Option<Event> {
        let text = String::from_utf8_lossy(raw);
        let line = text.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            let out = self.take();
            self.event = None;
            return out;
        }
        if line.starts_with(':') {
            return None; // comment / keep-alive
        }
        if let Some(name) = line.strip_prefix("event:") {
            self.event = Some(strip(name).to_owned());
        } else if let Some(data) = line.strip_prefix("data:") {
            self.data.push(data.trim_start_matches(is_space).to_owned());
        }
        None
    }

    /// The event still open at the end of the stream.
    pub fn take(&mut self) -> Option<Event> {
        if self.data.is_empty() {
            return None;
        }
        let data = std::mem::take(&mut self.data).join("\n");
        Some((self.event.take(), data))
    }
}

/// An open event stream. Dropping it closes the connection (cancel).
pub struct SseStream {
    reader: Option<BufReader<BodyReader<'static>>>,
    parser: SseParser,
}

fn read_error(e: &std::io::Error) -> HttpError {
    let timed_out = e.kind() == std::io::ErrorKind::TimedOut
        || e.get_ref()
            .and_then(|i| i.downcast_ref::<ureq::Error>())
            .is_some_and(|u| matches!(u, ureq::Error::Timeout(_)));
    let msg = if timed_out {
        "timed out reading the stream".to_owned()
    } else {
        format!("connection lost reading the stream: {e}")
    };
    HttpError {
        message: msg,
        status: None,
    }
}

impl SseStream {
    /// The next raw event; `None` at the end of the stream.
    fn next_raw(&mut self) -> Result<Option<Event>, HttpError> {
        let mut line = Vec::new();
        loop {
            let Some(reader) = self.reader.as_mut() else {
                return Ok(None);
            };
            line.clear();
            let n = reader.read_until(b'\n', &mut line).map_err(|e| {
                self.reader = None;
                read_error(&e)
            })?;
            if n == 0 {
                self.reader = None;
                return Ok(self.parser.take());
            }
            if let Some(ev) = self.parser.line(&line) {
                return Ok(Some(ev));
            }
        }
    }

    /// The next `(event, json)`; `None` at the end or at `data: [DONE]`.
    /// Events whose data is not JSON are skipped, like the SDKs.
    pub fn next_event(&mut self) -> Result<Option<(Option<String>, Value)>, HttpError> {
        while let Some((event, data)) = self.next_raw()? {
            if data == SSE_DONE {
                self.close();
                return Ok(None);
            }
            if let Ok(v) = serde_json::from_str::<Value>(&data) {
                return Ok(Some((event, v)));
            }
        }
        Ok(None)
    }

    /// Close the connection now.
    pub fn close(&mut self) {
        self.reader = None;
    }
}

/// POST a JSON body (already serialized) and open its event stream.
pub fn stream_sse(
    url: &str,
    body: &[u8],
    headers: &[(String, String)],
    timeout_s: f64,
) -> Result<SseStream, HttpError> {
    let mut all = vec![("Content-Type".to_owned(), JSON_TYPE.to_owned())];
    all.extend(
        headers
            .iter()
            .filter(|(k, _)| !k.eq_ignore_ascii_case("accept"))
            .cloned(),
    );
    all.push(("Accept".to_owned(), EVENT_STREAM.to_owned()));
    let resp = send(&stream_agent(timeout_s), url, body, &all, timeout_s)?;
    let reader = resp.into_body().into_with_config().limit(u64::MAX).reader();
    Ok(SseStream {
        reader: Some(BufReader::new(reader)),
        parser: SseParser::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn events(text: &str) -> Vec<Event> {
        let mut p = SseParser::default();
        let mut out: Vec<Event> = text
            .split_inclusive('\n')
            .filter_map(|l| p.line(l.as_bytes()))
            .collect();
        out.extend(p.take());
        out
    }

    #[test]
    fn parses_events_comments_and_multiline_data() {
        let got = events(
            ": keep-alive\r\nevent: delta\r\ndata: {\"a\":1}\r\n\r\ndata: x\ndata:  y\n\nevent: e\n\ndata: tail",
        );
        assert_eq!(
            got,
            [
                (Some("delta".into()), "{\"a\":1}".into()),
                (None, "x\ny".into()),
                (None, "tail".into())
            ]
        );
    }
}
