//! `TransformCoordinator` (`wldictate/transform.py`): bridges the session
//! loop and the LLM thread. Decisions and stream state are
//! `wldictate-core::transform::coordinator`; this module owns the single
//! transform thread, the result channels, the history and the poll/drain
//! loops.
//!
//! Invariants (as in Python): `submit`/`cancel_pending`/`poll`/`drain` run
//! only on the session-loop thread; the transform thread only does LLM
//! I/O and context capture (strings cross the boundary), so the emitter
//! and formatter are touched only between an utterance's `finalize()` and
//! the next `begin_utterance()`.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use wldictate_core::pycompat::strip;
use wldictate_core::textproc::TextFormatter;
use wldictate_core::transform::coordinator::{Coordinator, Host, MAX_BACKSPACES, TIMED_OUT};
use wldictate_io::context::ScreenContext;

use super::render::Render;
use super::transformer::Transformer;
use super::{NOTIFY_MS, NOTIFY_TITLE, Out};

/// Last few (transcript -> model reply) exchanges: lets follow-up commands
/// resolve "that"/"it" and powers revise-in-place.
const HISTORY_LEN: usize = 4;
/// One blocking wait of the drain loop.
const DRAIN_STEP: Duration = Duration::from_millis(50);
/// The transform job ended without a reply (it panicked, or the transform
/// thread is gone so it never ran).
const LOST: &str = "transform thread stopped without a reply";
/// [`Coord::live`] after shutdown: no generation is ever negative, so every
/// job still queued or streaming is stale.
const SHUT_DOWN: i64 = -1;

/// The core's host over this coordinator's parts (disjoint field borrows).
macro_rules! host {
    ($s:ident, $fmt:ident) => {
        H {
            render: &$s.render,
            fmt: &mut *$fmt,
            history: &mut $s.history,
            out: &$s.out,
        }
    };
}

type Job = Box<dyn FnOnce() + Send>;
type History = VecDeque<(String, String)>;
type Prefetched = Arc<Mutex<Option<(i64, ScreenContext)>>>;
/// The current generation, as the transform thread sees it.
type Live = Arc<AtomicI64>;

/// The job's utterance is still the current one (not superseded).
fn current(live: &AtomicI64, generation: i64) -> bool {
    live.load(Ordering::SeqCst) == generation
}

/// `ThreadPoolExecutor(max_workers=1)`: jobs run in order; after shutdown
/// the queued ones are dropped.
struct Pool {
    tx: Option<Sender<Job>>,
    closed: Arc<AtomicBool>,
}

impl Pool {
    fn new() -> Self {
        let (tx, rx) = channel::<Job>();
        let closed = Arc::new(AtomicBool::new(false));
        let flag = closed.clone();
        let spawned = std::thread::Builder::new()
            .name("transform".into())
            .spawn(move || {
                for job in rx {
                    if flag.load(Ordering::SeqCst) {
                        break;
                    }
                    job();
                }
            });
        // No thread: submissions go nowhere and the drain budget expires.
        Self {
            tx: spawned.ok().map(|_| tx),
            closed,
        }
    }

    fn submit(&self, job: Job) {
        if let Some(tx) = &self.tx {
            let _ = tx.send(job);
        }
    }

    /// `shutdown(wait=False, cancel_futures=True)`.
    fn shutdown(&mut self) {
        self.closed.store(true, Ordering::SeqCst);
        self.tx = None;
    }
}

enum Ev {
    Delta(String),
    Done,
    Error(String),
}

/// A non-streamed transform in flight.
struct Pending {
    rx: Receiver<Result<String, String>>,
    generation: i64,
    original: String,
    merge_all: bool,
}

/// The emitter (render proxy), formatter, history, notifications and the
/// error channel as the core decisions see them.
struct H<'a> {
    render: &'a Render,
    fmt: &'a mut TextFormatter,
    history: &'a mut History,
    out: &'a Out,
}

impl Host for H<'_> {
    type Err = Infallible;
    fn merge_previous(&mut self) -> Result<bool, Infallible> {
        Ok(self.render.merge_previous())
    }
    fn logical(&mut self) -> Result<String, Infallible> {
        Ok(self.render.logical())
    }
    fn has_publish(&mut self) -> Result<bool, Infallible> {
        Ok(true)
    }
    fn publish(&mut self, text: &str) -> Result<(), Infallible> {
        self.render.publish_with(text, Some(MAX_BACKSPACES));
        Ok(())
    }
    fn sync(&mut self, text: &str, bulk: bool) -> Result<bool, Infallible> {
        Ok(self.render.sync_with(text, Some(MAX_BACKSPACES), bulk))
    }
    fn reseed(&mut self, text: &str) -> Result<(), Infallible> {
        self.fmt.reseed(text);
        Ok(())
    }
    fn end_utterance(&mut self) -> Result<String, Infallible> {
        Ok(self.fmt.end_utterance())
    }
    fn has_history(&mut self) -> Result<bool, Infallible> {
        Ok(!self.history.is_empty())
    }
    fn history_append(&mut self, transcript: &str, reply: &str) -> Result<(), Infallible> {
        if self.history.len() == HISTORY_LEN {
            self.history.pop_front();
        }
        self.history
            .push_back((transcript.to_owned(), reply.to_owned()));
        Ok(())
    }
    fn notify(&mut self, msg: &str, timeout_ms: Option<i64>) -> Result<(), Infallible> {
        let ms = timeout_ms.map_or(NOTIFY_MS, |t| u32::try_from(t.max(0)).unwrap_or(NOTIFY_MS));
        wldictate_io::notify::notify(msg, NOTIFY_TITLE, ms);
        Ok(())
    }
    fn on_error(&mut self, msg: &str) -> Result<(), Infallible> {
        self.out.emit("error", None, Some(msg));
        Ok(())
    }
}

/// Settings from `contextual.*`.
pub struct Settings {
    pub timeout_s: f64,
    pub notify: bool,
    pub stream: bool,
}

pub struct Coord {
    core: Coordinator,
    tf: Arc<Transformer>,
    render: Arc<Render>,
    out: Out,
    timeout_s: f64,
    stream_enabled: bool,
    history: History,
    pool: Pool,
    prefetched: Prefetched,
    /// `core.generation` for the jobs: one queued for a superseded
    /// utterance is skipped and a superseded stream stops at its next
    /// delta, so the single transform thread (and the LLM server) are free
    /// for the new utterance's prefetch and rewrite at once.
    live: Live,
    events: Option<Receiver<Ev>>,
    pending: Option<Pending>,
}

fn prefetched_for(p: &Prefetched, generation: i64) -> Option<ScreenContext> {
    let g = p.lock().unwrap_or_else(|e| e.into_inner());
    g.as_ref()
        .filter(|(gen_, _)| *gen_ == generation)
        .map(|(_, c)| c.clone())
}

impl Coord {
    pub fn new(tf: Arc<Transformer>, render: Arc<Render>, out: Out, s: &Settings) -> Self {
        let core = Coordinator::new(s.notify);
        let live = Arc::new(AtomicI64::new(core.generation));
        Self {
            core,
            tf,
            render,
            out,
            timeout_s: s.timeout_s,
            stream_enabled: s.stream,
            history: History::new(),
            pool: Pool::new(),
            prefetched: Arc::default(),
            live,
            events: None,
            pending: None,
        }
    }

    /// The live stream's events, if a stream is running.
    fn streaming(&self) -> bool {
        self.events.is_some() && self.core.stream.is_some()
    }

    /// Utterance started: capture context and prewarm the LLM now, hiding
    /// both costs under the user's own speech time.
    pub fn prefetch(&mut self) {
        let generation = self.core.generation;
        let history: Vec<_> = self.history.iter().cloned().collect();
        let (tf, slot, live) = (self.tf.clone(), self.prefetched.clone(), self.live.clone());
        self.pool.submit(Box::new(move || {
            if !current(&live, generation) {
                return; // superseded while queued
            }
            let context = tf.prefetch_context();
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((generation, context.clone()));
            if current(&live, generation) {
                tf.prewarm(&context, &history);
            }
        }));
    }

    /// Queue the finalized utterance text; `merge_all`: the text spans a
    /// long-speech rollover chain, so the replacement rewrites all of it.
    pub fn submit(&mut self, final_text: &str, merge_all: bool, fmt: &mut TextFormatter) {
        if strip(final_text).is_empty() {
            return;
        }
        let generation = self.core.generation;
        let transcript = strip(final_text).to_owned();
        let history: Vec<_> = self.history.iter().cloned().collect();
        let (tf, pre, live) = (self.tf.clone(), self.prefetched.clone(), self.live.clone());
        if self.stream_enabled {
            let (tx, rx) = channel();
            self.pool.submit(Box::new(move || {
                if !current(&live, generation) {
                    return; // superseded while queued
                }
                let ctx = prefetched_for(&pre, generation);
                // False stops the stream: the reply is no longer wanted.
                let mut sink =
                    |d: String| tx.send(Ev::Delta(d)).is_ok() && current(&live, generation);
                let r = tf.transform_stream(&transcript, ctx, &history, &mut sink);
                let _ = tx.send(r.map_or_else(Ev::Error, |()| Ev::Done));
            }));
            self.events = Some(rx);
            self.core.begin_stream(final_text, merge_all);
        } else {
            let (tx, rx) = channel();
            self.pool.submit(Box::new(move || {
                if !current(&live, generation) {
                    return; // superseded while queued
                }
                // Runs after any prefetch task (same single-worker pool).
                let ctx = prefetched_for(&pre, generation);
                let _ = tx.send(tf.transform(&transcript, ctx, &history));
            }));
            self.pending = Some(Pending {
                rx,
                generation,
                original: final_text.to_owned(),
                merge_all,
            });
        }
        let _ = self.core.submitted(&mut host!(self, fmt));
    }

    /// A new utterance is starting: discard in-flight work. A streamed
    /// rewrite that had started replacing the screen puts the full dictated
    /// text back (published, non-blocking).
    pub fn cancel_pending(&mut self, fmt: &mut TextFormatter) {
        self.pending = None;
        let _ = self.core.cancel_pending(&mut host!(self, fmt));
        self.live.store(self.core.generation, Ordering::SeqCst);
    }

    /// Apply completed/streaming transform work.
    pub fn poll(&mut self, fmt: &mut TextFormatter) {
        if self.streaming() {
            self.poll_stream(fmt, false);
            return;
        }
        let Some(p) = &self.pending else { return };
        let res = match p.rx.try_recv() {
            Err(TryRecvError::Empty) => return,
            Ok(r) => r,
            Err(TryRecvError::Disconnected) => Err(LOST.into()),
        };
        let Some(p) = self.pending.take() else { return };
        if p.generation == self.core.generation {
            self.finish(fmt, res, &p.original, p.merge_all);
        }
    }

    /// Session stop: wait (bounded) for an in-flight transform and apply.
    pub fn drain(&mut self, fmt: &mut TextFormatter) {
        if self.streaming() {
            let deadline = Instant::now() + Duration::from_secs_f64(self.timeout_s.max(0.0));
            while self.streaming() && Instant::now() < deadline {
                self.poll_stream(fmt, true);
            }
            if self.streaming() {
                let _ = self.core.stream_timeout(&mut host!(self, fmt));
            }
            return;
        }
        let Some(p) = self.pending.take() else { return };
        if p.generation != self.core.generation {
            return;
        }
        let budget = Duration::from_secs_f64(self.timeout_s.max(0.0));
        match p.rx.recv_timeout(budget) {
            Ok(res) => self.finish(fmt, res, &p.original, p.merge_all),
            Err(RecvTimeoutError::Disconnected) => {
                self.finish(fmt, Err(LOST.into()), &p.original, p.merge_all);
            }
            Err(RecvTimeoutError::Timeout) => {
                let _ = self.core.fail(&mut host!(self, fmt), TIMED_OUT);
            }
        }
    }

    /// Apply the streamed events that have arrived. `block`: drain at
    /// session stop; wait a step for the first one, and restore the
    /// dictated text with a barrier (the render thread closes next).
    fn poll_stream(&mut self, fmt: &mut TextFormatter, block: bool) {
        if !self.streaming() || !self.core.stream_current() {
            return;
        }
        let mut progressed = false;
        loop {
            let Some(rx) = &self.events else { return };
            // `Err(true)`: the job is gone without Done/Error (it panicked
            // or never ran); nothing will arrive, and the drain loop would
            // spin on the dead channel until its deadline.
            let ev = if block && !progressed {
                rx.recv_timeout(DRAIN_STEP)
                    .map_err(|e| e == RecvTimeoutError::Disconnected)
            } else {
                rx.try_recv().map_err(|e| e == TryRecvError::Disconnected)
            };
            match ev {
                Err(false) => break,
                Err(true) => {
                    let _ = self.core.stream_error(&mut host!(self, fmt), LOST, block);
                    return;
                }
                Ok(Ev::Delta(d)) => {
                    self.core.stream_delta(&d);
                    progressed = true;
                }
                Ok(Ev::Error(msg)) => {
                    // Restores a partial replacement (the LLM side died).
                    let _ = self.core.stream_error(&mut host!(self, fmt), &msg, block);
                    return;
                }
                Ok(Ev::Done) => {
                    let _ = self.core.stream_done(&mut host!(self, fmt), block);
                    return;
                }
            }
        }
        if progressed {
            let _ = self.core.stream_progress(&mut host!(self, fmt));
        }
    }

    fn finish(
        &mut self,
        fmt: &mut TextFormatter,
        res: Result<String, String>,
        original: &str,
        merge_all: bool,
    ) {
        let mut h = host!(self, fmt);
        let _ = match res {
            Ok(text) => self.core.apply(&mut h, original, &text, merge_all),
            Err(msg) => self.core.fail(&mut h, &msg),
        };
    }

    /// After the drain: a stream it gave up on stops at its next delta.
    pub fn shutdown(&mut self) {
        self.live.store(SHUT_DOWN, Ordering::SeqCst);
        self.pool.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit::{Device, Emitter};
    use super::*;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use wldictate_core::config::defaults;
    use wldictate_core::config::raw::{Raw, section, set};
    use wldictate_core::regions::Regions;

    /// How long the trickle server keeps a stream going at most.
    const TRICKLE_FOR: Duration = Duration::from_secs(5);

    fn coord(base_url: Option<&str>) -> (Coord, Arc<Render>) {
        let mut cfg = defaults::config();
        if let Some(url) = base_url {
            let c = section(&mut cfg, "contextual");
            set(
                section(section(c, "profiles"), "local"),
                "base_url",
                Raw::str(url),
            );
        }
        let tf = Transformer::new(&cfg).unwrap();
        let emitter = Emitter::Correcting(Device::Null, Regions::default());
        let render = Arc::new(Render::new(emitter, Out::default()));
        let s = Settings {
            timeout_s: 5.0,
            notify: false,
            stream: true,
        };
        let c = Coord::new(Arc::new(tf), render.clone(), Out::default(), &s);
        (c, render)
    }

    /// Read one HTTP request (head and Content-Length body).
    fn read_request(s: &mut TcpStream) {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let n = s.read(&mut chunk).unwrap();
            buf.extend_from_slice(&chunk[..n]);
            let text = String::from_utf8_lossy(&buf);
            let Some((head, body)) = text.split_once("\r\n\r\n") else {
                continue;
            };
            let len = head
                .lines()
                .find_map(|l| {
                    l.to_lowercase()
                        .strip_prefix("content-length: ")?
                        .parse()
                        .ok()
                })
                .unwrap_or(0);
            if n == 0 || body.len() >= len {
                return;
            }
        }
    }

    /// An SSE chat stream that sends one word every 50 ms until the client
    /// hangs up (or TRICKLE_FOR passes); the thread returns how long the
    /// server kept generating.
    fn trickle() -> (String, std::thread::JoinHandle<Duration>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", l.local_addr().unwrap());
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            read_request(&mut s);
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                        Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
            s.write_all(head.as_bytes()).unwrap();
            let ev = "data: {\"choices\":[{\"delta\":{\"content\":\" word\"}}]}\n\n";
            let chunk = format!("{:x}\r\n{ev}\r\n", ev.len());
            let t0 = Instant::now();
            while t0.elapsed() < TRICKLE_FOR {
                if s.write_all(chunk.as_bytes())
                    .and_then(|()| s.flush())
                    .is_err()
                {
                    break; // the client closed the connection
                }
                std::thread::sleep(Duration::from_millis(50));
            }
            t0.elapsed()
        });
        (url, t)
    }

    /// The next utterance starts while the last one's rewrite still
    /// streams: that stream is stopped at once (its connection closed, so
    /// the server stops generating), and the single transform thread is
    /// free for the new utterance's prefetch and rewrite. It used to run
    /// to the end of the old reply first.
    #[test]
    fn a_superseded_stream_stops_and_frees_the_thread() {
        let (url, server) = trickle();
        let (mut c, render) = coord(Some(&url));
        let mut fmt = TextFormatter::new(true, true);
        // Context as if prefetched: the job must not run the capture tools.
        *c.prefetched.lock().unwrap() = Some((c.core.generation, ScreenContext::default()));
        c.submit(" hello there", false, &mut fmt);
        let first = c.events.as_ref().unwrap().recv_timeout(TRICKLE_FOR);
        assert!(matches!(first, Ok(Ev::Delta(_))), "no delta arrived");
        c.cancel_pending(&mut fmt); // a new utterance starts
        let t = Instant::now();
        let (tx, ran) = channel();
        c.pool.submit(Box::new(move || {
            let _ = tx.send(());
        }));
        ran.recv_timeout(2 * TRICKLE_FOR).unwrap();
        let waited = t.elapsed();
        let generated = server.join().unwrap();
        assert!(
            waited < Duration::from_secs(1),
            "next job waited {waited:?}"
        );
        assert!(
            generated < Duration::from_secs(2),
            "server ran {generated:?}"
        );
        render.close();
    }

    /// A stream whose job died (panicked, or the transform thread is gone)
    /// ends at once with an error: the drain loop used to spin on the dead
    /// channel until the deadline, then report a timeout.
    #[test]
    fn drain_ends_a_lost_stream_at_once() {
        let (mut c, render) = coord(None);
        let mut fmt = TextFormatter::new(true, true);
        let (tx, rx) = channel::<Ev>();
        drop(tx);
        c.events = Some(rx);
        c.core.begin_stream(" hello there", false);
        let t = Instant::now();
        c.drain(&mut fmt);
        assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
        assert!(!c.streaming());
        render.close();
    }
}
