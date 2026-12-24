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
use std::sync::atomic::{AtomicBool, Ordering};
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
        Self {
            core: Coordinator::new(s.notify),
            tf,
            render,
            out,
            timeout_s: s.timeout_s,
            stream_enabled: s.stream,
            history: History::new(),
            pool: Pool::new(),
            prefetched: Arc::default(),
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
        let (tf, slot) = (self.tf.clone(), self.prefetched.clone());
        self.pool.submit(Box::new(move || {
            let context = tf.prefetch_context();
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((generation, context.clone()));
            tf.prewarm(&context, &history);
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
        let (tf, pre) = (self.tf.clone(), self.prefetched.clone());
        if self.stream_enabled {
            let (tx, rx) = channel();
            self.pool.submit(Box::new(move || {
                let ctx = prefetched_for(&pre, generation);
                let mut sink = |d: String| {
                    let _ = tx.send(Ev::Delta(d));
                };
                let r = tf.transform_stream(&transcript, ctx, &history, &mut sink);
                let _ = tx.send(r.map_or_else(Ev::Error, |()| Ev::Done));
            }));
            self.events = Some(rx);
            self.core.begin_stream(final_text, merge_all);
        } else {
            let (tx, rx) = channel();
            self.pool.submit(Box::new(move || {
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

    pub fn shutdown(&mut self) {
        self.pool.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit::{Device, Emitter};
    use super::*;
    use wldictate_core::regions::Regions;

    /// A stream whose job died (panicked, or the transform thread is gone)
    /// ends at once with an error: the drain loop used to spin on the dead
    /// channel until the deadline, then report a timeout.
    #[test]
    fn drain_ends_a_lost_stream_at_once() {
        let tf = Transformer::new(&wldictate_core::config::defaults::config()).unwrap();
        let emitter = Emitter::Correcting(Device::Null, Regions::default());
        let render = Arc::new(Render::new(emitter, Out::default()));
        let s = Settings {
            timeout_s: 5.0,
            notify: false,
            stream: true,
        };
        let mut c = Coord::new(Arc::new(tf), render.clone(), Out::default(), &s);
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
