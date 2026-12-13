//! Render thread: typing off the session loop, with latest-wins coalescing.
//! Port of `wldictate/render.py`; see its docstring for the design.
//!
//! Two kinds of work cross the boundary:
//! - `publish(desired)`: non-blocking, latest-wins. The thread syncs the
//!   screen to the newest published hypothesis; older ones are skipped.
//! - jobs (barriers and posted appends): run in submission order. A
//!   superseding barrier discards the pending publish first.
//!
//! All emitter/device state is touched only by the render thread.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// One queued job (a barrier or a posted append). It owns its completion.
pub type Job = Box<dyn FnOnce() + Send>;

/// The emitter side the render thread drives for publishes.
pub trait Sink: Send {
    /// `wrapped.sync(desired, max_backspaces=...)`: Ok(success) or the
    /// error text of an exception.
    fn sync(&mut self, desired: &str, max_backspaces: Option<i64>) -> Result<bool, String>;
    /// Report through `on_error` (errors from it are swallowed).
    fn error(&mut self, msg: &str);
}

/// Newest published (desired_text, max_backspaces); latest wins.
type Pending = (String, Option<i64>);

#[derive(Default)]
struct Queue {
    pending: Option<Pending>,
    jobs: VecDeque<Job>,
    closed: bool,
    exited: bool,
}

struct Shared {
    q: Mutex<Queue>,
    cv: Condvar,
}

fn lock(s: &Shared) -> MutexGuard<'_, Queue> {
    s.q.lock().unwrap_or_else(|e| e.into_inner())
}

/// Returned when work is submitted after `close`.
#[derive(Debug, PartialEq, Eq)]
pub struct Closed;

/// Owns the render thread.
pub struct RenderThread {
    shared: Arc<Shared>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl RenderThread {
    pub fn new(sink: impl Sink + 'static) -> Self {
        let shared = Arc::new(Shared {
            q: Mutex::new(Queue::default()),
            cv: Condvar::new(),
        });
        let s = shared.clone();
        let thread = thread::Builder::new()
            .name("render".into())
            .spawn(move || run(&s, sink))
            .expect("spawn render thread");
        Self {
            shared,
            thread: Mutex::new(Some(thread)),
        }
    }

    /// Latest-wins screen sync; never blocks. Ignored after close.
    pub fn publish(&self, desired: &str, max_backspaces: Option<i64>) {
        let mut q = lock(&self.shared);
        if q.closed {
            return;
        }
        q.pending = Some((desired.to_string(), max_backspaces));
        self.shared.cv.notify_all();
    }

    /// Queue a barrier job. `supersede`: it writes authoritative screen
    /// state, so a not-yet-rendered publish is discarded instead of typed
    /// first. Non-superseding barriers let the pending publish render
    /// first; that is safe because every barrier blocks the one publishing
    /// thread, so a publish is never newer than a queued barrier. The
    /// caller waits for the job's own completion signal.
    pub fn call(&self, job: Job, supersede: bool) -> Result<(), Closed> {
        let mut q = lock(&self.shared);
        if q.closed {
            return Err(Closed);
        }
        if supersede {
            q.pending = None;
        }
        q.jobs.push_back(job);
        self.shared.cv.notify_all();
        Ok(())
    }

    /// Queue an append without waiting (never coalesced). Dropped after close.
    pub fn post(&self, job: Job) {
        let _ = self.call(job, false);
    }

    /// Drain queued work and stop the thread, waiting up to `timeout`.
    /// Returns false when this call did nothing (already closed).
    pub fn close(&self, timeout: Duration) -> bool {
        {
            let mut q = lock(&self.shared);
            if q.closed {
                return false;
            }
            q.closed = true;
            q.pending = None;
            self.shared.cv.notify_all();
        }
        let deadline = Instant::now() + timeout;
        let mut q = lock(&self.shared);
        while !q.exited {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return true; // thread still busy: leave it (daemon in Python)
            }
            q = self
                .shared
                .cv
                .wait_timeout(q, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        drop(q);
        if let Some(t) = self.thread.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = t.join();
        }
        true
    }
}

enum Work {
    Publish(Pending),
    Job(Job),
}

/// Next work item; None once closed and drained.
fn next(shared: &Shared) -> Option<Work> {
    let mut q = lock(shared);
    while q.jobs.is_empty() && q.pending.is_none() && !q.closed {
        q = shared.cv.wait(q).unwrap_or_else(|e| e.into_inner());
    }
    // Pending publish first: any job still queued alongside it is a
    // non-superseding barrier that arrived after the publish.
    if let Some(p) = q.pending.take() {
        return Some(Work::Publish(p));
    }
    q.jobs.pop_front().map(Work::Job)
}

fn run(shared: &Shared, mut sink: impl Sink) {
    let mut failing = false; // dedupe publish-failure reports
    while let Some(work) = next(shared) {
        match work {
            Work::Job(job) => job(),
            Work::Publish((desired, mb)) => {
                let ok = match sink.sync(&desired, mb) {
                    Ok(ok) => ok,
                    Err(e) => {
                        // A device bug must not kill the thread.
                        sink.error(&format!("render failed: {e}"));
                        false
                    }
                };
                if ok {
                    failing = false;
                } else if !failing {
                    failing = true;
                    sink.error("emitter failed to sync tentative text");
                }
            }
        }
    }
    lock(shared).exited = true;
    shared.cv.notify_all();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[derive(Clone, Default)]
    struct Log(Arc<Mutex<Vec<String>>>);

    impl Log {
        fn push(&self, s: String) {
            self.0.lock().unwrap().push(s);
        }
        fn take(&self) -> Vec<String> {
            std::mem::take(&mut self.0.lock().unwrap())
        }
    }

    struct TestSink {
        log: Log,
        gate: Option<mpsc::Receiver<()>>,
        fail: Arc<Mutex<bool>>,
    }

    impl Sink for TestSink {
        fn sync(&mut self, desired: &str, _: Option<i64>) -> Result<bool, String> {
            if let Some(g) = self.gate.take() {
                g.recv().unwrap();
            }
            self.log.push(format!("sync {desired}"));
            Ok(!*self.fail.lock().unwrap())
        }
        fn error(&mut self, msg: &str) {
            self.log.push(format!("error {msg}"));
        }
    }

    fn barrier(r: &RenderThread, log: &Log, name: &str, supersede: bool) {
        let (tx, rx) = mpsc::channel();
        let (l, n) = (log.clone(), name.to_string());
        let job: Job = Box::new(move || {
            l.push(n);
            tx.send(()).unwrap();
        });
        r.call(job, supersede).unwrap();
        rx.recv().unwrap();
    }

    #[test]
    fn coalesces_and_orders() {
        let log = Log::default();
        let (gate_tx, gate_rx) = mpsc::channel();
        let fail = Arc::new(Mutex::new(false));
        let r = RenderThread::new(TestSink {
            log: log.clone(),
            gate: Some(gate_rx),
            fail: fail.clone(),
        });
        r.publish("h1", None);
        thread::sleep(Duration::from_millis(50)); // render thread blocks in h1
        r.publish("h2", None);
        r.publish("h3", None);
        gate_tx.send(()).unwrap();
        barrier(&r, &log, "flush", false);
        assert_eq!(log.take(), ["sync h1", "sync h3", "flush"]);

        r.publish("stale", None);
        barrier(&r, &log, "final", true); // supersedes the pending publish
        let got = log.take();
        assert!(
            got == ["final"] || got == ["sync stale", "final"],
            "{got:?}"
        );

        *fail.lock().unwrap() = true;
        r.publish("a", None);
        barrier(&r, &log, "f1", false);
        r.publish("b", None);
        barrier(&r, &log, "f2", false);
        let got = log.take();
        assert_eq!(
            got.iter().filter(|s| s.starts_with("error")).count(),
            1,
            "{got:?}"
        );
        assert!(r.close(Duration::from_secs(5)));
        assert!(!r.close(Duration::from_secs(5)));
        assert_eq!(r.call(Box::new(|| {}), false), Err(Closed));
    }
}
