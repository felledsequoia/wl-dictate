//! The native single-thread decode pool.

use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::host::{DecodeResult, Executor, Handle, Job};

/// What a job queued at shutdown reports.
const CANCELLED: &str = "cancelled: the decode pool shut down";

#[derive(Default)]
struct Slot {
    result: Mutex<Option<DecodeResult>>,
    ready: Condvar,
}

impl Slot {
    fn set(&self, r: DecodeResult) {
        *self.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(r);
        self.ready.notify_all();
    }
}

/// A job submitted to [`ThreadExecutor`]. Cheap to clone; all clones see
/// the same outcome.
#[derive(Clone)]
pub struct ThreadHandle(Arc<Slot>);

impl ThreadHandle {
    /// Blocking wait (see [`Handle::result`]). A timeout says so: Python's
    /// `TimeoutError()` printed as "", so the log read "decode failed: ".
    pub fn wait(&self, timeout: f64) -> DecodeResult {
        let deadline = Instant::now() + Duration::from_secs_f64(timeout.max(0.0));
        let mut guard = self.0.result.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(r) = guard.as_ref() {
                return r.clone();
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(format!("timed out after {timeout} s"));
            }
            guard = self
                .0
                .ready
                .wait_timeout(guard, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub fn is_done(&self) -> bool {
        self.0
            .result
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
}

impl Handle for ThreadHandle {
    type Err = Infallible;
    fn done(&mut self) -> Result<bool, Infallible> {
        Ok(self.is_done())
    }
    fn result(&mut self, timeout: f64) -> DecodeResult {
        self.wait(timeout)
    }
}

/// One worker thread ("decode_0"); jobs run in submission order.
pub struct ThreadExecutor {
    tx: Option<Sender<(Job, Arc<Slot>)>>,
    cancel: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ThreadExecutor {
    pub fn new() -> Self {
        let (tx, rx) = channel::<(Job, Arc<Slot>)>();
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = cancel.clone();
        let thread = std::thread::Builder::new()
            .name("decode_0".into())
            .spawn(move || {
                for (job, slot) in rx {
                    if stop.load(Ordering::SeqCst) {
                        slot.set(Err(CANCELLED.into()));
                    } else {
                        slot.set(job());
                    }
                }
            })
            .expect("spawn decode thread");
        Self {
            tx: Some(tx),
            cancel,
            thread: Some(thread),
        }
    }

    /// Submit a job; after shutdown the job fails at once (Python raised
    /// RuntimeError("cannot schedule new futures after shutdown")).
    pub fn submit_job(&self, job: Job) -> ThreadHandle {
        let slot = Arc::new(Slot::default());
        let sent = self
            .tx
            .as_ref()
            .is_some_and(|tx| tx.send((job, slot.clone())).is_ok());
        if !sent {
            slot.set(Err("cannot schedule new futures after shutdown".into()));
        }
        ThreadHandle(slot)
    }

    /// Cancel queued jobs; when `wait`, join the worker (the running job
    /// finishes first).
    pub fn close(&mut self, wait: bool) {
        self.cancel.store(true, Ordering::SeqCst);
        self.tx = None;
        if let Some(t) = self.thread.take()
            && wait
        {
            let _ = t.join();
        }
    }
}

impl Default for ThreadExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for ThreadExecutor {
    fn drop(&mut self) {
        self.close(false);
    }
}

impl Executor for ThreadExecutor {
    type Err = Infallible;
    type Handle = ThreadHandle;
    fn submit(&mut self, job: Job) -> Result<ThreadHandle, Infallible> {
        Ok(self.submit_job(job))
    }
    fn shutdown(&mut self) -> Result<(), Infallible> {
        self.close(true);
        Ok(())
    }
    fn describe(err: &Infallible) -> String {
        match *err {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_in_order_and_cancels_queued_jobs() {
        let mut ex = ThreadExecutor::new();
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().unwrap();
        let g = gate.clone();
        let first = ex.submit_job(Box::new(move || {
            drop(g.lock().unwrap());
            Ok(vec![])
        }));
        let queued = ex.submit_job(Box::new(|| Err("ran".into())));
        assert!(!first.is_done());
        assert_eq!(first.wait(0.01), Err("timed out after 0.01 s".into()));
        drop(held);
        assert_eq!(first.wait(5.0), Ok(vec![]));
        assert_eq!(queued.wait(5.0), Err("ran".into()));
        ex.close(true);
        let late = ex.submit_job(Box::new(|| Ok(vec![])));
        assert!(late.wait(0.0).unwrap_err().contains("after shutdown"));
    }

    #[test]
    fn a_job_queued_at_shutdown_says_it_was_cancelled() {
        let mut ex = ThreadExecutor::new();
        let gate = Arc::new(Mutex::new(()));
        let held = gate.lock().unwrap();
        let (g, (started_tx, started)) = (gate.clone(), channel());
        let running = ex.submit_job(Box::new(move || {
            let _ = started_tx.send(());
            drop(g.lock().unwrap());
            Ok(vec![])
        }));
        let queued = ex.submit_job(Box::new(|| Ok(vec![])));
        started.recv().unwrap();
        ex.close(false);
        drop(held);
        assert_eq!(queued.wait(5.0), Err(CANCELLED.into()));
        assert_eq!(running.wait(5.0), Ok(vec![]));
    }
}
