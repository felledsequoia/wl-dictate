//! `ManagedTranscriber` (`wldictate/model_holder.py`): the speech model,
//! loaded on demand and dropped after `model_idle_unload_s` of idleness
//! (the state machine is `wldictate-engines::model_holder`). The reload
//! happens after the mic is already capturing, so no speech is lost.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, SendError, channel};
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};
use std::time::Duration;

use wldictate_core::word::Word;
use wldictate_engines::model_holder::{Holder, monotonic};

use super::Out;
use super::model::Model;

type Loader = Box<dyn Fn() -> Result<Model, String> + Send + Sync>;

/// How often a session waiting for a reload looks at its stop flag.
const STOP_POLL: Duration = Duration::from_millis(50);

pub struct Managed {
    holder: Mutex<Holder<Model>>,
    loader: Loader,
    live: bool,
    idle_unload_s: f64,
    out: Out,
}

impl Managed {
    pub fn new(loader: Loader, idle_unload_s: f64, live: bool, out: Out) -> Self {
        Self {
            holder: Mutex::new(Holder::new(idle_unload_s, monotonic())),
            loader,
            live,
            idle_unload_s,
            out,
        }
    }

    fn state(&self) -> MutexGuard<'_, Holder<Model>> {
        self.holder.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The holder, or `None` while another thread holds it: a reload (for
    /// many seconds) or a decode.
    fn try_state(&self) -> Option<MutexGuard<'_, Holder<Model>>> {
        match self.holder.try_lock() {
            Ok(h) => Some(h),
            Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        }
    }

    /// `adopt`: install the model loaded at worker start-up.
    pub fn adopt(&self, m: Model) {
        self.state().adopt(m, monotonic());
    }

    /// The engine may stream interim decodes (a property of the engine,
    /// kept while unloaded).
    pub fn live_decodes(&self) -> bool {
        self.live
    }

    /// `ensure`, then `f` on the model. Both under one lock, so an idle
    /// unload can never free a model mid-decode.
    fn with<T>(&self, f: impl FnOnce(&mut Model) -> Result<T, String>) -> Result<T, String> {
        let mut h = self.state();
        let mut t0 = 0.0;
        let load = || {
            t0 = monotonic();
            self.out.log("reloading model after idle unload...");
            (self.loader)()
        };
        let loaded = h.ensure(load, monotonic)?.1;
        if loaded {
            let device = h.get().map_or_else(String::new, Model::device);
            let secs = monotonic() - t0;
            self.out
                .log(&format!("model reloaded on {device} in {secs:.2}s"));
        }
        f(h.get_mut().expect("loaded by ensure"))
    }

    /// `ensure()`: load now when unloaded.
    pub fn ensure(&self) -> Result<(), String> {
        self.with(|_| Ok(()))
    }

    /// [`Managed::ensure`] at session start, unless `stop` is set first.
    /// A reload cannot be cut short (5–20 s, over a minute when the GPU is
    /// busy), so it runs on its own thread: on a stop it goes on in the
    /// background, and the session ends at once. The session used to
    /// wait it out, past the worker's join timeout, and that stalled the
    /// worker's command loop until the load was done.
    pub fn ensure_unless(self: &Arc<Self>, stop: &AtomicBool) -> Result<(), String> {
        if self.try_state().is_some_and(|h| h.get().is_some()) {
            return Ok(());
        }
        let (tx, rx) = channel();
        let (model, out) = (self.clone(), self.out.clone());
        std::thread::Builder::new()
            .name("model-reload".into())
            .spawn(move || {
                if let Err(SendError(Err(e))) = tx.send(model.ensure()) {
                    out.log(&format!("model reload failed: {e}")); // session gone
                }
            })
            .map_err(|e| format!("cannot start the model reload: {e}"))?;
        loop {
            match rx.recv_timeout(STOP_POLL) {
                Ok(r) => return r,
                Err(RecvTimeoutError::Timeout) if stop.load(Ordering::SeqCst) => return Ok(()),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("model reload stopped without a reply".into());
                }
            }
        }
    }

    /// Idle time counts from the end of dictation. Skipped while the model
    /// is busy: the reload or decode holding it marks it used itself, and
    /// waiting here would stall the worker's command loop.
    pub fn touch(&self) {
        if let Some(mut h) = self.try_state() {
            h.touch(monotonic());
        }
    }

    /// Drop the model if idle long enough. Call only between sessions.
    /// A busy model (a background reload) is not idle; not waiting for it
    /// keeps the command loop responsive.
    pub fn maybe_unload(&self) -> bool {
        let dropped = self
            .try_state()
            .and_then(|mut h| h.take_if_idle(monotonic()));
        let Some(model) = dropped else {
            return false;
        };
        drop(model); // frees the ORT / GGML sessions -> GPU memory
        self.out.log(&format!(
            "model unloaded after {:.0}s idle",
            self.idle_unload_s
        ));
        true
    }

    pub fn transcribe(
        &self,
        audio: &[f32],
        final_: bool,
        prompt: Option<&str>,
    ) -> Result<Vec<Word>, String> {
        self.with(|m| m.transcribe(audio, final_, prompt))
    }

    pub fn recognize(&self, audio: &[f32]) -> Result<String, String> {
        self.with(|m| m.recognize(audio))
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::Cloud;
    use super::*;
    use std::time::Instant;

    /// How long the fake reload takes.
    const LOAD: Duration = Duration::from_millis(1500);
    /// "At once": well under [`LOAD`].
    const PROMPT: Duration = Duration::from_millis(400);

    fn model() -> Model {
        Model::Cloud(Cloud {
            url: String::new(),
            model: String::new(),
            key: String::new(),
            timeout_s: 1.0,
            language: String::new(),
        })
    }

    /// Unloaded, with a reload taking [`LOAD`].
    fn slow(result: fn() -> Result<Model, String>) -> Arc<Managed> {
        let loader = Box::new(move || {
            std::thread::sleep(LOAD);
            result()
        });
        Arc::new(Managed::new(loader, 60.0, true, Out::default()))
    }

    fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
        let t = Instant::now();
        (f(), t.elapsed())
    }

    /// Stop pressed during an idle-unload reload: the session is let go at
    /// once, and the worker's between-session calls do not wait for the
    /// reload either; it finishes in the background.
    #[test]
    fn a_stop_does_not_wait_for_the_reload() {
        let m = slow(|| Ok(model()));
        let stop = Arc::new(AtomicBool::new(false));
        let s = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            s.store(true, Ordering::SeqCst);
        });
        let (r, waited) = timed(|| m.ensure_unless(&stop));
        assert_eq!(r, Ok(()));
        assert!(waited < PROMPT, "session waited {waited:?}");
        let ((), touched) = timed(|| m.touch());
        let (unloaded, idle) = timed(|| m.maybe_unload());
        assert!(touched < PROMPT && idle < PROMPT, "{touched:?} {idle:?}");
        assert!(!unloaded);
        // The next session gets the model the background reload made.
        let (r, waited) = timed(|| m.ensure_unless(&AtomicBool::new(false)));
        assert_eq!(r, Ok(()));
        assert!(waited < LOAD * 3 / 2, "loaded twice: {waited:?}");
        assert!(m.try_state().is_some_and(|h| h.get().is_some()));
    }

    #[test]
    fn a_failed_reload_reaches_the_waiting_session() {
        let m = slow(|| Err("no GPU".into()));
        assert_eq!(
            m.ensure_unless(&AtomicBool::new(false)),
            Err("no GPU".into())
        );
        assert!(m.try_state().is_some_and(|h| h.get().is_none()));
    }
}
