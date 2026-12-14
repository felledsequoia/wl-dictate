//! Load-on-demand engine with idle unload (`wldictate/model_holder.py`).
//!
//! The worker keeps the ASR model resident for instant dictation, which pins
//! ~3.6 GB of GPU memory (Parakeet on CUDA) even when nobody dictates for
//! hours. With `model_idle_unload_s` set, the model is dropped after that
//! much idle time and reloaded when dictation next starts. The reload
//! happens after the microphone is already capturing (30 s queue), so no
//! speech is lost; the first words just appear a moment later.
//!
//! The state machine only; the caller owns the lock (the worker's engine
//! is used from more than one thread) and the clock (seconds on
//! `CLOCK_MONOTONIC`, the clock of Python's `time.monotonic`).

use rustix::time::{ClockId, clock_gettime};

/// `time.monotonic()`: seconds on `CLOCK_MONOTONIC`.
pub fn monotonic() -> f64 {
    let t = clock_gettime(ClockId::Monotonic);
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

pub struct Holder<E> {
    inner: Option<E>,
    last_used: f64,
    idle_unload_s: f64,
}

impl<E> Holder<E> {
    /// `idle_unload_s <= 0`: never unload.
    pub fn new(idle_unload_s: f64, now: f64) -> Self {
        Self {
            inner: None,
            last_used: now,
            idle_unload_s,
        }
    }

    pub fn get(&self) -> Option<&E> {
        self.inner.as_ref()
    }

    pub fn get_mut(&mut self) -> Option<&mut E> {
        self.inner.as_mut()
    }

    pub fn last_used(&self) -> f64 {
        self.last_used
    }

    /// Install an already loaded and warmed model (worker start-up).
    pub fn adopt(&mut self, inner: E, now: f64) {
        self.inner = Some(inner);
        self.last_used = now;
    }

    /// The model, loading it first when unloaded. Returns the engine and
    /// whether this call loaded it. A failed load leaves the holder empty
    /// and the idle clock untouched. `now` is read after the load.
    pub fn ensure<X>(
        &mut self,
        load: impl FnOnce() -> Result<E, X>,
        now: impl FnOnce() -> f64,
    ) -> Result<(&E, bool), X> {
        let loaded = self.inner.is_none();
        if loaded {
            self.inner = Some(load()?);
        }
        self.last_used = now();
        Ok((self.inner.as_ref().expect("set above"), loaded))
    }

    pub fn touch(&mut self, now: f64) {
        self.last_used = now;
    }

    /// True when the model is loaded and has been idle long enough.
    pub fn idle(&self, now: f64) -> bool {
        self.idle_unload_s > 0.0
            && self.inner.is_some()
            && now - self.last_used >= self.idle_unload_s
    }

    /// Remove the model when [`Holder::idle`]; the caller drops it (and
    /// frees what its runtime holds). Call only between sessions.
    pub fn take_if_idle(&mut self, now: f64) -> Option<E> {
        if self.idle(now) {
            self.inner.take()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unloads_when_idle_and_reloads_on_use() {
        let mut h = Holder::new(60.0, 0.0);
        let mut loads = 0;
        h.adopt("m", 10.0);
        assert!(h.take_if_idle(69.0).is_none()); // not idle yet
        assert_eq!(h.take_if_idle(71.0), Some("m"));
        assert!(h.get().is_none());
        let (e, loaded) = h
            .ensure(
                || {
                    loads += 1;
                    Ok::<_, ()>("m2")
                },
                || 80.0,
            )
            .unwrap();
        assert_eq!((*e, loaded), ("m2", true));
        assert_eq!((loads, h.last_used()), (1, 80.0));
        assert!(!h.ensure(|| Err(()), || 81.0).unwrap().1); // loaded: no call
    }

    #[test]
    fn never_unloads_when_disabled_and_failed_load_keeps_clock() {
        let mut h = Holder::new(0.0, 0.0);
        h.adopt(1, 0.0);
        assert!(h.take_if_idle(1e12).is_none());
        let mut h: Holder<i32> = Holder::new(5.0, 3.0);
        assert!(h.ensure(|| Err("boom"), || 99.0).is_err());
        assert_eq!((h.get(), h.last_used()), (None, 3.0));
        assert!(!h.idle(1e12)); // nothing loaded
        assert!(monotonic() > 0.0);
    }
}
