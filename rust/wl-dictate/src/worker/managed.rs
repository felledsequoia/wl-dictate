//! `ManagedTranscriber` (`wldictate/model_holder.py`): the speech model,
//! loaded on demand and dropped after `model_idle_unload_s` of idleness
//! (the state machine is `wldictate-engines::model_holder`). The reload
//! happens after the mic is already capturing, so no speech is lost.

use std::sync::{Mutex, MutexGuard};

use wldictate_core::word::Word;
use wldictate_engines::model_holder::{Holder, monotonic};

use super::Out;
use super::model::Model;

type Loader = Box<dyn Fn() -> Result<Model, String> + Send + Sync>;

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

    /// `adopt`: install the model loaded at worker start-up.
    pub fn adopt(&self, m: Model) {
        self.state().adopt(m, monotonic());
    }

    pub fn loaded(&self) -> bool {
        self.state().get().is_some()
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
            self.out
                .log(&format!("model reloaded in {:.2}s", monotonic() - t0));
        }
        f(h.get_mut().expect("loaded by ensure"))
    }

    /// `ensure()`: load now when unloaded (session start).
    pub fn ensure(&self) -> Result<(), String> {
        self.with(|_| Ok(()))
    }

    /// Idle time counts from the end of dictation.
    pub fn touch(&self) {
        self.state().touch(monotonic());
    }

    /// Drop the model if idle long enough. Call only between sessions.
    pub fn maybe_unload(&self) -> bool {
        let dropped = self.state().take_if_idle(monotonic());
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
