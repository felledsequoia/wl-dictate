//! `RenderProxy` (`wldictate/render.py`): every emitter call runs on the
//! render thread (`wldictate-io::render`), so the session loop never waits
//! behind keystrokes; tentative renders are latest-wins.

use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use wldictate_io::render::{RenderThread, Sink};

use super::Out;
use super::emit::Emitter;

const CLOSE_TIMEOUT: Duration = Duration::from_secs(10);

type Shared = Arc<Mutex<Emitter>>;

fn lock(e: &Shared) -> MutexGuard<'_, Emitter> {
    e.lock().unwrap_or_else(|p| p.into_inner())
}

struct EmitSink {
    emitter: Shared,
    out: Out,
}

impl Sink for EmitSink {
    fn sync(&mut self, desired: &str, max_backspaces: Option<i64>) -> Result<bool, String> {
        Ok(lock(&self.emitter).sync(desired, max_backspaces, false))
    }
    fn error(&mut self, msg: &str) {
        self.out.emit("error", None, Some(msg));
    }
}

pub struct Render {
    emitter: Shared,
    thread: RenderThread,
    out: Out,
    correcting: bool,
}

impl Render {
    pub fn new(emitter: Emitter, out: Out) -> Self {
        let correcting = emitter.correcting();
        let emitter = Arc::new(Mutex::new(emitter));
        let thread = RenderThread::new(EmitSink {
            emitter: emitter.clone(),
            out: out.clone(),
        });
        Self {
            emitter,
            thread,
            out,
            correcting,
        }
    }

    pub fn correcting(&self) -> bool {
        self.correcting
    }

    /// Run `f` on the render thread and wait for it; None after close
    /// (Python raises RuntimeError there).
    fn call<T: Send + 'static>(
        &self,
        supersede: bool,
        f: impl FnOnce(&mut Emitter) -> T + Send + 'static,
    ) -> Option<T> {
        let (tx, rx) = mpsc::sync_channel(1);
        let emitter = self.emitter.clone();
        let job = Box::new(move || {
            let _ = tx.send(f(&mut lock(&emitter)));
        });
        self.thread.call(job, supersede).ok()?;
        rx.recv().ok()
    }

    /// Latest-wins screen sync; never blocks.
    pub fn publish(&self, desired: &str) {
        self.publish_with(desired, None);
    }

    /// `publish(desired, max_backspaces=...)`: a streamed-transform apply
    /// needs the full-replacement budget.
    pub fn publish_with(&self, desired: &str, max_backspaces: Option<i64>) {
        self.thread.publish(desired, max_backspaces);
    }

    /// Ordered async append (commit mode); errors go to the tray.
    pub fn emit(&self, text: &str) {
        let (emitter, out, text) = (self.emitter.clone(), self.out.clone(), text.to_owned());
        self.thread.post(Box::new(move || {
            if !lock(&emitter).emit(&text) {
                out.emit("error", None, Some("emitter failed to type committed text"));
            }
        }));
    }

    pub fn sync(&self, desired: &str) -> bool {
        self.sync_with(desired, None, false)
    }

    /// `sync(desired, max_backspaces=..., bulk=...)`: a superseding barrier.
    pub fn sync_with(&self, desired: &str, max_backspaces: Option<i64>, bulk: bool) -> bool {
        let d = desired.to_owned();
        self.call(true, move |e| e.sync(&d, max_backspaces, bulk))
            .unwrap_or(false)
    }

    /// `emitter.logical`: the text of the current utterance region.
    pub fn logical(&self) -> String {
        self.call(false, |e| e.logical()).unwrap_or_default()
    }

    pub fn press_key(&self, keysym: &str) -> bool {
        let k = keysym.to_owned();
        self.call(false, move |e| e.press_key(&k)).unwrap_or(false)
    }

    pub fn set_clipboard(&self, text: &str) -> bool {
        let t = text.to_owned();
        self.call(false, move |e| e.set_clipboard(&t))
            .unwrap_or(false)
    }

    pub fn begin_utterance(&self, carry: bool) {
        self.call(false, move |e| e.begin_utterance(carry));
    }

    pub fn merge_previous(&self) -> bool {
        self.call(false, Emitter::merge_previous).unwrap_or(false)
    }

    pub fn reset_regions(&self) {
        self.call(false, Emitter::reset_regions);
    }

    pub fn previous_logical(&self) -> String {
        self.call(false, |e| e.previous_logical())
            .unwrap_or_default()
    }

    /// Drain queued work, stop the thread, close the emitter.
    pub fn close(&self) {
        if self.thread.close(CLOSE_TIMEOUT) {
            lock(&self.emitter).close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit::Device;
    use super::*;
    use wldictate_core::regions::Regions;

    #[test]
    fn barriers_see_published_and_posted_work() {
        let r = Render::new(
            Emitter::Correcting(Device::Null, Regions::default()),
            Out::default(),
        );
        r.publish("tentative");
        assert!(r.sync("final text"));
        r.begin_utterance(false);
        assert_eq!(r.previous_logical(), "final text");
        r.close();
        assert!(!r.sync("after close"));
    }
}
