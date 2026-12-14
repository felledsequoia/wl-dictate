//! The worker's capture manager (`_CaptureManager` in `wldictate/worker.py`).
//!
//! Owns the audio capture; in persistent mode the mic stream stays open
//! across dictation toggles.
//!
//! Rationale: opening/closing a USB microphone renegotiates isochronous
//! bandwidth on its USB controller, audibly glitching other audio devices on
//! the same controller (e.g. a USB output interface). Persistent capture
//! pays that cost once. Idle audio is discarded by the bounded queue and
//! flushed on session start.

/// An open capture stream. Errors are the host's, propagated as is.
pub trait Capture {
    type Err;
    /// The device the caller asks for (an index, or none).
    type Device;
    fn active(&self) -> Result<bool, Self::Err>;
    /// The stream reports this device name.
    fn has_name(&self, name: &str) -> Result<bool, Self::Err>;
    /// The stream was opened on this device index.
    fn is_device(&self, device: &Self::Device) -> Result<bool, Self::Err>;
    fn flush(&self) -> Result<(), Self::Err>;
    fn stop(&self) -> Result<(), Self::Err>;
}

pub struct CaptureManager<C> {
    persistent: bool,
    capture: Option<C>,
}

impl<C: Capture> CaptureManager<C> {
    pub fn new(persistent: bool) -> Self {
        Self {
            persistent,
            capture: None,
        }
    }

    pub fn current(&self) -> Option<&C> {
        self.capture.as_ref()
    }

    /// The open stream when it is alive and on the same device (flushed
    /// when `flush`); otherwise close it and open a new one with `open`.
    pub fn acquire(
        &mut self,
        device: &C::Device,
        device_name: Option<&str>,
        flush: bool,
        open: impl FnOnce(&C::Device) -> Result<C, C::Err>,
    ) -> Result<&C, C::Err> {
        if self.reusable(device, device_name)? {
            let capture = self.capture.as_ref().expect("reusable checked it");
            if flush {
                capture.flush()?;
            }
            return Ok(capture);
        }
        self.close()?; // gone, dead, or a genuinely different device
        let capture = open(device)?;
        Ok(self.capture.insert(capture))
    }

    /// Identity is the device *name*: Pulse/PipeWire indices drift as
    /// streams appear/disappear, and reopening on a mere index change is
    /// exactly the USB renegotiation glitch this manager prevents.
    fn reusable(&self, device: &C::Device, name: Option<&str>) -> Result<bool, C::Err> {
        let Some(c) = &self.capture else {
            return Ok(false);
        };
        if !c.active()? {
            return Ok(false);
        }
        match name {
            Some(n) => c.has_name(n),
            None => c.is_device(device),
        }
    }

    pub fn release(&mut self) -> Result<(), C::Err> {
        if self.persistent {
            return Ok(());
        }
        self.close()
    }

    /// Session hit an audio error: force a clean reopen next time.
    pub fn invalidate(&mut self) -> Result<(), C::Err> {
        self.close()
    }

    pub fn shutdown(&mut self) -> Result<(), C::Err> {
        self.close()
    }

    fn close(&mut self) -> Result<(), C::Err> {
        if let Some(c) = &self.capture {
            c.stop()?;
            self.capture = None;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::convert::Infallible;

    struct Fake {
        device: i64,
        name: String,
        active: Cell<bool>,
        flushed: Cell<u32>,
    }

    impl Capture for Fake {
        type Err = Infallible;
        type Device = i64;
        fn active(&self) -> Result<bool, Infallible> {
            Ok(self.active.get())
        }
        fn has_name(&self, n: &str) -> Result<bool, Infallible> {
            Ok(self.name == n)
        }
        fn is_device(&self, d: &i64) -> Result<bool, Infallible> {
            Ok(self.device == *d)
        }
        fn flush(&self) -> Result<(), Infallible> {
            self.flushed.set(self.flushed.get() + 1);
            Ok(())
        }
        fn stop(&self) -> Result<(), Infallible> {
            self.active.set(false);
            Ok(())
        }
    }

    fn open(d: &i64) -> Result<Fake, Infallible> {
        Ok(Fake {
            device: *d,
            name: format!("mic{}", d % 10),
            active: Cell::new(true),
            flushed: Cell::new(0),
        })
    }

    #[test]
    fn reuse_by_name_despite_index_drift() {
        let mut m = CaptureManager::new(true);
        m.acquire(&17, Some("mic7"), true, open).unwrap();
        let c = m.acquire(&27, Some("mic7"), true, open).unwrap();
        assert_eq!((c.device, c.flushed.get()), (17, 1));
        let c = m.acquire(&3, Some("mic3"), true, open).unwrap();
        assert_eq!(c.device, 3);
    }

    #[test]
    fn index_when_no_name_and_release_modes() {
        let mut m = CaptureManager::new(false);
        m.acquire(&5, None, false, open).unwrap();
        assert_eq!(m.acquire(&5, None, false, open).unwrap().flushed.get(), 0);
        m.release().unwrap();
        assert!(m.current().is_none());
        let mut m = CaptureManager::new(true);
        m.acquire(&5, None, true, open).unwrap();
        m.release().unwrap();
        assert!(m.current().is_some());
        m.current().unwrap().active.set(false); // died underneath
        m.acquire(&5, None, true, open).unwrap();
        assert!(m.current().unwrap().active.get());
        m.shutdown().unwrap();
        assert!(m.current().is_none());
    }
}
