//! Microphone capture (`AudioCapture` in `wldictate/audio.py`): bounded
//! drop-oldest queue fed by the PortAudio callback, resampling and
//! re-framing to 512-sample 16 kHz frames on the consumer side.
//!
//! Strategy (fixes the old code, which opened the stream at the device
//! default rate while sizing blocks for 16 kHz and resampling with
//! stateless np.interp):
//!
//! 1. Ask PortAudio for 16 kHz directly; on modern PipeWire/Pulse setups
//!    this almost always works and no resampling is needed.
//! 2. Otherwise open at an integer multiple (48/32 kHz) and decimate with a
//!    stateful FIR low-pass (chunk boundaries are artifact-free).
//! 3. Otherwise open at the device default rate and use phase-continuous
//!    linear interpolation as a last resort.
//!
//! The callback only copies chunks into the queue; it never touches
//! Python, so it cannot stall on the GIL.

pub mod pa;

use std::collections::VecDeque;
use std::ffi::{c_int, c_ulong, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use wldictate_core::audio::{Framer, PREFERRED_RATES, SAMPLE_RATE, queue_chunks};

pub use pa::{DeviceInfo, device, devices, input_device};

/// Small fixed blocks: the session loop runs (VAD, decode drain, render,
/// transform poll) once per delivered block, so block size bounds the whole
/// pipeline's reaction time. 512 @ 48kHz ≈ 10.7ms, @ 16kHz = 32ms.
const BLOCKSIZE: u32 = 512;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Bounded chunk queue shared with the PortAudio callback.
struct Queue {
    chunks: Mutex<VecDeque<Vec<f32>>>,
    ready: Condvar,
    cap: usize,
    dropped: AtomicU64,
}

impl Queue {
    fn new(cap: usize) -> Self {
        Self {
            chunks: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            cap,
            dropped: AtomicU64::new(0),
        }
    }

    fn push(&self, chunk: Vec<f32>) {
        let mut q = lock(&self.chunks);
        if q.len() >= self.cap {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            q.pop_front(); // drop oldest
        }
        q.push_back(chunk);
        drop(q);
        self.ready.notify_one();
    }

    /// Wait up to `timeout` for a chunk, then take everything buffered
    /// (catch-up after decode stalls).
    fn drain(&self, timeout: Duration) -> Vec<Vec<f32>> {
        let deadline = Instant::now() + timeout;
        let mut q = lock(&self.chunks);
        while q.is_empty() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Vec::new();
            }
            q = self
                .ready
                .wait_timeout(q, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        q.drain(..).collect()
    }
}

unsafe extern "C" fn on_audio(
    input: *const c_void,
    _output: *mut c_void,
    frames: c_ulong,
    _time: *const c_void,
    _status: c_ulong,
    user: *mut c_void,
) -> c_int {
    if !input.is_null() {
        // SAFETY: `user` is the `Queue` the stream was opened with, kept
        // alive by `Capture` until the stream is closed; `input` holds
        // `frames` mono float32 samples.
        let (queue, data) = unsafe {
            (
                &*(user as *const Queue),
                std::slice::from_raw_parts(input as *const f32, frames as usize),
            )
        };
        queue.push(data.to_vec());
    }
    0 // paContinue
}

/// Index of the input device named `name`: exact match first, then
/// substring (indices drift, names do not). Err: devices not queryable.
pub fn resolve_name(name: &str) -> Result<Option<i32>, String> {
    let list = devices()?;
    let inputs = || {
        list.iter()
            .enumerate()
            .filter(|(_, d)| d.max_input_channels > 0)
    };
    let found = inputs()
        .find(|(_, d)| d.name == name)
        .or_else(|| inputs().find(|(_, d)| d.name.contains(name)));
    Ok(found.map(|(i, _)| i as i32))
}

/// `(index, name, default rate)` of every input device; empty if PortAudio
/// is unavailable.
pub fn list_inputs() -> Vec<(i32, String, i64)> {
    devices()
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .filter(|(_, d)| d.max_input_channels > 0)
        .map(|(i, d)| (i as i32, d.name, d.default_samplerate as i64))
        .collect()
}

struct Open {
    // Field order: the stream closes before its queue can be freed.
    stream: Option<pa::Stream>,
    queue: Arc<Queue>,
}

/// Bounded-queue microphone capture yielding 512-sample 16 kHz frames.
/// Methods take `&self`: the session thread reads frames while another
/// thread may stop or flush.
pub struct Capture {
    device: Option<i32>,
    open: Mutex<Open>,
    framer: Mutex<Framer>,
    /// Frames handed back with [`Capture::unread`], read first.
    unread: Mutex<VecDeque<Vec<f32>>>,
    sample_rate_in: Mutex<u32>,
    device_name: Mutex<Option<String>>,
}

impl Capture {
    pub fn new(device: Option<i32>) -> Self {
        Self {
            device,
            open: Mutex::new(Open {
                stream: None,
                // Re-created in start() once the real device rate is known;
                // this default only covers the window before the stream opens.
                queue: Arc::new(Queue::new(queue_chunks(f64::from(SAMPLE_RATE)))),
            }),
            framer: Mutex::new(Framer::new(SAMPLE_RATE)),
            unread: Mutex::default(),
            sample_rate_in: Mutex::new(SAMPLE_RATE),
            device_name: Mutex::new(None),
        }
    }

    pub fn device(&self) -> Option<i32> {
        self.device
    }

    pub fn sample_rate_in(&self) -> u32 {
        *lock(&self.sample_rate_in)
    }

    pub fn device_name(&self) -> Option<String> {
        lock(&self.device_name).clone()
    }

    pub fn active(&self) -> bool {
        lock(&self.open).stream.is_some()
    }

    fn candidate_rates(&self) -> Vec<u32> {
        let mut rates = PREFERRED_RATES.to_vec();
        if let Ok(info) = input_device(self.device) {
            let default = info.default_samplerate as i64;
            if default > 0 && !rates.iter().any(|&r| i64::from(r) == default) {
                rates.push(default as u32);
            }
        }
        rates
    }

    pub fn start(&self) -> Result<(), String> {
        let mut last_error = String::new();
        for rate in self.candidate_rates() {
            // Size the queue for THIS rate before the callback can fire.
            let queue = Arc::new(Queue::new(queue_chunks(f64::from(rate))));
            let user = Arc::as_ptr(&queue) as *mut c_void;
            let mut open = lock(&self.open);
            open.stream = None; // a running stream must not outlive its queue
            open.queue = queue;
            // SAFETY: `user` is the queue in `open`, which is replaced only
            // after the stream is dropped (stop/start) and `Open` drops its
            // stream before its queue.
            let opened = unsafe {
                pa::Stream::open_input(self.device, f64::from(rate), BLOCKSIZE, on_audio, user)
            };
            match opened {
                Ok(stream) => {
                    let rate_in = stream.sample_rate as u32;
                    open.stream = Some(stream);
                    drop(open);
                    *lock(&self.sample_rate_in) = rate_in;
                    *lock(&self.framer) = Framer::new(rate_in);
                    lock(&self.unread).clear();
                    *lock(&self.device_name) = input_device(self.device).ok().map(|i| i.name);
                    return Ok(());
                }
                Err(e) => last_error = e,
            }
        }
        Err(format!("could not open audio input: {last_error}"))
    }

    pub fn stop(&self) {
        lock(&self.open).stream = None; // Drop stops and closes it.
    }

    /// Return and reset the dropped-chunk counter.
    pub fn take_dropped(&self) -> u64 {
        let queue = Arc::clone(&lock(&self.open).queue);
        queue.dropped.swap(0, Ordering::Relaxed)
    }

    /// Discard buffered audio (stale frames from an idle persistent stream).
    pub fn flush(&self) {
        let queue = Arc::clone(&lock(&self.open).queue);
        lock(&queue.chunks).clear();
        lock(&self.framer).clear();
        lock(&self.unread).clear();
        queue.dropped.store(0, Ordering::Relaxed);
    }

    /// Put frames already read back in front of the audio not read yet:
    /// the next [`Capture::get_frames`] returns them first. The wake
    /// listener hands back what it read past the wake phrase, so the
    /// session gets the words said right after it.
    pub fn unread(&self, frames: Vec<Vec<f32>>) {
        let mut unread = lock(&self.unread);
        for f in frames.into_iter().rev() {
            unread.push_front(f);
        }
    }

    /// Wait up to `timeout` for audio; return complete 512-sample frames
    /// (no wait when frames were handed back).
    pub fn get_frames(&self, timeout: Duration) -> Vec<Vec<f32>> {
        let mut frames: Vec<Vec<f32>> = lock(&self.unread).drain(..).collect();
        let timeout = if frames.is_empty() {
            timeout
        } else {
            Duration::ZERO
        };
        let queue = Arc::clone(&lock(&self.open).queue);
        let chunks = queue.drain(timeout);
        let mut framer = lock(&self.framer);
        for c in &chunks {
            framer.push(c, &mut frames);
        }
        frames
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_drops_oldest_and_counts() {
        let q = Queue::new(3);
        for i in 0..5 {
            q.push(vec![i as f32]);
        }
        assert_eq!(q.dropped.load(Ordering::Relaxed), 2);
        let got = q.drain(Duration::ZERO);
        assert_eq!(got, vec![vec![2.0], vec![3.0], vec![4.0]]);
        assert!(q.drain(Duration::from_millis(5)).is_empty());
    }

    #[test]
    fn callback_feeds_queue() {
        let q = Queue::new(4);
        let data = [0.25f32; 512];
        let r = unsafe {
            on_audio(
                data.as_ptr().cast(),
                std::ptr::null_mut(),
                512,
                std::ptr::null(),
                0,
                (&q as *const Queue).cast_mut().cast(),
            )
        };
        assert_eq!(r, 0);
        assert_eq!(q.drain(Duration::ZERO), vec![data.to_vec()]);
    }

    /// Handed-back frames come first and at once; a flush drops them.
    #[test]
    fn unread_frames_come_first() {
        let c = Capture::new(Some(0));
        c.unread(vec![vec![3.0; 512], vec![4.0; 512]]);
        c.unread(vec![vec![1.0; 512], vec![2.0; 512]]);
        let t = Instant::now();
        let got = c.get_frames(Duration::from_secs(5));
        assert!(
            t.elapsed() < Duration::from_secs(1),
            "waited {:?}",
            t.elapsed()
        );
        let firsts: Vec<f32> = got.iter().map(|f| f[0]).collect();
        assert_eq!(firsts, [1.0, 2.0, 3.0, 4.0]);
        assert!(c.get_frames(Duration::from_millis(5)).is_empty());
        c.unread(vec![vec![1.0; 512]]);
        c.flush();
        assert!(c.get_frames(Duration::from_millis(5)).is_empty());
    }

    #[test]
    fn frames_without_stream_time_out_empty() {
        let c = Capture::new(Some(0));
        assert!(!c.active());
        assert!(c.get_frames(Duration::from_millis(5)).is_empty());
        assert_eq!(c.take_dropped(), 0);
    }
}
