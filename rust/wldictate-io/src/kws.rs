//! sherpa-onnx keyword spotting through its C API
//! (`libsherpa-onnx-c-api.so`, shipped in the same wheel / add-on the
//! Python `sherpa_onnx` package comes from). Loaded at run time from a path
//! the caller supplies, so a missing add-on only disables hands-free mode.
//!
//! Configuration mirrors `sherpa_onnx.KeywordSpotter(...)` as
//! `wldictate/handsfree.py` called it: transducer model, 16 kHz / 80-dim
//! features, 4 active paths, 1 trailing blank, 1 thread, CPU.

use std::ffi::{CStr, CString, c_char, c_float, c_void};
use std::path::Path;
use std::ptr::null;
use std::sync::{Arc, Mutex};

use libloading::Library;

pub const SAMPLE_RATE: i32 = 16000;
const FEATURE_DIM: i32 = 80;
/// Measured trade-off, kept at 4: 8 paths spot 98% of 84 synthetic "hey
/// ronin" takes across decode-chunk offsets (4: 88%), but also accept
/// sound-alikes ("hey ronnie", "play ronin") in 22% of trials (4: 13%).
/// No paths/threshold pair tried beat 4 / 0.15 on both; CPU is the same.
const MAX_ACTIVE_PATHS: i32 = 4;
const NUM_TRAILING_BLANKS: i32 = 1;
const NUM_THREADS: i32 = 1;
/// Feature frames (10 ms each) one decode step consumes: a decode per
/// 5120 samples, measured with the pinned GigaSpeech model.
const STEP_FRAMES: u64 = 32;
/// Feature frames per encoder frame, the unit of the token timestamps.
const SUBSAMPLING: u64 = 4;
const FEATURE_SHIFT_S: f64 = 0.01;

#[repr(C)]
struct Transducer {
    encoder: *const c_char,
    decoder: *const c_char,
    joiner: *const c_char,
}

#[repr(C)]
struct ModelConfig {
    transducer: Transducer,
    paraformer: [*const c_char; 2],
    zipformer2_ctc: *const c_char,
    tokens: *const c_char,
    num_threads: i32,
    provider: *const c_char,
    debug: i32,
    model_type: *const c_char,
    modeling_unit: *const c_char,
    bpe_vocab: *const c_char,
    tokens_buf: *const c_char,
    tokens_buf_size: i32,
    nemo_ctc: *const c_char,
    t_one_ctc: *const c_char,
    kaldi: *const c_char,
}

#[repr(C)]
struct SpotterConfig {
    sample_rate: i32,
    feature_dim: i32,
    model: ModelConfig,
    max_active_paths: i32,
    num_trailing_blanks: i32,
    keywords_score: c_float,
    keywords_threshold: c_float,
    keywords_file: *const c_char,
    keywords_buf: *const c_char,
    keywords_buf_size: i32,
}

#[repr(C)]
struct KeywordResult {
    keyword: *const c_char,
    _tokens: *const c_char,
    _tokens_arr: *const *const c_char,
    count: i32,
    timestamps: *const c_float,
    _start_time: c_float,
    // (json follows)
}

/// A spotted phrase.
#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    /// The phrase's key (`@KEY` in the keywords text).
    pub key: String,
    /// Where the phrase's last token was decoded, in seconds of audio
    /// since the stream was created; see [`phrase_end`].
    pub end_s: Option<f64>,
}

type Ptr = *const c_void;

struct Api {
    _lib: Library,
    create: unsafe extern "C" fn(*const SpotterConfig) -> Ptr,
    destroy: unsafe extern "C" fn(Ptr),
    create_stream: unsafe extern "C" fn(Ptr) -> Ptr,
    destroy_stream: unsafe extern "C" fn(Ptr),
    accept: unsafe extern "C" fn(Ptr, i32, *const f32, i32),
    is_ready: unsafe extern "C" fn(Ptr, Ptr) -> i32,
    decode: unsafe extern "C" fn(Ptr, Ptr),
    reset: unsafe extern "C" fn(Ptr, Ptr),
    result: unsafe extern "C" fn(Ptr, Ptr) -> *const KeywordResult,
    destroy_result: unsafe extern "C" fn(*const KeywordResult),
}

impl Api {
    fn load(path: &Path) -> Result<Self, String> {
        // SAFETY: the library's constructors are benign; symbols are
        // resolved against the signatures in sherpa-onnx 2.0.4 c-api.h.
        unsafe {
            let lib = Library::new(path).map_err(|e| format!("cannot load {path:?}: {e}"))?;
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get(concat!($name, "\0").as_bytes())
                        .map_err(|e| format!("{path:?}: {e}"))?
                };
            }
            Ok(Self {
                create: sym!("SherpaOnnxCreateKeywordSpotter"),
                destroy: sym!("SherpaOnnxDestroyKeywordSpotter"),
                create_stream: sym!("SherpaOnnxCreateKeywordStream"),
                destroy_stream: sym!("SherpaOnnxDestroyOnlineStream"),
                accept: sym!("SherpaOnnxOnlineStreamAcceptWaveform"),
                is_ready: sym!("SherpaOnnxIsKeywordStreamReady"),
                decode: sym!("SherpaOnnxDecodeKeywordStream"),
                reset: sym!("SherpaOnnxResetKeywordStream"),
                result: sym!("SherpaOnnxGetKeywordResult"),
                destroy_result: sym!("SherpaOnnxDestroyKeywordResult"),
                _lib: lib,
            })
        }
    }
}

/// Model files of the transducer spotter.
pub struct ModelFiles<'a> {
    pub tokens: &'a Path,
    pub encoder: &'a Path,
    pub decoder: &'a Path,
    pub joiner: &'a Path,
}

fn c_path(p: &Path) -> Result<CString, String> {
    if !p.is_file() {
        return Err(format!("{} does not exist", p.display()));
    }
    CString::new(p.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())
}

/// A loaded keyword spotter (shared by all its streams).
pub struct Spotter {
    api: Api,
    ptr: Ptr,
}

// SAFETY: sherpa-onnx's KeywordSpotter is immutable after construction;
// per-stream state lives in the streams, each used by one thread at a time.
unsafe impl Send for Spotter {}
unsafe impl Sync for Spotter {}

impl Spotter {
    /// `keywords`: the keywords-file text (one phrase per line).
    pub fn new(
        lib: &Path,
        files: &ModelFiles<'_>,
        keywords: &str,
        threshold: f32,
        score: f32,
    ) -> Result<Arc<Self>, String> {
        let api = Api::load(lib)?;
        let (tokens, encoder) = (c_path(files.tokens)?, c_path(files.encoder)?);
        let (decoder, joiner) = (c_path(files.decoder)?, c_path(files.joiner)?);
        let provider = c"cpu";
        let kw_len = i32::try_from(keywords.len()).map_err(|e| e.to_string())?;
        let config = SpotterConfig {
            sample_rate: SAMPLE_RATE,
            feature_dim: FEATURE_DIM,
            model: ModelConfig {
                transducer: Transducer {
                    encoder: encoder.as_ptr(),
                    decoder: decoder.as_ptr(),
                    joiner: joiner.as_ptr(),
                },
                paraformer: [null(); 2],
                zipformer2_ctc: null(),
                tokens: tokens.as_ptr(),
                num_threads: NUM_THREADS,
                provider: provider.as_ptr(),
                debug: 0,
                model_type: null(),
                modeling_unit: null(),
                bpe_vocab: null(),
                tokens_buf: null(),
                tokens_buf_size: 0,
                nemo_ctc: null(),
                t_one_ctc: null(),
                kaldi: null(),
            },
            max_active_paths: MAX_ACTIVE_PATHS,
            num_trailing_blanks: NUM_TRAILING_BLANKS,
            keywords_score: score,
            keywords_threshold: threshold,
            keywords_file: null(),
            keywords_buf: keywords.as_ptr().cast(),
            keywords_buf_size: kw_len,
        };
        // SAFETY: every pointer in `config` outlives the call; the C side
        // copies the strings.
        let ptr = unsafe { (api.create)(&config) };
        if ptr.is_null() {
            return Err("sherpa-onnx rejected the configuration (details on stderr)".into());
        }
        Ok(Arc::new(Self { api, ptr }))
    }

    pub fn new_stream(self: &Arc<Self>) -> Result<Stream, String> {
        // SAFETY: valid spotter pointer.
        let ptr = unsafe { (self.api.create_stream)(self.ptr) };
        if ptr.is_null() {
            return Err("could not create a keyword stream".into());
        }
        Ok(Stream {
            spotter: Arc::clone(self),
            state: Mutex::new(StreamState { ptr, decodes: 0 }),
        })
    }
}

impl Drop for Spotter {
    fn drop(&mut self) {
        // SAFETY: streams hold an Arc, so none outlives the spotter.
        unsafe { (self.api.destroy)(self.ptr) };
    }
}

struct StreamState {
    ptr: Ptr,
    /// Decode steps since the stream was created.
    decodes: u64,
}

/// Per-audio-stream spotting state (one per session / listener run).
pub struct Stream {
    spotter: Arc<Spotter>,
    state: Mutex<StreamState>,
}

// SAFETY: the stream pointer is only used under the mutex.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Feed one 16 kHz frame; return the phrase spotted, if any.
    pub fn feed(&self, frame: &[f32]) -> Option<Hit> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (api, sp) = (&self.spotter.api, self.spotter.ptr);
        let n = i32::try_from(frame.len()).unwrap_or(i32::MAX);
        let mut hit = None;
        // SAFETY: valid spotter/stream; `frame` lives for the call.
        unsafe {
            (api.accept)(s.ptr, SAMPLE_RATE, frame.as_ptr(), n);
            while (api.is_ready)(sp, s.ptr) != 0 {
                (api.decode)(sp, s.ptr);
                s.decodes += 1;
                let r = (api.result)(sp, s.ptr);
                let found = read_hit(r, s.decodes);
                (api.destroy_result)(r);
                if found.is_some() {
                    hit = found;
                    (api.reset)(sp, s.ptr);
                }
            }
        }
        hit
    }
}

/// The phrase in `r` (`None` when nothing was spotted), found in decode
/// step `decodes`.
unsafe fn read_hit(r: *const KeywordResult, decodes: u64) -> Option<Hit> {
    // SAFETY: `r` is a live result (or NULL); `keyword` is NUL-terminated
    // and `timestamps` holds `count` values.
    unsafe {
        let r = r.as_ref()?;
        if r.keyword.is_null() {
            return None;
        }
        let key = CStr::from_ptr(r.keyword).to_string_lossy().into_owned();
        if key.is_empty() {
            return None;
        }
        let last = usize::try_from(r.count).ok().and_then(|n| n.checked_sub(1));
        let end_s = match last {
            Some(i) if !r.timestamps.is_null() => phrase_end(decodes, *r.timestamps.add(i)),
            _ => None,
        };
        Some(Hit { key, end_s })
    }
}

/// The end of a phrase spotted in decode step `decodes` whose last token
/// came `last_s` after the result's time origin, in seconds since the
/// stream was created. The origin moves on every reset (sherpa-onnx also
/// resets a stream itself after 1.5 s of silence), so `last_s` alone says
/// nothing; but a reset always falls between decode steps, and the hit
/// comes in the step holding the frame NUM_TRAILING_BLANKS + 1 past the
/// last token. That step's end is `decodes` steps in. A hit in a later step
/// puts the end late, never early. Measured within 0.05 s of the phrase's
/// spoken end, before and after resets.
fn phrase_end(decodes: u64, last_s: f32) -> Option<f64> {
    let per_step = STEP_FRAMES / SUBSAMPLING;
    let last = (f64::from(last_s) / (FEATURE_SHIFT_S * SUBSAMPLING as f64)).round();
    if !(0.0..1e9).contains(&last) {
        return None;
    }
    let last = last as u64;
    let hit_frame = last + NUM_TRAILING_BLANKS as u64 + 1;
    let step_end = (hit_frame / per_step + 1) * per_step;
    let frames = (decodes * STEP_FRAMES).checked_sub((step_end - last) * SUBSAMPLING)?;
    Some(frames as f64 * FEATURE_SHIFT_S)
}

impl Drop for Stream {
    fn drop(&mut self) {
        let s = self.state.get_mut().unwrap_or_else(|e| e.into_inner()).ptr;
        // SAFETY: destroyed once, before the spotter (we hold an Arc).
        unsafe { (self.spotter.api.destroy_stream)(s) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result(keyword: &CStr, times: &[f32], start: f32) -> KeywordResult {
        KeywordResult {
            keyword: keyword.as_ptr(),
            _tokens: null(),
            _tokens_arr: null(),
            count: i32::try_from(times.len()).unwrap(),
            timestamps: times.as_ptr(),
            _start_time: start,
        }
    }

    /// sherpa-onnx 2.0.4 on espeak's "hey ronin" after 1-30 s of silence,
    /// and again after a speech clip (resets: ours, and its own after
    /// 1.5 s of silence): (decode steps, last token time, spoken end).
    #[test]
    fn a_phrase_ends_where_it_was_said() {
        let seen = [
            (6, 1.68, 1.648),
            (22, 0.72, 6.809),
            (19, 0.88, 5.648),
            (34, 1.08, 10.648),
            (97, 1.88, 30.648),
            (113, 4.8, 35.809),
            (10, 1.32, 2.948),
            (43, 0.76, 13.509),
        ];
        for (decodes, last, said) in seen {
            let end = phrase_end(decodes, last).unwrap();
            assert!(
                (end - said).abs() <= 0.06,
                "{decodes} {last}: {end} vs {said}"
            );
        }
    }

    #[test]
    fn an_impossible_time_has_no_end() {
        assert_eq!(phrase_end(1, 30.0), None);
        assert_eq!(phrase_end(5, -1.0), None);
        assert_eq!(phrase_end(5, f32::NAN), None);
    }

    #[test]
    fn a_hit_carries_its_end() {
        let times = [1.2, 1.32, 1.4, 1.52, 1.68];
        let r = result(c"WAKE", &times, 0.0);
        let hit = unsafe { read_hit(&r, 6) }.unwrap();
        assert_eq!(hit.key, "WAKE");
        assert!((hit.end_s.unwrap() - 1.68).abs() < 1e-9);
        let r = result(c"STOP", &[], 0.0);
        assert_eq!(unsafe { read_hit(&r, 6) }.unwrap().end_s, None);
    }

    #[test]
    fn nothing_spotted_is_no_hit() {
        let r = result(c"", &[], 0.0);
        assert_eq!(unsafe { read_hit(&r, 6) }, None);
        assert_eq!(unsafe { read_hit(std::ptr::null(), 6) }, None);
    }
}
