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
const MAX_ACTIVE_PATHS: i32 = 4;
const NUM_TRAILING_BLANKS: i32 = 1;
const NUM_THREADS: i32 = 1;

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
    // (tokens, tokens_arr, count, timestamps, start_time, json follow)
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
            ptr: Mutex::new(ptr),
        })
    }
}

impl Drop for Spotter {
    fn drop(&mut self) {
        // SAFETY: streams hold an Arc, so none outlives the spotter.
        unsafe { (self.api.destroy)(self.ptr) };
    }
}

/// Per-audio-stream spotting state (one per session / listener run).
pub struct Stream {
    spotter: Arc<Spotter>,
    ptr: Mutex<Ptr>,
}

// SAFETY: the stream pointer is only used under the mutex.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    /// Feed one 16 kHz frame; return a keyword key on a hit.
    pub fn feed(&self, frame: &[f32]) -> Option<String> {
        let s = self.ptr.lock().unwrap_or_else(|e| e.into_inner());
        let (api, sp) = (&self.spotter.api, self.spotter.ptr);
        let n = i32::try_from(frame.len()).unwrap_or(i32::MAX);
        let mut hit = None;
        // SAFETY: valid spotter/stream; `frame` lives for the call.
        unsafe {
            (api.accept)(*s, SAMPLE_RATE, frame.as_ptr(), n);
            while (api.is_ready)(sp, *s) != 0 {
                (api.decode)(sp, *s);
                let r = (api.result)(sp, *s);
                let key = keyword(r);
                (api.destroy_result)(r);
                if !key.is_empty() {
                    hit = Some(key);
                    (api.reset)(sp, *s);
                }
            }
        }
        hit
    }
}

/// `result.keyword` ("" when nothing was spotted).
unsafe fn keyword(r: *const KeywordResult) -> String {
    // SAFETY: `r` is a live result (or NULL); `keyword` is NUL-terminated.
    unsafe {
        if r.is_null() || (*r).keyword.is_null() {
            return String::new();
        }
        CStr::from_ptr((*r).keyword).to_string_lossy().into_owned()
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        let s = *self.ptr.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: destroyed once, before the spotter (we hold an Arc).
        unsafe { (self.spotter.api.destroy_stream)(s) };
    }
}
