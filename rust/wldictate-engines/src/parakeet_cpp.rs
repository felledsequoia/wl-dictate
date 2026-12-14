//! Parakeet on parakeet.cpp (ggml, Vulkan backend): the C API of
//! `libparakeet.so` (`parakeet_capi.h`, ABI v10) and the ggml device
//! registry it exports, loaded with `dlopen`, plus the timestamp-JSON to
//! words mapping (`wldictate/parakeet_cpp.py`).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

use libloading::Library;
use serde_json::Value;
use wldictate_core::pycompat::strip;

/// Transducer head for TDT models.
pub const DECODER_DEFAULT: c_int = 0;
const SAMPLE_RATE: c_int = 16_000;
const DEFAULT_FRAME_S: f64 = 0.08;
const TRAILING_PUNCT: &[char] = &['.', ',', '?', '!', ';', ':'];

type Ptr = *mut c_void;

#[repr(C)]
struct DevCaps {
    async_: bool,
    host_buffer: bool,
    from_ptr: bool,
    events: bool,
}

/// `struct ggml_backend_dev_props` (ggml-backend.h).
#[repr(C)]
struct DevProps {
    name: *const c_char,
    description: *const c_char,
    memory_free: usize,
    memory_total: usize,
    kind: c_int,
    device_id: *const c_char,
    caps: DevCaps,
}

struct Api {
    _lib: Library,
    load: unsafe extern "C" fn(*const c_char) -> Ptr,
    load_error: unsafe extern "C" fn() -> *const c_char,
    free: unsafe extern "C" fn(Ptr),
    free_string: unsafe extern "C" fn(Ptr),
    last_error: unsafe extern "C" fn(Ptr) -> *const c_char,
    dev_by_name: unsafe extern "C" fn(*const c_char) -> Ptr,
    dev_description: unsafe extern "C" fn(Ptr) -> *const c_char,
    dev_count: unsafe extern "C" fn() -> usize,
    dev_get: unsafe extern "C" fn(usize) -> Ptr,
    dev_get_props: unsafe extern "C" fn(Ptr, *mut DevProps),
    transcribe: unsafe extern "C" fn(Ptr, *const f32, *const c_int, c_int, c_int, c_int) -> Ptr,
}

/// Owned text of a C string (lossy UTF-8, like `decode(errors="replace")`).
fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: non-null, NUL-terminated strings owned by the library.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// The loaded library (shared by its contexts).
#[derive(Clone)]
pub struct Lib(Arc<Api>);

impl Lib {
    pub fn open(path: &Path) -> Result<Self, String> {
        // SAFETY: symbols are resolved against parakeet_capi.h (ABI v10)
        // and ggml-backend.h; the library's constructors are benign.
        unsafe {
            let lib = Library::new(path).map_err(|e| format!("{}: {e}", path.display()))?;
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get(concat!($name, "\0").as_bytes())
                        .map_err(|e| format!("{}: {e}", path.display()))?
                };
            }
            Ok(Self(Arc::new(Api {
                load: sym!("parakeet_capi_load"),
                load_error: sym!("parakeet_capi_load_error"),
                free: sym!("parakeet_capi_free"),
                free_string: sym!("parakeet_capi_free_string"),
                last_error: sym!("parakeet_capi_last_error"),
                dev_by_name: sym!("ggml_backend_dev_by_name"),
                dev_description: sym!("ggml_backend_dev_description"),
                dev_count: sym!("ggml_backend_dev_count"),
                dev_get: sym!("ggml_backend_dev_get"),
                dev_get_props: sym!("ggml_backend_dev_get_props"),
                transcribe: sym!("parakeet_capi_transcribe_pcm_batch_json"),
                _lib: lib,
            })))
        }
    }

    /// The device's description when ggml has a device of that name.
    pub fn device(&self, name: &str) -> Option<String> {
        let c = CString::new(name).ok()?;
        // SAFETY: valid C string; returns NULL or a registry-owned device.
        let dev = unsafe { (self.0.dev_by_name)(c.as_ptr()) };
        // SAFETY: `dev` is a live registry device.
        (!dev.is_null()).then(|| text(unsafe { (self.0.dev_description)(dev) }))
    }

    /// ggml's name ("Vulkan1") for the device at a PCI address (lower case).
    pub fn device_for_pci(&self, pci: &str) -> Option<String> {
        // SAFETY: indices below dev_count are valid; props are filled by
        // the library and its strings live as long as the registry.
        unsafe {
            for i in 0..(self.0.dev_count)() {
                let mut props: DevProps = std::mem::zeroed();
                (self.0.dev_get_props)((self.0.dev_get)(i), &mut props);
                let name = text(props.name);
                if text(props.device_id).to_lowercase() == pci && !name.is_empty() {
                    return Some(name);
                }
            }
        }
        None
    }

    /// Load a GGUF model; the error is parakeet.cpp's load error.
    pub fn load(&self, gguf: &Path) -> Result<Context, String> {
        let c = CString::new(gguf.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: valid C string; NULL on failure.
        let ctx = unsafe { (self.0.load)(c.as_ptr()) };
        if ctx.is_null() {
            // SAFETY: thread-local error string of the last load.
            return Err(text(unsafe { (self.0.load_error)() }));
        }
        Ok(Context {
            api: self.0.clone(),
            ctx,
        })
    }
}

/// One loaded model. Dropping it frees the model (VRAM).
pub struct Context {
    api: Arc<Api>,
    ctx: Ptr,
}

// SAFETY: the context is used from one thread at a time (&mut self), and
// parakeet.cpp contexts are not tied to the creating thread.
unsafe impl Send for Context {}
// SAFETY: every method touching the context takes &mut self; a shared
// reference can do nothing with it.
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: created by parakeet_capi_load, freed exactly once.
        unsafe { (self.api.free)(self.ctx) };
    }
}

impl Context {
    /// The timestamp JSON document for 16 kHz mono audio; the error is
    /// parakeet.cpp's last error.
    pub fn decode(&mut self, pcm: &[f32]) -> Result<Value, String> {
        let n = [c_int::try_from(pcm.len()).map_err(|e| e.to_string())?];
        // SAFETY: one clip of `n[0]` samples; returns NULL or a library-
        // owned string released with free_string below.
        let out = unsafe {
            (self.api.transcribe)(
                self.ctx,
                pcm.as_ptr(),
                n.as_ptr(),
                1,
                SAMPLE_RATE,
                DECODER_DEFAULT,
            )
        };
        if out.is_null() {
            // SAFETY: live context.
            return Err(text(unsafe { (self.api.last_error)(self.ctx) }));
        }
        let json = text(out as *const c_char);
        // SAFETY: returned by the transcribe call above, freed once.
        unsafe { (self.api.free_string)(out) };
        let mut docs: Vec<Value> = serde_json::from_str(&json).map_err(|e| e.to_string())?;
        if docs.is_empty() {
            return Err("parakeet.cpp returned no result".into());
        }
        Ok(docs.swap_remove(0))
    }
}

/// `(text, start, end, prob)` of one word.
pub type DocWord = (String, f64, f64, f64);

fn num(v: Option<&Value>) -> Option<f64> {
    v.and_then(Value::as_f64)
}

/// parakeet.cpp's timestamp JSON to Whisper-style words (see the Python
/// docstring of `doc_to_words`): leading space, word end = last *spoken*
/// token + one frame, capped by parakeet.cpp's own end.
pub fn doc_to_words(doc: &Value) -> Result<Vec<DocWord>, String> {
    let frame = num(doc.get("frame_sec"))
        .filter(|&f| f != 0.0)
        .unwrap_or(DEFAULT_FRAME_S);
    let empty = Vec::new();
    let list = |k: &str| doc.get(k).and_then(Value::as_array).unwrap_or(&empty);
    let token_ts = list("tokens")
        .iter()
        .map(|t| num(t.get("t")).ok_or("token without t"))
        .collect::<Result<Vec<f64>, _>>()?;
    let items = list("words");
    let mut words = Vec::new();
    for (i, w) in items.iter().enumerate() {
        let text = w.get("w").and_then(Value::as_str).ok_or("word without w")?;
        let start = num(w.get("start")).ok_or("word without start")?;
        let next_start = match items.get(i + 1) {
            Some(n) => num(n.get("start")).ok_or("word without start")?,
            None => f64::INFINITY,
        };
        let mut own: Vec<f64> = token_ts
            .iter()
            .copied()
            .filter(|&t| start <= t && t < next_start)
            .collect();
        if own.is_empty() {
            own.push(start);
        }
        let punct = text.chars().count() - text.trim_end_matches(TRAILING_PUNCT).chars().count();
        let spoken = if punct < own.len() {
            &own[..own.len() - punct]
        } else {
            &own[..1]
        };
        let end = num(w.get("end")).ok_or("word without end")?;
        let end = end.min(spoken[spoken.len() - 1] + frame);
        let prob = match w.get("conf") {
            Some(c) => c.as_f64().ok_or("conf is not a number")?,
            None => 1.0,
        };
        words.push((format!(" {text}"), start, end.max(start), prob));
    }
    words.retain(|w| !strip(&w.0).is_empty());
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn words_get_leading_space_and_spoken_end() {
        let doc = json!({
            "frame_sec": 0.08,
            "words": [
                {"w": "we", "start": 0.32, "end": 0.72, "conf": 0.98},
                {"w": "gospel.", "start": 0.72, "end": 2.40, "conf": 0.9},
            ],
            "tokens": [{"t": 0.32}, {"t": 0.72}, {"t": 0.88}, {"t": 1.60}],
        });
        let w = doc_to_words(&doc).unwrap();
        assert_eq!(w[0].0, " we");
        assert!((w[0].2 - 0.40).abs() < 1e-9);
        assert!((w[1].2 - 0.96).abs() < 1e-9);
        assert_eq!(w[1].3, 0.9);
    }

    #[test]
    fn punctuation_only_word_and_defaults() {
        let doc = json!({"words": [{"w": "?", "start": 1.0, "end": 1.5}], "tokens": [{"t": 1.0}]});
        assert_eq!(
            doc_to_words(&doc).unwrap(),
            [(" ?".to_string(), 1.0, 1.08, 1.0)]
        );
        let blank = json!({"words": [{"w": " ", "start": 0.0, "end": 0.1}]});
        assert!(doc_to_words(&blank).unwrap().is_empty());
        assert!(doc_to_words(&json!({})).unwrap().is_empty());
    }
}
