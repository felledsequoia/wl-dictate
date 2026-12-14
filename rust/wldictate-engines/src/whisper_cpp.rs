//! Whisper on whisper.cpp (ggml, CUDA or CPU): the C ABI of the add-on
//! library `libwlwhisper.so` (`whisper-shim/wl_whisper.c`, ABI v2) loaded
//! with `dlopen`, the shim's token lines to words
//! (`FasterWhisperTranscriber.transcribe`), and ggml model resolution.
//! Loading at run time keeps whisper.cpp + CUDA kernels out of the main
//! binary (same reasoning as `parakeet_cpp`).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;

use crate::hf;

/// ABI version this code speaks (`wlw_abi`).
pub const ABI: c_int = 2;
/// Hallucination guard: segments that are almost certainly silence
/// artifacts (`_NO_SPEECH_PROB_MAX`, `_AVG_LOGPROB_MIN`).
pub const NO_SPEECH_PROB_MAX: f64 = 0.85;
pub const AVG_LOGPROB_MIN: f64 = -1.2;
/// Final-decode beam width on a GPU / on the CPU (`_final_beam`).
pub const BEAM_GPU: c_int = 5;
pub const BEAM_CPU: c_int = 2;
/// whisper.cpp token times are centiseconds.
const CS: f64 = 100.0;
const MODELS_REPO: &str = "ggerganov/whisper.cpp";
const DISTIL_REPO: &str = "distil-whisper/";
/// Smallest probability fed to `ln` (a zero would be -inf).
const MIN_PROB: f64 = 1e-9;

type Ptr = *mut c_void;

struct Api {
    _lib: Library,
    load: unsafe extern "C" fn(*const c_char, c_int, c_int) -> Ptr,
    free: unsafe extern "C" fn(Ptr),
    free_string: unsafe extern "C" fn(*mut c_char),
    error: unsafe extern "C" fn() -> *const c_char,
    transcribe: unsafe extern "C" fn(
        Ptr,
        *const f32,
        c_int,
        c_int,
        *const c_char,
        *const c_char,
    ) -> *mut c_char,
}

fn text(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: non-null NUL-terminated string owned by the library.
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// The loaded library (shared by its contexts).
#[derive(Clone)]
pub struct Lib(Arc<Api>);

impl Lib {
    pub fn open(path: &Path) -> Result<Self, String> {
        // SAFETY: symbols are resolved against wl_whisper.c (ABI v2).
        unsafe {
            let lib = Library::new(path).map_err(|e| format!("{}: {e}", path.display()))?;
            macro_rules! sym {
                ($name:literal) => {
                    *lib.get(concat!($name, "\0").as_bytes())
                        .map_err(|e| format!("{}: {e}", path.display()))?
                };
            }
            let abi: unsafe extern "C" fn() -> c_int = sym!("wlw_abi");
            if abi() != ABI {
                return Err(format!("{}: unsupported ABI {}", path.display(), abi()));
            }
            Ok(Self(Arc::new(Api {
                load: sym!("wlw_load"),
                free: sym!("wlw_free"),
                free_string: sym!("wlw_free_string"),
                error: sym!("wlw_error"),
                transcribe: sym!("wlw_transcribe"),
                _lib: lib,
            })))
        }
    }

    /// Load a ggml model on the GPU (`gpu` = device index) or the CPU.
    pub fn load(&self, model: &Path, gpu: Option<i32>) -> Result<Context, String> {
        let c = CString::new(model.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: valid C string; NULL on failure.
        let ctx =
            unsafe { (self.0.load)(c.as_ptr(), c_int::from(gpu.is_some()), gpu.unwrap_or(0)) };
        if ctx.is_null() {
            // SAFETY: thread-local error string of the last call.
            return Err(text(unsafe { (self.0.error)() }));
        }
        Ok(Context {
            api: self.0.clone(),
            ctx,
        })
    }
}

/// One loaded model; dropping it frees it (VRAM).
pub struct Context {
    api: Arc<Api>,
    ctx: Ptr,
}

// SAFETY: used from one thread at a time (&mut self methods only).
unsafe impl Send for Context {}
// SAFETY: a shared reference can do nothing with the context.
unsafe impl Sync for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: created by wlw_load, freed once.
        unsafe { (self.api.free)(self.ctx) };
    }
}

impl Context {
    /// Decode 16 kHz mono audio; the shim's token lines as segments.
    /// `beam` <= 1 is greedy.
    pub fn decode(
        &mut self,
        pcm: &[f32],
        beam: c_int,
        prompt: Option<&str>,
        language: &str,
    ) -> Result<Vec<Segment>, String> {
        let n = c_int::try_from(pcm.len()).map_err(|e| e.to_string())?;
        let prompt = CString::new(prompt.unwrap_or_default().replace('\0', "")).unwrap_or_default();
        let lang = CString::new(language.replace('\0', "")).unwrap_or_default();
        // SAFETY: `n` samples; returns NULL or a string released below.
        let out = unsafe {
            (self.api.transcribe)(
                self.ctx,
                pcm.as_ptr(),
                n,
                beam,
                prompt.as_ptr(),
                lang.as_ptr(),
            )
        };
        if out.is_null() {
            // SAFETY: thread-local error string.
            return Err(text(unsafe { (self.api.error)() }));
        }
        let lines = text(out);
        // SAFETY: returned by the call above, freed once.
        unsafe { (self.api.free_string)(out) };
        Ok(parse(&lines))
    }
}

/// One text token: times in seconds, probability, raw bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    /// whisper.cpp's heuristic times (unreliable: seconds off).
    pub start: f64,
    pub end: f64,
    /// Start from the cross-attention DTW alignment, when the model has one.
    pub dtw: Option<f64>,
    pub prob: f64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Segment {
    pub no_speech_prob: f64,
    /// Start and end of the segment in seconds.
    pub start: f64,
    pub end: f64,
    pub tokens: Vec<Token>,
}

impl Segment {
    /// Mean token log probability (faster-whisper's `avg_logprob`).
    pub fn avg_logprob(&self) -> f64 {
        if self.tokens.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.tokens.iter().map(|t| t.prob.max(MIN_PROB).ln()).sum();
        sum / self.tokens.len() as f64
    }
}

fn unhex(s: &str) -> Vec<u8> {
    s.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .filter_map(|p| u8::from_str_radix(std::str::from_utf8(p).ok()?, 16).ok())
        .collect()
}

/// Parse the shim's `S`/`T` lines (see `wl_whisper.c`). Malformed lines
/// are skipped.
pub fn parse(lines: &str) -> Vec<Segment> {
    let mut segs: Vec<Segment> = vec![];
    for line in lines.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f.as_slice() {
            ["S", p, t0, t1] => segs.push(Segment {
                no_speech_prob: p.parse().unwrap_or(0.0),
                start: t0.parse::<f64>().unwrap_or(0.0) / CS,
                end: t1.parse::<f64>().unwrap_or(0.0) / CS,
                tokens: vec![],
            }),
            ["T", t0, t1, dtw, p, hex] => {
                let (Ok(t0), Ok(t1), Ok(dtw), Ok(p)) = (
                    t0.parse::<f64>(),
                    t1.parse::<f64>(),
                    dtw.parse::<f64>(),
                    p.parse(),
                ) else {
                    continue;
                };
                if let Some(s) = segs.last_mut() {
                    s.tokens.push(Token {
                        start: t0 / CS,
                        end: t1.max(t0) / CS,
                        dtw: (dtw >= 0.0).then_some(dtw / CS),
                        prob: p,
                        bytes: unhex(hex),
                    });
                }
            }
            _ => {}
        }
    }
    segs
}

/// `(text, start, end, prob)` of one word; `text` keeps Whisper's
/// leading-space convention.
pub type DocWord = (String, f64, f64, f64);

/// One word being built: bytes, start, end, probability sum, token count.
type Building = (Vec<u8>, f64, f64, f64, usize);

/// Words of every segment that passes the hallucination guard. A token
/// that starts with a space (or the first of a segment) opens a word;
/// the rest (sub-words, punctuation) extend it. The probability is the
/// mean of its tokens' (faster-whisper's word probability).
pub fn segments_to_words(segs: &[Segment]) -> Vec<DocWord> {
    let mut words = vec![];
    for seg in segs {
        if seg.no_speech_prob > NO_SPEECH_PROB_MAX && seg.avg_logprob() < AVG_LOGPROB_MIN {
            continue; // near-certain silence hallucination
        }
        let times = crate::whisper_align::token_times(seg);
        let mut cur: Option<Building> = None;
        for (t, &(start, end)) in seg.tokens.iter().zip(&times) {
            let opens = t.bytes.first() == Some(&b' ');
            match cur.as_mut() {
                // Punctuation joins the word's text only: the word keeps
                // its own end (faster-whisper's `merge_punctuations`).
                // whisper.cpp stamps a full stop at the next segment's
                // start, seconds after the word; taking that as the word's
                // end hands the streaming engine a word that "ends" past
                // the cut, so the next window re-hears and re-types it.
                Some(c) if !opens && crate::whisper_align::is_punctuation(&t.bytes) => {
                    c.0.extend_from_slice(&t.bytes);
                }
                Some(c) if !opens => {
                    c.0.extend_from_slice(&t.bytes);
                    c.2 = end;
                    c.3 += t.prob;
                    c.4 += 1;
                }
                _ => {
                    flush(&mut words, cur.take());
                    cur = Some((t.bytes.clone(), start, end, t.prob, 1));
                }
            }
        }
        flush(&mut words, cur);
    }
    words
}

fn flush(words: &mut Vec<DocWord>, cur: Option<Building>) {
    if let Some((bytes, s, e, p, n)) = cur {
        let w = String::from_utf8_lossy(&bytes).into_owned();
        if !w.trim().is_empty() {
            words.push((w, s, e, p / n as f64));
        }
    }
}

/// Prompt with the user glossary (`FasterWhisperTranscriber.transcribe`).
pub fn with_vocabulary(vocabulary: &str, prompt: Option<&str>) -> Option<String> {
    let vocabulary = vocabulary.trim();
    if vocabulary.is_empty() {
        return prompt.map(str::to_owned);
    }
    let p = format!("(Glossary: {vocabulary}.) {}", prompt.unwrap_or_default());
    Some(p.trim().to_owned())
}

/// Hub repo and file of a ggml model by its faster-whisper name
/// (`small.en`, `large-v3-turbo`, `distil-large-v3`, ...).
pub fn model_file(name: &str) -> Result<(String, String), String> {
    if let Some(rest) = name.strip_prefix("distil-") {
        let repo = if rest == "large-v3" || rest == "large-v3.5" {
            format!("{DISTIL_REPO}distil-{rest}-ggml")
        } else {
            format!("{DISTIL_REPO}distil-{rest}")
        };
        return Ok((repo, format!("ggml-distil-{rest}.bin")));
    }
    let ok = !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_');
    if !ok {
        return Err(format!("unsupported Whisper model '{name}'"));
    }
    Ok((MODELS_REPO.into(), format!("ggml-{name}.bin")))
}

/// The ggml file of `name` (cached snapshot first, download if missing).
pub fn resolve_model(name: &str) -> Result<PathBuf, String> {
    let (repo, file) = model_file(name)?;
    let cache = hf::cache_dir();
    let snap = match hf::cached_snapshot(&cache, &repo, "main") {
        Some(s) if s.join(&file).exists() => s,
        _ => hf::download(&cache, &repo, "main", std::slice::from_ref(&file))?,
    };
    let path = snap.join(&file);
    path.exists()
        .then_some(path)
        .ok_or_else(|| format!("{repo} has no {file}"))
}

/// Language of every decode (`language="en"` in the Python backend).
const LANGUAGE: &str = "en";
/// Library file name inside the add-on folder, and the override variable
/// for a hand-built library (development, benches).
pub const LIB_NAME: &str = "libwlwhisper.so";
pub const LIB_ENV: &str = "WLD_WHISPER_LIB";
/// Add-on folder prefix (`whisper-cpp-<version>/`).
const ADDON_PREFIX: &str = "whisper-cpp-";
/// Warmup decode length (one second of noise, `warmup()`).
const WARMUP_SAMPLES: usize = 16_000;

/// Where `libwlwhisper.so` is: `$WLD_WHISPER_LIB`, else the newest
/// `whisper-cpp-*` add-on under `addons_root`.
pub fn locate_lib(addons_root: &Path) -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os(LIB_ENV) {
        return Ok(p.into());
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(addons_root)
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    dirs.sort();
    dirs.iter()
        .rev()
        .filter(|d| {
            d.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(ADDON_PREFIX))
        })
        .map(|d| d.join(LIB_NAME))
        .find(|p| p.exists())
        .ok_or_else(|| {
            format!(
                "the Whisper engine ({LIB_NAME}) is not installed: no {ADDON_PREFIX}* add-on in {} and {LIB_ENV} is unset \
                 (build it with utils/build_whisper_addon.sh and set {ARCHIVE_ENV} to the archive)",
                addons_root.display(),
                ARCHIVE_ENV = crate::whisper_addon::ARCHIVE_ENV
            )
        })
}

/// A loaded Whisper model (`FasterWhisperTranscriber`).
pub struct Whisper {
    ctx: Context,
    pub device: String,
    vocabulary: String,
    final_beam: c_int,
}

impl Whisper {
    /// `gpu`: device index, None for the CPU. Beam widths follow the
    /// hardware (wide only where the cost hides in the end-of-utterance
    /// silence).
    pub fn new(ctx: Context, gpu: Option<i32>, vocabulary: &str) -> Self {
        Self {
            ctx,
            device: if gpu.is_some() { "cuda" } else { "cpu" }.into(),
            vocabulary: vocabulary.trim().to_owned(),
            final_beam: if gpu.is_some() { BEAM_GPU } else { BEAM_CPU },
        }
    }

    /// Timestamped words. Interim decodes are greedy (re-run constantly,
    /// latency-bound); the final decode uses the hardware beam.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        final_: bool,
        prompt: Option<&str>,
    ) -> Result<Vec<DocWord>, String> {
        let prompt = with_vocabulary(&self.vocabulary, prompt);
        let beam = if final_ { self.final_beam } else { 1 };
        let segs = self.ctx.decode(audio, beam, prompt.as_deref(), LANGUAGE)?;
        Ok(segments_to_words(&segs))
    }

    /// One throwaway final decode so the first real one is not slow.
    pub fn warmup(&mut self) -> Result<(), String> {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let noise: Vec<f32> = (0..WARMUP_SAMPLES)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.02
            })
            .collect();
        self.transcribe(&noise, true, None).map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> String {
        s.bytes().map(|b| format!("{b:02x}")).collect()
    }

    fn lines(no_speech: f64, toks: &[(&str, i64, i64, f64)]) -> String {
        let mut s = format!("S\t{no_speech}\t0\t1000\n");
        for (t, a, b, p) in toks {
            s += &format!("T\t{a}\t{b}\t-1\t{p}\t{}\n", hex(t));
        }
        s
    }

    /// Tokens with DTW times: (text, heuristic t0, t1, dtw, prob); the
    /// segment starts at `seg_start` (centiseconds).
    fn lines_dtw(seg_start: i64, toks: &[(&str, i64, i64, i64, f64)]) -> String {
        let mut s = format!("S\t0\t{seg_start}\t2000\n");
        for (t, a, b, d, p) in toks {
            s += &format!("T\t{a}\t{b}\t{d}\t{p}\t{}\n", hex(t));
        }
        s
    }

    #[test]
    fn dtw_times_replace_the_heuristic_ones() {
        // From a real decode: whisper.cpp's t_dtw is a token's end, the
        // heuristic times are a second off and stamp "." at 7.00 s.
        let segs = parse(&lines_dtw(
            500,
            &[
                (" in", 500, 518, 524, 0.9),
                (" length", 518, 595, 556, 0.6),
                (".", 700, 700, 580, 0.9),
                (" I", 700, 711, 748, 1.0),
                (" suppose", 736, 788, 792, 1.0),
            ],
        ));
        let w = segments_to_words(&segs);
        let got: Vec<(&str, f64, f64)> = w.iter().map(|w| (w.0.as_str(), w.1, w.2)).collect();
        assert_eq!(got[0], (" in", 5.0, 5.24));
        assert_eq!(got[1], (" length.", 5.24, 5.56), "own end, not the stop's");
        // 1.68 s after a full stop is a pause: capped at twice the median.
        assert_eq!((got[2].0, got[2].2), (" I", 7.48));
        assert!((got[2].1 - 6.84).abs() < 1e-9, "{}", got[2].1);
        assert_eq!(got[3], (" suppose", 7.48, 7.92));
    }

    #[test]
    fn stray_full_stop_does_not_stretch_the_word() {
        // "length" ends at 5.95 s, whisper.cpp stamps the "." at 7.00 s.
        let segs = parse(&lines(
            0.0,
            &[
                (" length", 518, 595, 0.6),
                (".", 700, 700, 0.9),
                (" I", 700, 711, 1.0),
            ],
        ));
        let w = segments_to_words(&segs);
        assert_eq!(w[0], (" length.".into(), 5.18, 5.95, 0.6));
        assert_eq!(w[1].0, " I");
    }

    #[test]
    fn split_utf8_character_is_rejoined() {
        // "é" = C3 A9 split over two tokens.
        let text = format!(
            "S\t0\t0\t30\nT\t0\t10\t-1\t1\t{}\nT\t10\t20\t-1\t1\tc3\nT\t20\t30\t-1\t1\ta9\n",
            hex(" caf")
        );
        let w = segments_to_words(&parse(&text));
        assert_eq!(w[0].0, " café");
    }

    #[test]
    fn silence_hallucination_is_dropped() {
        let bad = parse(&lines(0.95, &[(" Thanks", 0, 50, 0.1)]));
        assert!(segments_to_words(&bad).is_empty());
        // Confident speech survives a high no-speech probability.
        let ok = parse(&lines(0.95, &[(" Thanks", 0, 50, 0.9)]));
        assert_eq!(segments_to_words(&ok).len(), 1);
    }

    #[test]
    fn malformed_lines_are_skipped() {
        assert!(parse("T\t0\t1\t-1\t0.5\t41\nX\nS\tx\t0\t0\n").len() <= 1);
        assert!(segments_to_words(&parse("")).is_empty());
    }

    #[test]
    fn vocabulary_prompt() {
        assert_eq!(with_vocabulary("", Some("hi")).as_deref(), Some("hi"));
        assert_eq!(with_vocabulary(" ", None), None);
        assert_eq!(
            with_vocabulary("Kubernetes", None).as_deref(),
            Some("(Glossary: Kubernetes.)")
        );
        assert_eq!(
            with_vocabulary("a b", Some("x y")).as_deref(),
            Some("(Glossary: a b.) x y")
        );
    }

    #[test]
    fn model_names() {
        assert_eq!(
            model_file("small.en").unwrap(),
            ("ggerganov/whisper.cpp".into(), "ggml-small.en.bin".into())
        );
        assert_eq!(
            model_file("distil-small.en").unwrap(),
            (
                "distil-whisper/distil-small.en".into(),
                "ggml-distil-small.en.bin".into()
            )
        );
        assert_eq!(
            model_file("distil-large-v3").unwrap().0,
            "distil-whisper/distil-large-v3-ggml"
        );
        assert!(model_file("../x").is_err());
        assert!(model_file("").is_err());
    }
}
