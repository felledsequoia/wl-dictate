//! Whisper engine gate (docs/rust-port-harness.md): decodes the 320
//! LibriSpeech clips through `whisper_cpp::Whisper` and writes the same
//! JSON as `utils/bench_whisper_port.py py`, scored by its `score` mode.
//!
//!   WLD_WHISPER_LIB=.../libwlwhisper.so CUDA_VISIBLE_DEVICES=1 \
//!     cargo run --release -p wldictate-engines --example bench_whisper -- \
//!     small.en OUT.json [cpu]

use std::path::Path;
use std::time::Instant;

use serde_json::{Value, json};
use wldictate_engines::whisper_cpp::{Lib, Whisper, locate_lib, resolve_model};

const DATA: &str = "/mnt/SSD2/asrbench/data";
const LENGTHS_S: [usize; 4] = [2, 5, 10, 20];
const REPS: usize = 30;
const RATE: usize = 16_000;

fn load_wav(p: &Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut i = 12;
    while i + 8 <= b.len() {
        let size = u32::from_le_bytes([b[i + 4], b[i + 5], b[i + 6], b[i + 7]]) as usize;
        if &b[i..i + 4] == b"data" {
            let end = (i + 8 + size).min(b.len());
            return b[i + 8..end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                .collect();
        }
        i += 8 + size + (size & 1);
    }
    panic!("{}: no data chunk", p.display());
}

fn join(words: Vec<(String, f64, f64, f64)>) -> String {
    words
        .into_iter()
        .map(|w| w.0)
        .collect::<String>()
        .trim()
        .to_owned()
}

fn pct(sorted: &[f64], q: f64) -> f64 {
    let v = sorted[((sorted.len() as f64 * q) as usize).min(sorted.len() - 1)];
    (v * 10.0).round() / 10.0
}

fn latency(m: &mut Whisper, clip: &[f32], final_: bool) -> Value {
    let mut out = serde_json::Map::new();
    for sec in LENGTHS_S {
        let x = &clip[..RATE * sec];
        m.transcribe(x, final_, None).unwrap();
        let mut ts: Vec<f64> = (0..REPS)
            .map(|_| {
                let s = Instant::now();
                m.transcribe(x, final_, None).unwrap();
                s.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        ts.sort_by(f64::total_cmp);
        out.insert(
            sec.to_string(),
            json!({"p50": pct(&ts, 0.5), "p95": pct(&ts, 0.95)}),
        );
    }
    Value::Object(out)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (model, out) = (&args[1], &args[2]);
    let cpu = args.get(3).is_some_and(|a| a == "cpu");
    let t0 = Instant::now();
    let root = wldictate_engines::addons::root();
    let lib = Lib::open(&locate_lib(&root).unwrap()).unwrap();
    let gpu = (!cpu).then_some(0);
    let ctx = lib.load(&resolve_model(model).unwrap(), gpu).unwrap();
    let mut m = Whisper::new(ctx, gpu, "");
    let load_s = t0.elapsed().as_secs_f64();
    let t = Instant::now();
    m.warmup().unwrap();
    let warm_s = t.elapsed().as_secs_f64();

    let refs: Value =
        serde_json::from_slice(&std::fs::read(format!("{DATA}/refs.json")).unwrap()).unwrap();
    let keys: Vec<&String> = refs.as_object().unwrap().keys().collect();
    let audio: Vec<Vec<f32>> = keys
        .iter()
        .map(|k| load_wav(Path::new(&format!("{DATA}/{k}.wav"))))
        .collect();
    let long = keys.iter().position(|k| k.starts_with("long/")).unwrap();
    let lat_interim = latency(&mut m, &audio[long], false);
    let lat_final = latency(&mut m, &audio[long], true);
    let mut clips = serde_json::Map::new();
    let t = Instant::now();
    for (k, x) in keys.iter().zip(&audio) {
        let s = Instant::now();
        let hyp = join(m.transcribe(x, true, None).unwrap());
        clips.insert(
            (*k).clone(),
            json!({"hyp": hyp, "secs": s.elapsed().as_secs_f64()}),
        );
    }
    let meta = json!({
        "impl": "rust-whispercpp", "model": model, "device": m.device,
        "load_s": (load_s * 100.0).round() / 100.0,
        "warmup_s": (warm_s * 100.0).round() / 100.0,
        "latency_ms_interim": lat_interim, "latency_ms_final": lat_final,
        "all_clips_s": (t.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    });
    println!("{meta}");
    std::fs::write(
        out,
        serde_json::to_string_pretty(&json!({"meta": meta, "clips": clips})).unwrap(),
    )
    .unwrap();
    std::process::exit(0); // ggml teardown at exit is not needed
}
