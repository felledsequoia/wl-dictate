//! Hardware detection and contextual-model selection (`wldictate/hardware.py`).
//!
//! Probes GPU VRAM (`nvidia-smi`, then `rocm-smi`) and system RAM
//! (`/proc/meminfo`), then answers: which local GGUF should the LLM server
//! load, which Whisper model does "auto" mean, and which contextual profile
//! can this machine run. Detection never fails: a missing tool means "no
//! GPU" (VRAM 0).

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use fancy_regex::Regex;
use std::sync::LazyLock;
use wldictate_core::pycompat::{splitlines, strip};

/// Seconds a probe command may run before it is killed.
pub const PROBE_TIMEOUT_S: f64 = 4.0;
const POLL: Duration = Duration::from_millis(10);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resources {
    /// Largest single-GPU VRAM in MB (0 = no GPU detected).
    pub vram_mb: i64,
    /// Total system RAM in MB.
    pub ram_mb: i64,
    /// e.g. "NVIDIA GeForce RTX 4090"; "" when no GPU.
    pub gpu_name: String,
}

impl Resources {
    pub fn has_gpu(&self) -> bool {
        self.vram_mb > 0
    }
}

/// Run a probe; stdout on exit 0, None on any failure or timeout.
pub fn run(cmd: &[&str], timeout_s: f64) -> Option<String> {
    let (prog, args) = cmd.split_first()?;
    let mut child = Command::new(prog)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut buf = Vec::new();
        stdout.read_to_end(&mut buf).map(|_| buf)
    });
    let deadline = Instant::now() + Duration::try_from_secs_f64(timeout_s).unwrap_or_default();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(POLL),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    let out = reader.join().ok()?.ok()?;
    status
        .success()
        .then(|| String::from_utf8_lossy(&out).into_owned())
}

/// Python's `int(float(s))` for the numbers nvidia-smi prints; None where
/// Python raises ValueError (and for inf, where it raises OverflowError).
fn int_of_float(s: &str) -> Option<i64> {
    let x: f64 = s.parse().ok()?;
    x.is_finite().then_some(x.trunc() as i64)
}

/// (VRAM MB, name) of the largest GPU in `nvidia-smi
/// --query-gpu=memory.total,name --format=csv,noheader,nounits` output.
pub fn parse_nvidia(out: &str) -> (i64, String) {
    let (mut best_mb, mut best_name) = (0, String::new());
    for line in splitlines(out) {
        let parts: Vec<&str> = line.split(',').map(strip).collect();
        if parts.len() < 2 {
            continue;
        }
        let Some(mb) = int_of_float(parts[0]) else {
            continue;
        };
        if mb > best_mb {
            (best_mb, best_name) = (mb, parts[1].to_string());
        }
    }
    (best_mb, best_name)
}

/// (VRAM MB, "AMD GPU") of the largest GPU in `rocm-smi --showmeminfo
/// vram --csv` output: the first run of 7+ digits on a line is its total
/// in bytes.
pub fn parse_rocm(out: &str) -> (i64, String) {
    let mut best_mb: i64 = 0;
    for line in splitlines(out) {
        let Some(digits) = line
            .split(|c: char| !c.is_ascii_digit())
            .find(|run| run.len() >= 7)
        else {
            continue;
        };
        let bytes = digits.bytes().fold(0u128, |n, d| {
            n.saturating_mul(10).saturating_add(u128::from(d - b'0'))
        });
        let mb = i64::try_from(bytes / (1024 * 1024)).unwrap_or(i64::MAX);
        best_mb = best_mb.max(mb);
    }
    if best_mb == 0 {
        return (0, String::new());
    }
    (best_mb, "AMD GPU".into())
}

/// Python's `int()` on an ASCII token: optional sign, digits, single
/// underscores between digits.
fn py_int(s: &str) -> Option<i64> {
    let (neg, body) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') || body.contains("__") {
        return None;
    }
    let digits: String = body.chars().filter(|&c| c != '_').collect();
    let n: i64 = digits
        .parse()
        .ok()
        .filter(|_| digits.bytes().all(|b| b.is_ascii_digit()))?;
    Some(if neg { -n } else { n })
}

/// Total RAM in MB from `/proc/meminfo` text (0 if missing or malformed).
pub fn parse_meminfo(text: &str) -> i64 {
    for line in text.split_inclusive('\n') {
        if line.starts_with("MemTotal:") {
            return pycompat_split(line)
                .get(1)
                .and_then(|v| py_int(v))
                .map_or(0, |kb| kb.div_euclid(1024));
        }
    }
    0
}

fn pycompat_split(s: &str) -> Vec<&str> {
    wldictate_core::pycompat::split(s).collect()
}

/// Detect GPU VRAM + system RAM (uncached).
pub fn probe() -> Resources {
    let (mut vram_mb, mut gpu_name) = run(
        &[
            "nvidia-smi",
            "--query-gpu=memory.total,name",
            "--format=csv,noheader,nounits",
        ],
        PROBE_TIMEOUT_S,
    )
    .map_or((0, String::new()), |o| parse_nvidia(&o));
    if vram_mb == 0 {
        (vram_mb, gpu_name) = run(
            &["rocm-smi", "--showmeminfo", "vram", "--csv"],
            PROBE_TIMEOUT_S,
        )
        .map_or((0, String::new()), |o| parse_rocm(&o));
    }
    let ram_mb = std::fs::read_to_string("/proc/meminfo").map_or(0, |t| parse_meminfo(&t));
    Resources {
        vram_mb,
        ram_mb,
        gpu_name,
    }
}

// ── Model tiers ─────────────────────────────────────────────────────────────

/// A local GGUF the launcher can serve, with its resource floor:
/// `min_vram_mb` to run fully on the GPU, `min_ram_mb` (higher) on CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelTier {
    pub key: &'static str,
    pub hf_spec: &'static str,
    pub label: &'static str,
    pub min_vram_mb: i64,
    pub min_ram_mb: i64,
}

/// Largest first: the first that fits wins. Floors assume Q4_K_M/Q6 plus a
/// q8 KV cache at ~16k context, a little generous on purpose.
pub const LOCAL_MODEL_TIERS: [ModelTier; 4] = [
    ModelTier {
        key: "35b",
        hf_spec: "unsloth/Qwen3.6-35B-A3B-GGUF:Q4_K_M",
        label: "Qwen3.6-35B-A3B",
        min_vram_mb: 22000,
        min_ram_mb: 40000,
    },
    ModelTier {
        key: "9b",
        hf_spec: "unsloth/Qwen3.5-9B-MTP-GGUF:Q6_K",
        label: "Qwen3.5-9B",
        min_vram_mb: 8000,
        min_ram_mb: 12000,
    },
    ModelTier {
        key: "4b",
        // MTP GGUF: the launcher's --spec-type draft-mtp flags apply.
        hf_spec: "unsloth/Qwen3.5-4B-MTP-GGUF:Q4_K_M",
        label: "Qwen3.5-4B",
        min_vram_mb: 4200,
        min_ram_mb: 6000,
    },
    ModelTier {
        key: "1.7b",
        hf_spec: "unsloth/Qwen3-1.7B-GGUF:Q4_K_M",
        label: "Qwen3-1.7B",
        min_vram_mb: 2200,
        min_ram_mb: 3500,
    },
];

/// Floors of the shipped local profiles, by profile name.
fn profile_tier(name: &str) -> Option<&'static ModelTier> {
    match name {
        "local" => Some(&LOCAL_MODEL_TIERS[1]),
        "local35" => Some(&LOCAL_MODEL_TIERS[0]),
        _ => None,
    }
}

/// Largest local tier the machine can serve (GPU or CPU).
pub fn recommend_local_model(res: &Resources) -> Option<&'static ModelTier> {
    LOCAL_MODEL_TIERS
        .iter()
        .find(|t| res.vram_mb >= t.min_vram_mb || res.ram_mb >= t.min_ram_mb)
}

// ── Whisper model selection ────────────────────────────────────────────────

pub const WHISPER_AUTO: &str = "auto";
/// (min VRAM MB, model), largest first; 0 = any working CUDA device.
pub const WHISPER_GPU_TIERS: [(i64, &str); 3] =
    [(6000, "large-v3"), (3000, "medium.en"), (0, "small.en")];
/// No usable GPU: a light English model keeps CPU dictation realtime.
pub const WHISPER_CPU_MODEL: &str = "base.en";

/// Resolve a possibly-"auto" Whisper model: `(name, reason)`; reason is
/// None when `model` is already concrete.
pub fn select_whisper_model(model: &str, res: &Resources, cuda: bool) -> (String, Option<String>) {
    if model != WHISPER_AUTO {
        return (model.into(), None);
    }
    if !cuda {
        return (
            WHISPER_CPU_MODEL.into(),
            Some(format!(
                "model 'auto' -> '{WHISPER_CPU_MODEL}' (no GPU; CPU transcription)"
            )),
        );
    }
    for (min_vram, name) in WHISPER_GPU_TIERS {
        if res.vram_mb >= min_vram {
            let place = if res.vram_mb != 0 {
                format!("{} {} MB VRAM", res.gpu_name, res.vram_mb)
            } else {
                "GPU".into()
            };
            return (
                name.into(),
                Some(format!("model 'auto' -> '{name}' ({place})")),
            );
        }
    }
    (WHISPER_CPU_MODEL.into(), None)
}

// ── Contextual profiles ────────────────────────────────────────────────────

/// The fields of a contextual profile that decide where it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile {
    pub name: String,
    pub backend: String,
    pub base_url: String,
    pub model: String,
}

static PARAMS_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)([0-9]+(?:\.[0-9]+)?)\s*b\b").expect("static regex"));

/// (min VRAM, min RAM) guessed from a model id like "qwen-7b": ~0.9 GB VRAM
/// per billion params; unknown size counts as 8B.
pub fn estimate_local_floor(model: &str) -> (i64, i64) {
    let params = PARAMS_RE
        .captures(model)
        .ok()
        .flatten()
        .and_then(|c| c.get(1)?.as_str().parse::<f64>().ok())
        .unwrap_or(8.0);
    (
        (params * 900.0) as i64 + 1500,
        (params * 1100.0) as i64 + 2500,
    )
}

fn is_local_url(base_url: &str) -> bool {
    ["http://127.", "http://localhost", "http://[::1]"]
        .iter()
        .any(|p| base_url.starts_with(p))
}

/// Served off-machine: always runnable (needs network + a key instead).
pub fn is_cloud(p: &Profile) -> bool {
    p.backend == "anthropic" || !is_local_url(&p.base_url)
}

/// (min VRAM, min RAM) a profile needs; (0, 0) for cloud.
pub fn profile_floor(p: &Profile) -> (i64, i64) {
    if is_cloud(p) {
        return (0, 0);
    }
    match profile_tier(&p.name) {
        Some(t) => (t.min_vram_mb, t.min_ram_mb),
        None => estimate_local_floor(&p.model),
    }
}

/// Cloud always fits; local fits with the VRAM, or the RAM for CPU.
pub fn profile_fits(p: &Profile, res: &Resources) -> bool {
    if is_cloud(p) {
        return true;
    }
    let (vram, ram) = profile_floor(p);
    res.vram_mb >= vram || (ram > 0 && res.ram_mb >= ram)
}

fn swap_reason(old: &str, new: &str, res: &Resources, why: &str) -> String {
    let gpu = if res.has_gpu() {
        format!("{} {} MB VRAM", res.gpu_name, res.vram_mb)
    } else {
        "no GPU".into()
    };
    format!(
        "contextual profile '{old}' can't run on this machine ({gpu}, {} MB RAM); using '{new}' ({why})",
        res.ram_mb
    )
}

/// Choose a contextual profile: keep `current` if it fits; else the
/// largest local profile that fits; else the first cloud profile; else
/// keep `current`. `profiles` in config order. Reason is None when kept.
pub fn select_profile(
    current: &str,
    profiles: &[Profile],
    res: &Resources,
) -> (String, Option<String>) {
    if profiles
        .iter()
        .find(|p| p.name == current)
        .is_some_and(|p| profile_fits(p, res))
    {
        return (current.into(), None);
    }
    let mut local: Vec<&Profile> = profiles
        .iter()
        .filter(|p| !is_cloud(p) && profile_fits(p, res))
        .collect();
    // Stable, larger VRAM floor first (Python's sorted(reverse=True)).
    local.sort_by_key(|p| std::cmp::Reverse(profile_floor(p).0));
    if let Some(p) = local.first() {
        let why = "largest local model that fits";
        return (
            p.name.clone(),
            Some(swap_reason(current, &p.name, res, why)),
        );
    }
    if let Some(p) = profiles.iter().find(|p| is_cloud(p)) {
        let why = "no local model fits";
        return (
            p.name.clone(),
            Some(swap_reason(current, &p.name, res, why)),
        );
    }
    (current.into(), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn res(vram_mb: i64, ram_mb: i64) -> Resources {
        Resources {
            vram_mb,
            ram_mb,
            gpu_name: "G".into(),
        }
    }

    #[test]
    fn parsers() {
        assert_eq!(
            parse_nvidia("8192, A\n24564.9 , B \n x, C\nnan, D\ninf, E\n1\n"),
            (24564, "B".into())
        );
        assert_eq!(
            parse_rocm("card0,17163091968,0\nGPU,123\n"),
            (16368, "AMD GPU".into())
        );
        assert_eq!(parse_rocm("none\n"), (0, String::new()));
        assert_eq!(
            parse_meminfo("MemFree: 1 kB\nMemTotal:  16277372 kB\n"),
            15895
        );
        assert_eq!(parse_meminfo("MemTotal: x kB\n"), 0);
        assert_eq!(parse_meminfo("MemTotal:\n"), 0);
        assert_eq!(parse_meminfo("MemTotal: 1_024 kB"), 1);
    }

    #[test]
    fn probe_runs_and_times_out() {
        assert_eq!(run(&["sh", "-c", "echo hi"], 4.0).as_deref(), Some("hi\n"));
        assert_eq!(run(&["sh", "-c", "exit 3"], 4.0), None);
        assert_eq!(run(&["/nonexistent-probe"], 4.0), None);
        let t = Instant::now();
        assert_eq!(run(&["sleep", "5"], 0.2), None);
        assert!(t.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn floors_and_selection() {
        assert_eq!(estimate_local_floor("qwen-7B"), (7800, 10200));
        assert_eq!(estimate_local_floor("llama-1.5 b-x"), (2850, 4150));
        assert_eq!(estimate_local_floor("mystery"), (8700, 11300));
        assert_eq!(estimate_local_floor("12b5"), (8700, 11300));
        let p = |n: &str, url: &str, m: &str| Profile {
            name: n.into(),
            backend: "openai".into(),
            base_url: url.into(),
            model: m.into(),
        };
        let profiles = [
            p("local", "http://127.0.0.1:8080/v1", "q"),
            p("small", "http://localhost:1/v1", "x-3b"),
            p("groq", "https://api.groq.com/v1", "m"),
        ];
        assert_eq!(
            select_profile("local", &profiles, &res(24000, 32000)).0,
            "local"
        );
        assert_eq!(select_profile("local", &profiles, &res(0, 8000)).0, "small");
        assert_eq!(select_profile("local", &profiles, &res(0, 1000)).0, "groq");
        assert_eq!(recommend_local_model(&res(0, 7000)).unwrap().key, "4b");
    }
}
