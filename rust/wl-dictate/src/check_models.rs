//! `--check-models` (`wldictate/hardware.py` `main` and `_report`): the
//! hardware report, `--pick-model` and `--json`, with argparse's usage
//! errors.

use std::path::Path;
use std::process::ExitCode;

use wldictate_core::config::raw::Raw;
use wldictate_core::pyjson::{dumps_obj, dumps_str};
use wldictate_engines::addon_setup::{
    NVIDIA_GPUS, amd_gpu_present, nvidia_gpu_present, parakeet_backend, vulkan_loader_present,
};
use wldictate_engines::gpus::{DRM, Gpu, NVIDIA_INFO, find, list_gpus};
use wldictate_engines::hardware::{
    LOCAL_MODEL_TIERS, Profile, Resources, WHISPER_AUTO, is_cloud, probe, profile_fits,
    recommend_local_model, select_profile, select_whisper_model,
};
use wldictate_io::config_file::{legacy_paths, load};

use crate::cfg::{map_at, str_at};

const PROG: &str = "wldictate.hardware";
const USAGE: &str = "usage: wldictate.hardware [-h] [--pick-model | --json]";
/// argparse's help at 80 columns (what a pipe or a key bind gets).
const HELP: &str = "usage: wldictate.hardware [-h] [--pick-model | --json]

options:
  -h, --help    show this help message and exit
  --pick-model  print the -hf spec of the largest local model that fits (for
                the launch script); prints nothing and exits 1 if none fits
  --json        emit detected resources as JSON";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Mode {
    Report,
    Pick,
    Json,
    Help,
}

/// argparse: the long option `arg` abbreviates (`--js` → `--json`).
fn long_option(arg: &str) -> Option<&'static str> {
    if arg.len() < 3 || !arg.starts_with("--") {
        return None;
    }
    let hits: Vec<_> = ["--help", "--pick-model", "--json"]
        .into_iter()
        .filter(|o| o.starts_with(arg))
        .collect();
    (hits.len() == 1).then(|| hits[0])
}

/// argparse's result: the mode, or the usage error text.
fn parse(args: &[String]) -> Result<Mode, String> {
    let mut mode = Mode::Report;
    let mut unknown: Vec<&str> = vec![];
    let mut rest = false;
    for arg in args {
        if rest || arg == "--" {
            rest = true;
            unknown.push(arg);
            continue;
        }
        if let Some((name, value)) = arg.split_once('=')
            && let Some(opt) = long_option(name)
        {
            if opt == "--help" {
                return Ok(Mode::Help);
            }
            return Err(format!(
                "argument {opt}: ignored explicit argument {}",
                py_repr_q(value)
            ));
        }
        let opt = if arg == "-h" {
            Some("--help")
        } else {
            long_option(arg)
        };
        let next = match opt {
            Some("--help") => return Ok(Mode::Help),
            Some("--pick-model") => Mode::Pick,
            Some("--json") => Mode::Json,
            _ => {
                unknown.push(arg);
                continue;
            }
        };
        if mode != Mode::Report && mode != next {
            let (a, b) = (flag(next), flag(mode));
            return Err(format!("argument {a}: not allowed with argument {b}"));
        }
        mode = next;
    }
    if unknown.is_empty() {
        Ok(mode)
    } else {
        Err(format!("unrecognized arguments: {}", unknown.join(" ")))
    }
}

fn py_repr_q(s: &str) -> String {
    wldictate_core::pycompat::py_repr(s)
}

fn flag(m: Mode) -> &'static str {
    if m == Mode::Pick {
        "--pick-model"
    } else {
        "--json"
    }
}

pub fn main(args: &[String]) -> ExitCode {
    let mode = match parse(args) {
        Ok(m) => m,
        Err(msg) => {
            eprintln!("{USAGE}\n{PROG}: error: {msg}");
            return ExitCode::from(2);
        }
    };
    if mode == Mode::Help {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    }
    let res = probe();
    match mode {
        Mode::Pick => match recommend_local_model(&res) {
            Some(tier) => println!("{}", tier.hf_spec),
            None => return ExitCode::FAILURE,
        },
        Mode::Json => println!("{}", json(&res)),
        _ => println!("{}", report(&res)),
    }
    ExitCode::SUCCESS
}

fn json(res: &Resources) -> String {
    let b = |v: bool| if v { "true" } else { "false" }.to_owned();
    dumps_obj(&[
        ("vram_mb", res.vram_mb.to_string()),
        ("ram_mb", res.ram_mb.to_string()),
        ("gpu_name", dumps_str(&res.gpu_name)),
        ("has_gpu", b(res.has_gpu())),
    ])
}

/// `hardware.cuda_available()` without CTranslate2 (the Rust program has
/// no Whisper add-on): an NVIDIA driver is the signal.
pub(crate) fn cuda_available() -> bool {
    nvidia_gpu_present(Path::new(NVIDIA_GPUS))
}

fn hardware_lines(res: &Resources, cuda: bool) -> Vec<String> {
    let mut lines = vec!["Hardware:".to_owned()];
    if res.has_gpu() {
        lines.push(format!(
            "  GPU : {} ({} MB VRAM)",
            res.gpu_name, res.vram_mb
        ));
    } else {
        lines.push("  GPU : none detected".into());
    }
    lines.push(format!("  RAM : {} MB", res.ram_mb));
    let state = if cuda { "available" } else { "not available" };
    lines.push(format!("  CUDA: {state}"));
    lines
}

fn backend_lines(device: &str, gpu: Option<&Gpu>) -> Vec<String> {
    let vendor = gpu.map_or("", |g| g.vendor.as_str());
    let probe_amd = || Ok::<_, ()>(amd_gpu_present(Path::new(DRM)).unwrap_or(false));
    let backend = parakeet_backend(
        device,
        vendor,
        || Ok(cuda_available()),
        probe_amd,
        || Ok(vulkan_loader_present()),
    )
    .unwrap_or("cpu");
    let label = match backend {
        "cuda" => "ONNX Runtime + CUDA",
        "vulkan" => "parakeet.cpp + Vulkan",
        _ => "CPU",
    };
    let chosen = gpu.map_or_else(|| "automatic".to_owned(), Gpu::label);
    vec![
        format!("GPU: {chosen}"),
        format!("Parakeet backend (device '{device}') -> {label}"),
    ]
}

fn tier_lines(res: &Resources) -> Vec<String> {
    let mut lines = vec!["Local LLM (contextual) tiers:".to_owned()];
    for t in LOCAL_MODEL_TIERS {
        let verdict = if res.vram_mb >= t.min_vram_mb {
            "OK (GPU)"
        } else if res.ram_mb >= t.min_ram_mb {
            "OK (CPU, slow)"
        } else {
            "NO"
        };
        lines.push(format!(
            "  {:<5} {:<18} needs {} MB VRAM / {} MB RAM  -> {verdict}",
            t.key, t.label, t.min_vram_mb, t.min_ram_mb
        ));
    }
    lines
}

pub(crate) fn profiles(cfg: &wldictate_core::config::raw::Map) -> Vec<Profile> {
    map_at(cfg, &["contextual", "profiles"])
        .iter()
        .map(|(k, v)| {
            let field = |f: &str| match v {
                Raw::Map(m) => str_at(m, &[f]).to_owned(),
                _ => String::new(),
            };
            Profile {
                name: k.text.clone(),
                backend: field("backend"),
                base_url: field("base_url"),
                model: field("model"),
            }
        })
        .collect()
}

fn profile_lines(current: &str, profiles: &[Profile], res: &Resources) -> Vec<String> {
    let mut lines = vec![String::new(), "Contextual profiles:".to_owned()];
    for p in profiles {
        let kind = if is_cloud(p) { "cloud" } else { "local" };
        let verdict = if profile_fits(p, res) { "OK" } else { "NO" };
        let marker = if p.name == current { " *" } else { "  " };
        lines.push(format!(
            " {marker}{:<12} {kind:<6} {:<28} -> {verdict}",
            p.name, p.model
        ));
    }
    let (chosen, reason) = select_profile(current, profiles, res);
    lines.push(String::new());
    lines.push(match reason {
        Some(r) => format!("Auto-select -> '{chosen}': {r}"),
        None => format!("Auto-select -> '{chosen}' (configured profile fits)"),
    });
    lines
}

/// `_report(app.contextual, res, app)`.
fn report(res: &Resources) -> String {
    let cfg = load(&legacy_paths()).config;
    let cuda = cuda_available();
    let mut lines = hardware_lines(res, cuda);
    let pci = str_at(&cfg, &["gpu"]).to_lowercase();
    let gpus = list_gpus(Path::new(DRM), Path::new(NVIDIA_INFO));
    let gpu = if pci.is_empty() {
        None
    } else {
        find(&pci, &gpus)
    };
    lines.extend(backend_lines(str_at(&cfg, &["device"]), gpu));
    lines.push(String::new());
    let (wm, _) = select_whisper_model(WHISPER_AUTO, res, cuda);
    lines.push(format!("Transcription (Whisper) model 'auto' -> {wm}"));
    lines.push(String::new());
    lines.extend(tier_lines(res));
    let current = str_at(&cfg, &["contextual", "profile"]);
    lines.extend(profile_lines(current, &profiles(&cfg), res));
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(a: &[&str]) -> Result<Mode, String> {
        parse(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>())
    }

    #[test]
    fn argparse_like() {
        assert_eq!(p(&[]), Ok(Mode::Report));
        assert_eq!(p(&["--js"]), Ok(Mode::Json));
        assert_eq!(p(&["--pick"]), Ok(Mode::Pick));
        assert_eq!(p(&["--bogus", "-h"]), Ok(Mode::Help));
        assert_eq!(
            p(&["--json", "--pick-model"]),
            Err("argument --pick-model: not allowed with argument --json".into())
        );
        assert_eq!(
            p(&["--", "--json"]),
            Err("unrecognized arguments: -- --json".into())
        );
        assert_eq!(
            p(&["--json=1"]),
            Err("argument --json: ignored explicit argument '1'".into())
        );
    }
}
