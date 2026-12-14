//! `wldictate/hardware.py` bindings. Resources cross as
//! `(vram_mb, ram_mb, gpu_name)`, profiles as
//! `(name, backend, base_url, model)`.

use pyo3::prelude::*;
use wldictate_engines::hardware::{self as hw, Profile, Resources};

type ResT = (i64, i64, String);
type ProfileT = (String, String, String, String);
type TierT = (&'static str, &'static str, &'static str, i64, i64);

fn res(t: ResT) -> Resources {
    Resources {
        vram_mb: t.0,
        ram_mb: t.1,
        gpu_name: t.2,
    }
}

fn profile(t: ProfileT) -> Profile {
    Profile {
        name: t.0,
        backend: t.1,
        base_url: t.2,
        model: t.3,
    }
}

#[pyfunction]
fn hw_run(py: Python<'_>, cmd: Vec<String>, timeout_s: f64) -> Option<String> {
    let args: Vec<&str> = cmd.iter().map(String::as_str).collect();
    py.detach(|| hw::run(&args, timeout_s))
}

#[pyfunction]
fn hw_parse_nvidia(out: &str) -> (i64, String) {
    hw::parse_nvidia(out)
}

#[pyfunction]
fn hw_parse_rocm(out: &str) -> (i64, String) {
    hw::parse_rocm(out)
}

#[pyfunction]
fn hw_parse_meminfo(text: &str) -> i64 {
    hw::parse_meminfo(text)
}

/// `[(key, hf_spec, label, min_vram_mb, min_ram_mb)]`, largest first.
#[pyfunction]
fn hw_local_tiers() -> Vec<TierT> {
    hw::LOCAL_MODEL_TIERS
        .iter()
        .map(|t| (t.key, t.hf_spec, t.label, t.min_vram_mb, t.min_ram_mb))
        .collect()
}

#[pyfunction]
fn hw_whisper_tiers() -> Vec<(i64, &'static str)> {
    hw::WHISPER_GPU_TIERS.to_vec()
}

/// Index into `hw_local_tiers()` of the largest tier that fits.
#[pyfunction]
fn hw_recommend(r: ResT) -> Option<usize> {
    let pick = hw::recommend_local_model(&res(r))?;
    hw::LOCAL_MODEL_TIERS.iter().position(|t| t == pick)
}

#[pyfunction]
fn hw_select_whisper(model: &str, r: ResT, cuda: bool) -> (String, Option<String>) {
    hw::select_whisper_model(model, &res(r), cuda)
}

#[pyfunction]
fn hw_estimate_floor(model: &str) -> (i64, i64) {
    hw::estimate_local_floor(model)
}

#[pyfunction]
fn hw_is_cloud(p: ProfileT) -> bool {
    hw::is_cloud(&profile(p))
}

#[pyfunction]
fn hw_profile_floor(p: ProfileT) -> (i64, i64) {
    hw::profile_floor(&profile(p))
}

#[pyfunction]
fn hw_profile_fits(p: ProfileT, r: ResT) -> bool {
    hw::profile_fits(&profile(p), &res(r))
}

#[pyfunction]
fn hw_select_profile(current: &str, profiles: Vec<ProfileT>, r: ResT) -> (String, Option<String>) {
    let list: Vec<Profile> = profiles.into_iter().map(profile).collect();
    hw::select_profile(current, &list, &res(r))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("HW_WHISPER_AUTO", hw::WHISPER_AUTO)?;
    m.add("HW_WHISPER_CPU_MODEL", hw::WHISPER_CPU_MODEL)?;
    m.add("HW_PROBE_TIMEOUT_S", hw::PROBE_TIMEOUT_S)?;
    m.add_function(wrap_pyfunction!(hw_run, m)?)?;
    m.add_function(wrap_pyfunction!(hw_parse_nvidia, m)?)?;
    m.add_function(wrap_pyfunction!(hw_parse_rocm, m)?)?;
    m.add_function(wrap_pyfunction!(hw_parse_meminfo, m)?)?;
    m.add_function(wrap_pyfunction!(hw_local_tiers, m)?)?;
    m.add_function(wrap_pyfunction!(hw_whisper_tiers, m)?)?;
    m.add_function(wrap_pyfunction!(hw_recommend, m)?)?;
    m.add_function(wrap_pyfunction!(hw_select_whisper, m)?)?;
    m.add_function(wrap_pyfunction!(hw_estimate_floor, m)?)?;
    m.add_function(wrap_pyfunction!(hw_is_cloud, m)?)?;
    m.add_function(wrap_pyfunction!(hw_profile_floor, m)?)?;
    m.add_function(wrap_pyfunction!(hw_profile_fits, m)?)?;
    m.add_function(wrap_pyfunction!(hw_select_profile, m)?)?;
    Ok(())
}
