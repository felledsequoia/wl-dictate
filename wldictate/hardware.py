"""Hardware capability detection and contextual-model selection.

The contextual-dictation transform runs an LLM. The default ``local`` profile
serves Qwen3.5-9B via ``scripts/llama-contextual.sh``; great on a desktop GPU,
but a laptop with 8 GB RAM and no discrete GPU can't run it and the transform
either fails to connect or thrashes.

This module probes the machine (GPU VRAM via ``nvidia-smi``/``rocm-smi``, then
system RAM via ``/proc/meminfo``) and answers two questions:

- **Which local GGUF should the server load?** ``recommend_local_model`` picks
  the largest tier that fits; used by the launch script (``--pick-model``).
- **Which contextual profile should the app use?** ``autoselect_profile``
  keeps the configured profile if the hardware can run it, otherwise falls back
  down the local tiers and finally to a cloud profile.

Detection is best-effort and never raises: a missing ``nvidia-smi`` just means
"no GPU detected" (VRAM 0), and selection falls back to CPU-RAM checks. Results
are cached for the process; probing shells out and the answer can't change
mid-run.

Probing, parsing, the tier tables and every selection rule run in Rust
(``wldictate-engines::hardware``); this module keeps the dataclasses, the
process cache, the CUDA check, ``cfg`` mutation and the report/CLI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from wldictate_native import (
    HW_PROBE_TIMEOUT_S,
    HW_WHISPER_AUTO,
    HW_WHISPER_CPU_MODEL,
    hw_estimate_floor,
    hw_is_cloud,
    hw_local_tiers,
    hw_parse_meminfo,
    hw_parse_nvidia,
    hw_parse_rocm,
    hw_profile_fits,
    hw_profile_floor,
    hw_recommend,
    hw_run,
    hw_select_profile,
    hw_select_whisper,
    hw_whisper_tiers,
)

# ── Detection ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SystemResources:
    """What the machine can offer an inference server."""

    vram_mb: int  # largest single-GPU VRAM in MB (0 = no GPU detected)
    ram_mb: int  # total system RAM in MB
    gpu_name: str  # e.g. "NVIDIA GeForce RTX 4090"; "" when no GPU

    @property
    def has_gpu(self) -> bool:
        return self.vram_mb > 0


def _res(res: SystemResources) -> tuple[int, int, str]:
    return (res.vram_mb, res.ram_mb, res.gpu_name)


def _run(cmd: list[str], timeout: float = HW_PROBE_TIMEOUT_S) -> str | None:
    """Run a probe command, returning stdout or None on any failure."""
    return hw_run(cmd, timeout)


def _detect_nvidia() -> tuple[int, str]:
    """(VRAM MB, name) of the largest NVIDIA GPU, or (0, "")."""
    out = _run(
        [
            "nvidia-smi",
            "--query-gpu=memory.total,name",
            "--format=csv,noheader,nounits",
        ]
    )
    return hw_parse_nvidia(out) if out else (0, "")


def _detect_amd() -> tuple[int, str]:
    """(VRAM MB, name) of the largest AMD GPU via rocm-smi, or (0, "")."""
    out = _run(["rocm-smi", "--showmeminfo", "vram", "--csv"])
    return hw_parse_rocm(out) if out else (0, "")


def _detect_ram_mb() -> int:
    """Total system RAM in MB from /proc/meminfo (0 if unavailable)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            return hw_parse_meminfo(f.read())
    except (OSError, ValueError):
        return 0


def probe_resources() -> SystemResources:
    """Detect GPU VRAM + system RAM (uncached; prefer ``detect_resources``)."""
    vram_mb, gpu_name = _detect_nvidia()
    if vram_mb == 0:
        vram_mb, gpu_name = _detect_amd()
    return SystemResources(
        vram_mb=vram_mb,
        ram_mb=_detect_ram_mb(),
        gpu_name=gpu_name,
    )


_cache: SystemResources | None = None


def detect_resources(*, refresh: bool = False) -> SystemResources:
    """Process-cached hardware probe. Hardware can't change mid-run, and each
    probe shells out, so we detect once."""
    global _cache
    if _cache is None or refresh:
        _cache = probe_resources()
    return _cache


# ── Model tiers ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ModelTier:
    """A local GGUF the launcher can serve, with its resource floor.

    ``min_vram_mb`` runs the model fully on the GPU (weights + q8 KV cache at
    the profile's context). ``min_ram_mb`` is the (higher) floor to run it on
    CPU; much slower, but the only option on a laptop with no discrete GPU.
    """

    key: str  # short id, e.g. "9b"
    hf_spec: str  # llama.cpp -hf spec (repo:quant)
    label: str  # human name for reports
    min_vram_mb: int
    min_ram_mb: int


#: Local tiers, largest first (the first that fits wins).
LOCAL_MODEL_TIERS: tuple[ModelTier, ...] = tuple(
    ModelTier(*t) for t in hw_local_tiers()
)

# ── Whisper (transcription) model selection ──────────────────────────────────

WHISPER_AUTO = HW_WHISPER_AUTO
#: GPU tiers for the transcription model, largest first: (min VRAM MB, name).
WHISPER_GPU_TIERS: tuple[tuple[int, str], ...] = tuple(hw_whisper_tiers())
#: No usable GPU -> transcribe on CPU.
WHISPER_CPU_MODEL = HW_WHISPER_CPU_MODEL


def cuda_available() -> bool:
    """Whether CTranslate2 (faster-whisper's backend) can actually use a GPU.

    Mirrors ``FasterWhisperTranscriber._cuda_available``; VRAM alone isn't
    enough (the driver can be present without a usable CUDA runtime), so the
    Whisper picker gates the GPU tiers on this, not just ``res.vram_mb``.
    """
    try:
        from ctranslate2 import get_cuda_device_count
    except ImportError:
        # Binary without the Whisper add-on: CTranslate2 arrives later, on
        # first Whisper use. An NVIDIA driver is the best signal until then.
        from .addon_setup import nvidia_gpu_present

        return nvidia_gpu_present()
    try:
        return get_cuda_device_count() > 0
    except Exception:
        return False


def select_whisper_model(
    model: str, res: SystemResources, *, cuda: bool
) -> tuple[str, str | None]:
    """Resolve a possibly-``"auto"`` Whisper model to a concrete name:
    ``(name, reason)``, reason None when ``model`` is already concrete."""
    return hw_select_whisper(model, _res(res), cuda)


def resolve_whisper_model(model: str) -> tuple[str, str | None]:
    """``select_whisper_model`` with hardware + CUDA detected for you."""
    return select_whisper_model(model, detect_resources(), cuda=cuda_available())


def _estimate_local_floor(model: str) -> tuple[int, int]:
    """(min_vram_mb, min_ram_mb) guessed from a model id like 'qwen-7b'."""
    return hw_estimate_floor(model)


def _profile(name: str, profile) -> tuple[str, str, str, str]:
    return (name, profile.backend, profile.base_url, profile.model)


def is_cloud_profile(profile) -> bool:
    """A profile served off-machine; always 'runnable' regardless of hardware
    (it needs network + a key instead, validated elsewhere)."""
    return hw_is_cloud(("", profile.backend, profile.base_url, ""))


def profile_floor(name: str, profile) -> tuple[int, int]:
    """(min_vram_mb, min_ram_mb) a local profile needs. (0, 0) for cloud."""
    return hw_profile_floor(_profile(name, profile))


def profile_fits(name: str, profile, res: SystemResources) -> bool:
    """Can this machine run ``profile``? Cloud profiles always fit; a local
    profile fits if the GPU has the VRAM, or there's enough RAM for CPU."""
    return hw_profile_fits(_profile(name, profile), _res(res))


def recommend_local_model(res: SystemResources) -> ModelTier | None:
    """Largest local tier the machine can serve (GPU or CPU), or None."""
    i = hw_recommend(_res(res))
    return None if i is None else LOCAL_MODEL_TIERS[i]


# ── Profile auto-selection ────────────────────────────────────────────────────

_AUTOSELECT_ENV = "WL_DICTATE_NO_AUTOSELECT"


def select_profile(cfg, res: SystemResources) -> tuple[str, str | None]:
    """Choose a contextual profile for ``res``: ``(name, reason)``, reason
    None when the configured profile is kept. Keep it if it fits; else the
    largest local profile that fits; else a cloud profile; else keep it."""
    profiles = [_profile(n, p) for n, p in cfg.profiles.items()]
    return hw_select_profile(cfg.profile, profiles, _res(res))


def autoselect_profile(cfg, *, res: SystemResources | None = None) -> list[str]:
    """Mutate ``cfg.profile`` to a runnable choice; return log messages.

    No-op (empty list) when auto-select is disabled via ``cfg.auto_select`` or
    the ``WL_DICTATE_NO_AUTOSELECT`` env var, or when the configured profile
    already fits.
    """
    if not getattr(cfg, "auto_select", True):
        return []
    if os.environ.get(_AUTOSELECT_ENV) == "1":
        return []
    if res is None:
        res = detect_resources()
    chosen, reason = select_profile(cfg, res)
    if reason is None:
        return []
    cfg.profile = chosen
    return [reason]


# ── Reporting / CLI ───────────────────────────────────────────────────────────


def _report(cfg, res: SystemResources, app=None) -> str:
    """``cfg``: the contextual config (or None); ``app``: the whole Config,
    for the speech-model device and GPU choice (or None: defaults)."""
    lines = ["Hardware:"]
    if res.has_gpu:
        lines.append(f"  GPU : {res.gpu_name} ({res.vram_mb} MB VRAM)")
    else:
        lines.append("  GPU : none detected")
    lines.append(f"  RAM : {res.ram_mb} MB")
    cuda = cuda_available()
    lines.append(f"  CUDA: {'available' if cuda else 'not available'}")
    from .addon_setup import parakeet_backend

    from .gpus import find

    device = app.device if app is not None else "auto"
    gpu = find(app.gpu) if app is not None and app.gpu else None
    backend = parakeet_backend(device, gpu.vendor if gpu else "")
    lines.append(f"GPU: {gpu.label if gpu else 'automatic'}")
    label = {"cuda": "ONNX Runtime + CUDA", "vulkan": "parakeet.cpp + Vulkan"}
    lines.append(f"Parakeet backend (device '{device}') -> {label.get(backend, 'CPU')}")
    lines.append("")
    wm, _ = select_whisper_model(WHISPER_AUTO, res, cuda=cuda)
    lines.append(f"Transcription (Whisper) model 'auto' -> {wm}")
    lines.append("")
    lines.append("Local LLM (contextual) tiers:")
    for tier in LOCAL_MODEL_TIERS:
        gpu_ok = res.vram_mb >= tier.min_vram_mb
        cpu_ok = res.ram_mb >= tier.min_ram_mb
        if gpu_ok:
            verdict = "OK (GPU)"
        elif cpu_ok:
            verdict = "OK (CPU, slow)"
        else:
            verdict = "NO"
        lines.append(
            f"  {tier.key:<5} {tier.label:<18} "
            f"needs {tier.min_vram_mb} MB VRAM / {tier.min_ram_mb} MB RAM  -> {verdict}"
        )
    if cfg is not None:
        lines.append("")
        lines.append("Contextual profiles:")
        for name, p in cfg.profiles.items():
            kind = "cloud" if is_cloud_profile(p) else "local"
            verdict = "OK" if profile_fits(name, p, res) else "NO"
            marker = " *" if name == cfg.profile else "  "
            lines.append(f" {marker}{name:<12} {kind:<6} {p.model:<28} -> {verdict}")
        chosen, reason = select_profile(cfg, res)
        lines.append("")
        if reason:
            lines.append(f"Auto-select -> '{chosen}': {reason}")
        else:
            lines.append(f"Auto-select -> '{chosen}' (configured profile fits)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """`python -m wldictate.hardware [--pick-model|--json|--check-models]`."""
    import argparse
    import json

    parser = argparse.ArgumentParser(prog="wldictate.hardware")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--pick-model",
        action="store_true",
        help="print the -hf spec of the largest local model that fits (for the "
        "launch script); prints nothing and exits 1 if none fits",
    )
    group.add_argument(
        "--json", action="store_true", help="emit detected resources as JSON"
    )
    args = parser.parse_args(argv)

    res = detect_resources()

    if args.pick_model:
        tier = recommend_local_model(res)
        if tier is None:
            return 1
        print(tier.hf_spec)
        return 0

    if args.json:
        print(
            json.dumps(
                {
                    "vram_mb": res.vram_mb,
                    "ram_mb": res.ram_mb,
                    "gpu_name": res.gpu_name,
                    "has_gpu": res.has_gpu,
                }
            )
        )
        return 0

    # Default: the human report (also what `wl-dictate --check-models` prints).
    try:
        from .config import Config

        app = Config.load()
    except Exception:
        app = None
    print(_report(app.contextual if app is not None else None, res, app))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
