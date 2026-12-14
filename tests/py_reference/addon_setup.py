"""Pick the Parakeet backend and bring in its optional parts before load.

``parakeet_backend`` maps the ``device`` setting to a backend: NVIDIA ->
ONNX Runtime + CUDA, AMD -> parakeet.cpp + Vulkan, otherwise the CPU.
``ensure_cuda``, ``ensure_whisper``, ``ensure_handsfree`` and
``ensure_vulkan`` are called by the worker right before it loads an engine.
All but ``ensure_vulkan`` are no-ops when running from source; ``ensure_vulkan`` is not (the venv has no
parakeet.cpp). Downloads happen once, with a desktop notification at start
and end and progress lines in the worker log.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from wldictate import addons, gpus
from wldictate.notify import notify

CUDA_PROVIDER = "libonnxruntime_providers_cuda.so"
_NVIDIA_GPUS = Path("/proc/driver/nvidia/gpus")
_DRM = Path("/sys/class/drm")
_AMD_VENDOR = "0x1002"
_VULKAN_LOADER = "libvulkan.so.1"
_LOG_EVERY = 0.10  # progress line per 10 % of a wheel

Log = Callable[[str], None]


def nvidia_gpu_present() -> bool:
    """An NVIDIA GPU with the kernel driver loaded (cheap, no subprocess)."""
    try:
        return any(_NVIDIA_GPUS.iterdir())
    except OSError:
        return False


def amd_gpu_present() -> bool:
    """An AMD GPU with a DRM driver bound (from sysfs, no subprocess)."""
    try:
        cards = list(_DRM.glob("card[0-9]*/device/vendor"))
    except OSError:
        return False
    for vendor in cards:
        try:
            if vendor.read_text().strip() == _AMD_VENDOR:
                return True
        except OSError:
            continue
    return False


def vulkan_loader_present() -> bool:
    try:
        ctypes.CDLL(_VULKAN_LOADER)
    except OSError:
        return False
    return True


def parakeet_backend(device: str, gpu_vendor: str = "") -> str:
    """``cuda`` / ``vulkan`` / ``cpu`` for the ``device`` setting.

    auto: CUDA on NVIDIA (fastest measured), Vulkan on AMD when the Vulkan
    loader is installed, else the CPU. With a chosen GPU (``gpu_vendor``,
    a PCI vendor id) auto follows that card. Intel GPUs are not picked
    automatically (not measured); ``device: vulkan`` forces Vulkan anywhere.
    """
    if device in ("cuda", "vulkan", "cpu"):
        return device
    if gpu_vendor == gpus.NVIDIA:
        return "cuda"
    if gpu_vendor == gpus.AMD:
        return "vulkan" if vulkan_loader_present() else "cpu"
    if nvidia_gpu_present():
        return "cuda"
    if amd_gpu_present() and vulkan_loader_present():
        return "vulkan"
    return "cpu"


def ensure_vulkan(model_name: str, precision: str, log: Log) -> tuple[Path, Path]:
    """(libparakeet.so, GGUF model) for parakeet.cpp + Vulkan.

    Raises :class:`addons.AddOnError` (or OSError) when either part cannot
    be installed; the caller falls back to ONNX Runtime on the CPU.
    """
    if not vulkan_loader_present():
        raise addons.AddOnError(
            f"{_VULKAN_LOADER} not found: install the Vulkan loader"
        )
    model = addons.gguf_model(model_name, precision)
    lib = _install(addons.VULKAN, "Vulkan engine", log) / "libparakeet.so"
    gguf = _install(model, f"Vulkan {precision} model", log) / model.wheels[0].filename
    return lib, gguf


def ensure_cuda(log: Log) -> bool:
    """Make ONNX Runtime's CUDA provider loadable. True if it is in place.

    Frozen binary on an NVIDIA machine: install the add-on if needed and
    link the provider into ONNX Runtime's own folder (it loads providers
    from there). Any failure is logged and Parakeet runs on the CPU.
    """
    if not addons.frozen():
        return True
    import onnxruntime

    target = Path(onnxruntime.__file__).parent / "capi" / CUDA_PROVIDER
    if target.exists():
        return True
    if not nvidia_gpu_present():
        return False
    try:
        src = _install(addons.CUDA, "GPU add-on", log) / CUDA_PROVIDER
        _link(src, target)
    except (addons.AddOnError, OSError) as e:
        log(f"GPU add-on unavailable, using the CPU: {e}")
        notify("GPU add-on could not be installed. Dictation uses the CPU.")
        return False
    return True


def ensure_whisper(log: Log) -> None:
    """Make ``faster_whisper`` importable. Raises if it cannot be."""
    _ensure_site(addons.WHISPER, "Whisper engine", "ctranslate2", log)


def ensure_handsfree(log: Log) -> None:
    """Make ``sherpa_onnx`` and ``sentencepiece`` importable. Raises if not."""
    _ensure_site(addons.HANDSFREE, "wake word engine", "sherpa_onnx", log)


def _ensure_site(addon: addons.AddOn, label: str, module: str, log: Log) -> None:
    if not addons.frozen() or _importable(module):
        return
    site = _install(addon, label, log) / "site"
    if str(site) not in sys.path:
        sys.path.insert(0, str(site))
    importlib.invalidate_caches()


def _install(addon: addons.AddOn, label: str, log: Log) -> Path:
    if addons.installed(addon):
        return addons.addon_dir(addon)
    notify(f"Downloading the {label} ({addon.download_mb} MB). This happens once.")
    log(f"downloading {label} ({addon.download_mb} MB) to {addons.root()}")
    path = addons.install(addon, _progress_logger(log))
    log(f"{label} installed")
    notify(f"{label} installed.")
    return path


def _progress_logger(log: Log) -> addons.Progress:
    marks: dict[str, float] = {}

    def progress(name: str, done: int, total: int) -> None:
        frac = done / total if total else 0.0
        if frac - marks.get(name, 0.0) >= _LOG_EVERY or done == total:
            marks[name] = frac
            log(f"  {name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB")

    return progress


def _link(src: Path, target: Path) -> None:
    """Symlink (copy if links are refused) ``src`` to ``target``."""
    try:
        os.symlink(src, target)
    except OSError:
        shutil.copy2(src, target)


def _importable(module: str) -> bool:
    return importlib.util.find_spec(module) is not None
