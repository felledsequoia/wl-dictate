"""Bring in the binary's optional engine parts before an engine loads.

``ensure_cuda`` and ``ensure_whisper`` are called by the worker right before
it loads Parakeet or Whisper. Both are no-ops when running from source.
Downloads happen once, with a desktop notification at start and end and
progress lines in the worker log.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path

from . import addons
from .notify import notify

CUDA_PROVIDER = "libonnxruntime_providers_cuda.so"
_NVIDIA_GPUS = Path("/proc/driver/nvidia/gpus")
_LOG_EVERY = 0.10  # progress line per 10 % of a wheel

Log = Callable[[str], None]


def nvidia_gpu_present() -> bool:
    """An NVIDIA GPU with the kernel driver loaded (cheap, no subprocess)."""
    try:
        return any(_NVIDIA_GPUS.iterdir())
    except OSError:
        return False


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
    if not addons.frozen() or _importable("ctranslate2"):
        return
    site = _install(addons.WHISPER, "Whisper engine", log) / "site"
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
