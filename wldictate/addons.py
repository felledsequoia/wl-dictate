"""Optional engine parts downloaded on first use.

The single-file binary leaves out the heavy parts so it stays small:

- ``cuda``: ONNX Runtime's CUDA provider (~280 MB), only useful with an
  NVIDIA GPU. Without it Parakeet runs on the CPU.
- ``whisper``: faster-whisper + CTranslate2 + tokenizers, only needed when
  the Whisper engine is chosen (Parakeet is the default).
- ``vulkan``: parakeet.cpp's Vulkan library, plus a GGUF Parakeet model
  (``gguf-*``), for GPUs without CUDA (AMD). Needed from source too: the
  venv has no parakeet.cpp.

Each part is pinned (PyPI wheels at the uv.lock versions, the parakeet.cpp
release tarball, a Hugging Face file at a fixed revision), checked against
sha256 before anything is unpacked, and installed once under
``$XDG_DATA_HOME/wl-dictate/addons/<name>-<version>/``. Install is atomic: a
temp dir is renamed into place only after every check passed. A download is
a wheel (zip), a ``.tar.gz``, or a plain file kept as-is.

Download (resumed with an HTTP Range request after a dropped connection),
sha256 checks and unpacking run in Rust (``wldictate-engines::addons``),
which also holds the pin table.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from wldictate_native import (
    NativeAddOnError,
    addons_gguf,
    addons_install,
    addons_pinned,
    addons_root,
)

#: Seconds per socket operation (connect / each read), not for the whole file.
NET_TIMEOUT_S = 10
DOWNLOAD_ATTEMPTS = 3
_MARKER = "INSTALLED"

Progress = Callable[[str, int, int], None]  # (wheel name, bytes done, total)


@dataclass(frozen=True)
class Wheel:
    """One pinned download (a wheel, a tarball or a plain file)."""

    url: str
    sha256: str
    size: int

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[1]


@dataclass(frozen=True)
class AddOn:
    name: str
    version: str
    wheels: tuple[Wheel, ...]
    #: Archive member -> sha256 to extract (flat, into the add-on dir).
    #: Empty: unpack each wheel whole into ``site/`` (importable packages);
    #: a download that is no archive is kept as-is.
    members: tuple[tuple[str, str], ...] = ()

    @property
    def download_mb(self) -> int:
        return round(sum(w.size for w in self.wheels) / 1e6)


class AddOnError(RuntimeError):
    """Download, checksum or unpack failure. The caller falls back."""


def _from_native(t: tuple) -> AddOn:
    name, version, pins, members = t
    return AddOn(
        name, version, tuple(Wheel(*p) for p in pins), tuple(map(tuple, members))
    )


def _to_native(addon: AddOn) -> tuple:
    pins = [(w.url, w.sha256, w.size) for w in addon.wheels]
    return (addon.name, addon.version, pins, [tuple(m) for m in addon.members])


_PINNED = {key: _from_native(t) for key, t in addons_pinned()}
#: ONNX Runtime's CUDA provider (~250 MB), only useful with an NVIDIA GPU.
CUDA = _PINNED["cuda"]
#: faster-whisper + CTranslate2 + tokenizers (Whisper engine only).
WHISPER = _PINNED["whisper"]
#: parakeet.cpp's Vulkan library, for GPUs without CUDA (AMD).
VULKAN = _PINNED["vulkan"]
#: Hands-free wake word engine: sherpa-onnx (with its own ONNX Runtime) and
#: sentencepiece. Only needed when hands-free is turned on (off by default).
HANDSFREE = _PINNED["handsfree"]


def gguf_model(model_name: str, precision: str) -> AddOn:
    """The GGUF add-on for an onnx-asr Parakeet model name and precision."""
    try:
        return _from_native(addons_gguf(model_name, precision))
    except NativeAddOnError as e:
        raise AddOnError(*e.args) from None


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def root() -> Path:
    return Path(addons_root())


def addon_dir(addon: AddOn) -> Path:
    return root() / f"{addon.name}-{addon.version}"


def installed(addon: AddOn) -> bool:
    return (addon_dir(addon) / _MARKER).is_file()


def install(addon: AddOn, progress: Progress | None = None) -> Path:
    """Download, verify and unpack ``addon`` (no-op when present)."""
    try:
        # time.sleep looked up per call: tests stub it.
        return Path(
            addons_install(_to_native(addon), progress, lambda s: time.sleep(s))
        )
    except NativeAddOnError as e:
        raise AddOnError(*e.args) from None
