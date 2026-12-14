"""REFERENCE ONLY: wldictate/addons.py before the Rust port (3546d8b).

Optional engine parts downloaded on first use.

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
"""

from __future__ import annotations

import hashlib
import os
import random
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

_PYPI = "https://files.pythonhosted.org/packages"
#: Seconds per socket operation (connect / each read), not for the whole file.
NET_TIMEOUT_S = 10
DOWNLOAD_ATTEMPTS = 3
_CHUNK = 1 << 20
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


CUDA = AddOn(
    name="cuda",
    version="ort-1.32.0",
    wheels=(
        Wheel(
            f"{_PYPI}/3f/dd/96aa2326c63667e65282733ce6fa1206389f9f62a62d19187ffb4523b311/"
            "onnxruntime_gpu-1.32.0-cp314-cp314-manylinux_2_28_x86_64.whl",
            "98a4ec16dd3c39cff09f1fcbc11fe7cd8074d9953ee6ca3827d5c2847c2a92db",
            251385394,
        ),
    ),
    members=(
        (
            "onnxruntime/capi/libonnxruntime_providers_cuda.so",
            "3f243f06b8309433f28d024f6cfb2bb9af5c78a72c8186f73ae137798a513bf4",
        ),
    ),
)

WHISPER = AddOn(
    name="whisper",
    version="fw-1.2.1",
    wheels=(
        Wheel(
            f"{_PYPI}/05/99/49ee85903dee060d9f08297b4a342e5e0bcfca2f027a07b4ee0a38ab13f9/"
            "faster_whisper-1.2.1-py3-none-any.whl",
            "79a66ad50688c0b794dd501dc340a736992a6342f7f95e5811be60b5224a26a7",
            1118909,
        ),
        Wheel(
            f"{_PYPI}/ee/d0/9816494d5ff0745bdf9abe5af04e57a103a416444e604cbe83a6eb0aed7b/"
            "ctranslate2-4.8.1-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "e3e3aef4670a6c8dcea367401675f82b49b02c18f5837221bcd7cca90b1707a8",
            39494736,
        ),
        Wheel(
            f"{_PYPI}/0d/d5/1353e5f677ec27c2494fb6a6725e82d56c985f53e90ec511369e7e4f02c6/"
            "tokenizers-0.23.1-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
            "5075b405006415ea148a992d093699c66eb01952bf59f4d5727089a98bda45a4",
            3346235,
        ),
    ),
)


_PK_RELEASE = "https://github.com/mudler/parakeet.cpp/releases/download/v0.6.1"
_PK_LIB_DIR = "parakeet-v0.6.1-lib-linux-vulkan-x64"

VULKAN = AddOn(
    name="vulkan",
    version="pk-0.6.1",
    wheels=(
        Wheel(
            f"{_PK_RELEASE}/{_PK_LIB_DIR}.tar.gz",
            "52355c4ab9755c1e7326f6e90c365f6ede4597185917abcb307ed1efaa66b9c3",
            18979158,
        ),
    ),
    members=(
        (
            f"{_PK_LIB_DIR}/libparakeet.so",
            "9640f8063f365500e6dedb8fb89e7130ac87615cc16e2f581bb55a9b7b9cc402",
        ),
    ),
)

_GGUF_REV = "07a08a3a405d20c5434b9a1442f6e6cf571f57ad"
_GGUF_BASE = f"https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/{_GGUF_REV}"
# (onnx-asr model name, precision) -> (file, sha256, size)
_GGUF_FILES = {
    ("nemo-parakeet-tdt-0.6b-v2", "f16"): (
        "tdt-0.6b-v2-f16.gguf",
        "f8df7f5dc7b9ceb5cd0637a81194aab5d93022ace555ce81c8969c7a694b8f3d",
        1404218656,
    ),
    ("nemo-parakeet-tdt-0.6b-v2", "q8_0"): (
        "tdt-0.6b-v2-q8_0.gguf",
        "2027e2e1a4dc60ccdd8558f93b15e7c0db4ef8895b4e82e889f3a6275d8119c6",
        903835936,
    ),
    ("nemo-parakeet-tdt-0.6b-v3", "f16"): (
        "tdt-0.6b-v3-f16.gguf",
        "8ba47343e1e919895aca90e099150a01ed203ee0942d8ed31e27295efc5abb22",
        1441046400,
    ),
    ("nemo-parakeet-tdt-0.6b-v3", "q8_0"): (
        "tdt-0.6b-v3-q8_0.gguf",
        "4d69a4a6683f4f2d952bad794c1357ca6eb628027695b4699c5a9ad4cd07d757",
        940663680,
    ),
}


def gguf_model(model_name: str, precision: str) -> AddOn:
    """The GGUF add-on for an onnx-asr Parakeet model name and precision."""
    try:
        filename, sha256, size = _GGUF_FILES[(model_name, precision)]
    except KeyError:
        known = sorted({name for name, _ in _GGUF_FILES})
        raise AddOnError(
            f"no Vulkan build of '{model_name}' ({precision}); known: {', '.join(known)}"
        ) from None
    return AddOn(
        name=f"gguf-{filename.removesuffix('.gguf')}",
        version=_GGUF_REV[:12],
        wheels=(Wheel(f"{_GGUF_BASE}/{filename}", sha256, size),),
    )


#: Hands-free wake word engine: sherpa-onnx (with its own ONNX Runtime) and
#: sentencepiece. Only needed when hands-free is turned on (off by default).
HANDSFREE = AddOn(
    name="handsfree",
    version="sherpa-2.0.4",
    wheels=(
        Wheel(
            f"{_PYPI}/d1/44/58b27ae47779c51bc4a4b530f8cfa4971dced655ebd5457fb15d9ec00df7/"
            "sherpa_onnx-2.0.4-cp314-cp314-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
            "2995513aec4686ff2f47b50550a08455120543bf7093abdf69c0dc2aa13da901",
            5160487,
        ),
        Wheel(
            f"{_PYPI}/eb/49/72fc824414b42d3f0729f9b6ed7f43c1c506b085b0f927f6217ebcbe6c02/"
            "sherpa_onnx_core-2.0.4-py3-none-manylinux2014_x86_64.whl",
            "085a997fd0d12f1b0dcc98c72dfeed8127be31d88399fb28122c524cb4585698",
            11797675,
        ),
        Wheel(
            f"{_PYPI}/ad/b3/4269e1c4494b9a17ed6d11a072b3ae52786eac9084bb5c18cdfa9434b5a5/"
            "sentencepiece-0.2.3-cp314-cp314-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
            "22dce81a65b8a1819eef9fef4970d6581ea0cbde7f58fbbbb42521535eba15e2",
            1716877,
        ),
    ),
)


class AddOnError(RuntimeError):
    """Download, checksum or unpack failure. The caller falls back."""


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def root() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(base) / "wl-dictate" / "addons"


def addon_dir(addon: AddOn) -> Path:
    return root() / f"{addon.name}-{addon.version}"


def installed(addon: AddOn) -> bool:
    return (addon_dir(addon) / _MARKER).is_file()


def install(addon: AddOn, progress: Progress | None = None) -> Path:
    """Download, verify and unpack ``addon`` (no-op when present)."""
    final = addon_dir(addon)
    if installed(addon):
        return final
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{addon.name}-", dir=final.parent))
    try:
        for wheel in addon.wheels:
            path = work / wheel.filename
            _download(wheel, path, progress)
            if _unpack(addon, path, work):
                path.unlink()
        (work / _MARKER).write_text(addon.version + "\n")
        shutil.rmtree(final, ignore_errors=True)  # a half-removed old copy
        os.replace(work, final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return final


def _download(wheel: Wheel, dest: Path, progress: Progress | None) -> None:
    """Fetch ``wheel`` with retries (backoff + jitter); verify its sha256."""
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            digest = _fetch(wheel, dest, progress)
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            if attempt == DOWNLOAD_ATTEMPTS:
                raise AddOnError(f"download of {wheel.filename} failed: {e}") from e
            time.sleep(2**attempt + random.uniform(0, 1))  # jitter, not crypto
            continue
        if digest != wheel.sha256:
            raise AddOnError(f"{wheel.filename}: sha256 mismatch ({digest})")
        return


def _fetch(wheel: Wheel, dest: Path, progress: Progress | None) -> str:
    sha = hashlib.sha256()
    done = 0
    req = urllib.request.Request(wheel.url, headers={"User-Agent": "wl-dictate"})
    with (
        urllib.request.urlopen(req, timeout=NET_TIMEOUT_S) as resp,
        open(dest, "wb") as out,
    ):
        while chunk := resp.read(_CHUNK):
            out.write(chunk)
            sha.update(chunk)
            done += len(chunk)
            if progress:
                progress(wheel.filename, done, wheel.size)
    return sha.hexdigest()


def _unpack(addon: AddOn, path: Path, work: Path) -> bool:
    """Unpack one download into ``work``. False: it is kept as-is."""
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path) as tf:
            for member, expected in addon.members:
                src = tf.extractfile(member)
                if src is None:
                    raise AddOnError(f"{member}: not a file in {path.name}")
                _write_member(src, work / Path(member).name, member, expected)
        return True
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as zf:
        if not addon.members:
            _safe_extract_all(zf, work / "site")
            return True
        for member, expected in addon.members:
            with zf.open(member) as src:
                _write_member(src, work / Path(member).name, member, expected)
    return True


def _write_member(src, target: Path, member: str, expected: str) -> None:
    with open(target, "wb") as dst:
        shutil.copyfileobj(src, dst, _CHUNK)
    if _sha256(target) != expected:
        raise AddOnError(f"{member}: sha256 mismatch after unpack")
    target.chmod(0o755)


def _safe_extract_all(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract, refusing members that would land outside ``dest``."""
    dest = dest.resolve()
    for info in zf.infolist():
        target = (dest / info.filename).resolve()
        if not target.is_relative_to(dest):
            raise AddOnError(f"unsafe path in wheel: {info.filename}")
    zf.extractall(dest)
    for info in zf.infolist():  # wheels carry exec bits for .so files
        mode = (info.external_attr >> 16) & 0o777
        if mode:
            (dest / info.filename).chmod(mode)


def _sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            sha.update(chunk)
    return sha.hexdigest()
