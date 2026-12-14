"""REFERENCE ONLY: wldictate/gpus.py before the Rust port (1f11e99).

List the machine's GPUs and pin the worker to the one the user chose.

A GPU is saved by its PCI address (``0000:0a:00.0``), not by a number:
CUDA, Vulkan and the kernel each number GPUs their own way, but the PCI
address is the same everywhere. "GPU N" in the settings list is the N-th GPU
in PCI order, which is also ``nvidia-smi``'s order.

Reads sysfs only (no subprocess, no GPU library), so the settings window can
call it freely.
"""

from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path

_DRM = Path("/sys/class/drm")
_NVIDIA_INFO = Path("/proc/driver/nvidia/gpus")
_CARD = re.compile(r"card\d+")
PCI_ADDRESS = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")

NVIDIA = "0x10de"
AMD = "0x1002"
INTEL = "0x8086"
_VENDOR_NAMES = {NVIDIA: "NVIDIA GPU", AMD: "AMD GPU", INTEL: "Intel GPU"}


@dataclass(frozen=True)
class Gpu:
    index: int  # position in PCI order ("GPU 0", "GPU 1", ...)
    pci: str  # lower-case PCI address, e.g. "0000:0a:00.0"
    vendor: str  # PCI vendor id, e.g. "0x10de"
    name: str

    @property
    def label(self) -> str:
        return f"GPU {self.index}: {self.name} ({self.pci.removeprefix('0000:')})"


def list_gpus(drm: Path = _DRM, nvidia_info: Path = _NVIDIA_INFO) -> list[Gpu]:
    """Every GPU with a kernel display driver bound, in PCI order."""
    found: dict[str, tuple[str, str]] = {}
    try:
        cards = [c for c in drm.iterdir() if _CARD.fullmatch(c.name)]
    except OSError:
        return []
    for card in cards:
        try:
            dev = (card / "device").resolve()
            vendor = (dev / "vendor").read_text().strip().lower()
        except OSError:
            continue
        pci = dev.name.lower()
        if PCI_ADDRESS.fullmatch(pci):
            found[pci] = (vendor, _name(dev, pci, vendor, nvidia_info))
    return [
        Gpu(i, pci, vendor, name)
        for i, (pci, (vendor, name)) in enumerate(sorted(found.items()))
    ]


def _name(dev: Path, pci: str, vendor: str, nvidia_info: Path) -> str:
    candidates = (nvidia_info / pci / "information", dev / "product_name")
    for path in candidates:
        try:
            text = path.read_text()
        except OSError:
            continue
        if path.name == "information":
            for line in text.splitlines():
                key, _, value = line.partition(":")
                if key.strip() == "Model" and value.strip():
                    return value.strip()
        elif text.strip():
            return text.strip()
    return _VENDOR_NAMES.get(vendor, "GPU")


def find(pci: str, gpus: list[Gpu] | None = None) -> Gpu | None:
    pci = pci.lower()
    return next(
        (g for g in (gpus if gpus is not None else list_gpus()) if g.pci == pci), None
    )


def pin_cuda(
    gpu: Gpu, gpus: list[Gpu], env: MutableMapping[str, str] | None = None
) -> None:
    """Make ``gpu`` the only CUDA device of this process (ONNX Runtime and
    CTranslate2). Must run before any CUDA library initializes."""
    if env is None:
        env = os.environ
    nvidia = [g.pci for g in gpus if g.vendor == NVIDIA]
    # PCI_BUS_ID order makes CUDA's numbering match this sorted list.
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = (
        str(nvidia.index(gpu.pci)) if gpu.pci in nvidia else "-1"
    )
