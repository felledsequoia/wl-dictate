"""Parity for addon_setup (docs/rust-port-harness.md): GPU probes, the
Parakeet backend choice and download progress lines, Rust vs the Python
reference."""

from __future__ import annotations

import random

import pytest

from tests.py_reference import addon_setup as ref
from wldictate import addon_setup as new

_NAMES = [
    "card0",
    "card1",
    "card1-DP-1",
    "card",
    "cardX",
    "renderD128",
    "version",
    "card٣",
    "card9x",
]
_VENDORS = [
    "0x1002",
    "0x1002\n",
    " 0x1002\u3000",
    "0x10de\n",
    "0x8086",
    "0X1002",
    "",
    "0x1002\x00",
]


def _tree(base, rng):
    base.mkdir()
    for name in rng.sample(_NAMES, rng.randrange(len(_NAMES))):
        card = base / name
        k = rng.random()
        if k < 0.1:
            card.write_text("x")
            continue
        card.mkdir()
        if k < 0.2:
            continue
        dev = card / "device"
        dev.mkdir()
        vendor = dev / "vendor"
        k = rng.random()
        if k < 0.08:
            vendor.mkdir()
        elif k < 0.13:
            vendor.write_bytes(b"\xff0x1002")
        elif k < 0.18:
            vendor.symlink_to(base / "nowhere")
        else:
            vendor.write_text(rng.choice(_VENDORS))


def _outcome(fn):
    try:
        return ("ok", fn())
    except ValueError:
        return ("ValueError",)


def test_amd_probe_matches_reference(tmp_path, monkeypatch):
    hits = set()
    for seed in range(600):
        rng = random.Random(seed)
        base = tmp_path / str(seed)
        _tree(base, rng)
        target = base if rng.random() < 0.9 else base / "missing"
        monkeypatch.setattr(ref, "_DRM", target)
        monkeypatch.setattr(new, "_DRM", target)
        want = _outcome(ref.amd_gpu_present)
        assert _outcome(new.amd_gpu_present) == want, seed
        hits.add(want)
    assert hits == {("ok", True), ("ok", False), ("ValueError",)}


def test_nvidia_and_loader_probes_match_reference(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    full = tmp_path / "full"
    (full / "0000:01:00.0").mkdir(parents=True)
    afile = tmp_path / "afile"
    afile.write_text("x")
    for path in (empty, full, afile, tmp_path / "missing", ref._NVIDIA_GPUS):
        monkeypatch.setattr(ref, "_NVIDIA_GPUS", path)
        monkeypatch.setattr(new, "_NVIDIA_GPUS", path)
        assert new.nvidia_gpu_present() == ref.nvidia_gpu_present(), path
    assert new.vulkan_loader_present() == ref.vulkan_loader_present()


class _Boom(Exception):
    pass


def _backend(mod, monkeypatch, seed):
    rng = random.Random(seed)
    calls = []

    def probe(name):
        value = rng.choice([True, False, 1, 0, "", "x", None, "boom"])

        def fn():
            calls.append(name)
            if value == "boom":
                raise _Boom(name)
            return value

        return fn

    for name in ("nvidia_gpu_present", "amd_gpu_present", "vulkan_loader_present"):
        monkeypatch.setattr(mod, name, probe(name))
    device = rng.choice(["auto", "cuda", "vulkan", "cpu", "CUDA", "", "gpu"])
    vendor = rng.choice(["", "0x10de", "0x1002", "0x8086", "0X1002"])
    try:
        got = (
            mod.parakeet_backend(device, vendor)
            if vendor or rng.random() < 0.5
            else mod.parakeet_backend(device)
        )
    except _Boom as e:
        got = ("boom", str(e))
    return got, calls


def test_backend_matches_reference(monkeypatch):
    for seed in range(5000):
        assert _backend(new, monkeypatch, seed) == _backend(ref, monkeypatch, seed), (
            seed
        )


@pytest.mark.parametrize("seed", range(4))
def test_progress_lines_match_reference(seed):
    rng = random.Random(seed)
    for _ in range(300):
        want, got = [], []
        p_ref, p_new = (
            ref._progress_logger(want.append),
            new._progress_logger(got.append),
        )
        names = ["a.whl", "b.whl", "é"]
        totals = {
            n: rng.choice([0, 1, 999_999, 2_500_000, 10**7, 3_500_000_000, 2**60])
            for n in names
        }
        for _ in range(rng.randrange(1, 40)):
            name = rng.choice(names)
            total = totals[name]
            done = rng.choice(
                [0, total, rng.randrange(total + 1), 500_000, 1_500_000, 2_500_000]
            )
            p_ref(name, done, total)
            p_new(name, done, total)
        assert got == want
