"""Parity for the hardware port (docs/rust-port-harness.md): parsers,
floors and every selection rule against the reference on fixed edge cases
plus seeded random inputs; the real probe on this machine."""

from __future__ import annotations

import builtins
import io
import random
from types import SimpleNamespace

import pytest

from tests.py_reference import hardware as ref
from wldictate import hardware as hw

RNG = random.Random(20261214)

NVIDIA = [
    "8192, NVIDIA GeForce RTX 3070\n24564, RTX 4090\n",
    "24576, NVIDIA GeForce RTX 3090\n24576, NVIDIA GeForce RTX 3090\n",
    " 4096.7 ,  A , extra\nbad\n,\n x , y\nnan, N\n-5, neg\n1e4, sci\n",
    "",
    "\r\n12000, CR\r\n",
]
ROCM = [
    "device,vram total,vram used\ncard0,17163091968,1234\ncard1,8573157376,0\n",
    "GPU[0] : VRAM Total Memory (B): 25753026560\n",
    "card0,123456,7\n",
    "",
]
MEMINFO = [
    "MemTotal:       16277372 kB\nMemFree: 100 kB\n",
    "MemFree: 1 kB\nMemTotal: 1024 kB\n",
    "MemTotal: x kB\n",
    "MemTotal:\n",
    "Other: 5\n",
    "MemTotal: -2048 kB\n",
    "MemTotal: +4096\n",
    "MemTotal: 1_024 kB\n",
    "MemTotal: 1__024 kB\n",
]


def _rand_text(alphabet: str, n: int) -> str:
    return "".join(RNG.choice(alphabet) for _ in range(RNG.randrange(n)))


def test_parsers_match_direct(monkeypatch):
    from wldictate_native import hw_parse_meminfo, hw_parse_nvidia, hw_parse_rocm

    for out in NVIDIA + [_rand_text("0123456789., \nabcRTX", 60) for _ in range(400)]:
        monkeypatch.setattr(ref, "_run", lambda *a, out=out, **k: out)
        try:
            want = ref._detect_nvidia()
        except OverflowError:
            continue
        assert (hw_parse_nvidia(out) if out else (0, "")) == want, out
    for out in ROCM + [_rand_text("0123456789,card \n", 80) for _ in range(400)]:
        monkeypatch.setattr(ref, "_run", lambda *a, out=out, **k: out)
        assert (hw_parse_rocm(out) if out else (0, "")) == ref._detect_amd(), out
    real_open = builtins.open
    for text in MEMINFO + [
        "MemTotal: " + _rand_text("0123456789_+- k", 12) + "\n" for _ in range(300)
    ]:
        monkeypatch.setattr(
            builtins,
            "open",
            lambda p, *a, text=text, **k: (
                io.StringIO(text) if p == "/proc/meminfo" else real_open(p, *a, **k)
            ),
        )
        want = ref._detect_ram_mb()
        monkeypatch.setattr(builtins, "open", real_open)
        assert hw_parse_meminfo(text) == want, text


def _res(mod, vram, ram, name="GPU X"):
    return mod.SystemResources(vram_mb=vram, ram_mb=ram, gpu_name=name if vram else "")


GRID = [0, 1, 2199, 2200, 3000, 4199, 4200, 6000, 8000, 12000, 22000, 24576, 40000]


def test_tiers_whisper_recommend():
    assert [vars(t) for t in hw.LOCAL_MODEL_TIERS] == [
        vars(t) for t in ref.LOCAL_MODEL_TIERS
    ]
    assert hw.WHISPER_GPU_TIERS == ref.WHISPER_GPU_TIERS
    assert (hw.WHISPER_AUTO, hw.WHISPER_CPU_MODEL) == (
        ref.WHISPER_AUTO,
        ref.WHISPER_CPU_MODEL,
    )
    for v in GRID:
        for r in GRID:
            a, b = (
                hw.recommend_local_model(_res(hw, v, r)),
                ref.recommend_local_model(_res(ref, v, r)),
            )
            assert (a and vars(a)) == (b and vars(b))
            for model in ("auto", "large-v3", ""):
                for cuda in (True, False):
                    assert hw.select_whisper_model(
                        model, _res(hw, v, r), cuda=cuda
                    ) == ref.select_whisper_model(model, _res(ref, v, r), cuda=cuda)


MODELS = [
    "qwen-7b",
    "Qwen3-1.7B",
    "llama 70 B instruct",
    "x-12b5",
    "phi-3.8b-mini",
    "mistral",
    "1.5 b-x",
    "gemma2:2b",
    "deepseek-r1-distill-qwen-32B",
    "8x7b",
    "q.5b",
    "7bit",
    "a 3  b",
    "13b_chat",
]


def test_estimate_floor():
    extra = [_rand_text("0123456789.bB -_xq", 14) for _ in range(2000)]
    for m in MODELS + extra:
        assert hw._estimate_local_floor(m) == ref._estimate_local_floor(m), m


URLS = [
    "http://127.0.0.1:8080/v1",
    "http://localhost:11434/v1",
    "http://[::1]:1/v1",
    "https://api.groq.com/openai/v1",
    "http://192.168.1.2:8080/v1",
    "",
    "https://127.0.0.1/v1",
]
NAMES = ["local", "local35", "small", "groq", "claude", "custom"]


def _profiles():
    n = RNG.randrange(0, 6)
    out = {}
    for _ in range(n):
        out[RNG.choice(NAMES) + str(RNG.randrange(2)) * RNG.randrange(2)] = (
            SimpleNamespace(
                backend=RNG.choice(["openai", "anthropic", "openai"]),
                base_url=RNG.choice(URLS),
                model=RNG.choice(MODELS),
            )
        )
    return out


@pytest.mark.parametrize("seed", range(4))
def test_profile_rules(seed):
    RNG.seed(seed)
    for _ in range(600):
        profiles = _profiles()
        current = RNG.choice([*profiles, "missing"]) if profiles else "local"
        cfg = SimpleNamespace(profiles=profiles, profile=current)
        v, r = RNG.choice(GRID), RNG.choice(GRID)
        assert hw.select_profile(cfg, _res(hw, v, r)) == ref.select_profile(
            cfg, _res(ref, v, r)
        )
        for name, p in profiles.items():
            assert hw.is_cloud_profile(p) == ref.is_cloud_profile(p)
            assert hw.profile_floor(name, p) == ref.profile_floor(name, p)
            assert hw.profile_fits(name, p, _res(hw, v, r)) == ref.profile_fits(
                name, p, _res(ref, v, r)
            )


def test_real_probe():
    assert vars(hw.probe_resources()) == vars(ref.probe_resources())


def test_rocm_overflow_saturates():
    """Python keeps a 23-digit MB count; Rust saturates at i64::MAX MB
    (no GPU has 8 EiB of VRAM)."""
    from wldictate_native import hw_parse_rocm

    assert hw_parse_rocm("x" + "9" * 29 + "\n") == (2**63 - 1, "AMD GPU")
