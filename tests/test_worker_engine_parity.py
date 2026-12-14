"""Parity for worker part 3 (docs/rust-port-harness.md): engine selection
and loading (cloud → local, Vulkan → CPU, Parakeet → Whisper fallbacks),
the GPU pin and device lookup by name, Rust vs the Python reference over
random machines and failures."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from tests.py_reference import worker as ref
from wldictate import worker
from wldictate.config import Config


class _Boom(RuntimeError):
    pass


class _Base(BaseException):
    pass


def _env(rng: random.Random):
    return SimpleNamespace(
        engine=rng.choice(["parakeet", "parakeet-batch", "whisper", "cloud"]),
        device=rng.choice(["auto", "auto", "cuda", "cpu", "vulkan"]),
        fallback=rng.random() < 0.7,
        cuda=rng.random() < 0.5,
        backend=rng.choice(["cuda", "vulkan", "cpu"]),
        key=rng.random() < 0.5,
        cloud=rng.random() < 0.7,
        fail={
            k
            for k in ("vulkan", "onnx", "whisper", "cloud", "ensure_cuda", "warmup")
            if rng.random() < 0.2
        },
        base=rng.random() < 0.05,
        note=rng.choice(["", None, "large-v3 on GPU"]),
        warm=rng.choice([0.0, 0.125, 1.005]),
    )


def _install(mod, m, e, log):
    clock = iter(float(i) * 0.37 for i in range(1000))

    def boom(what):
        log.append(("fail", what))
        raise (_Base if e.base else _Boom)(f"{what} broke")

    class Model:
        def __init__(self, name, device="cpu", **kw):
            self.name, self.device = name, device
            log.append(("new", name, device, sorted(kw)))

        def load(self):
            log.append(("load", self.name))
            if self.name in e.fail:
                boom(self.name)

        def warmup(self):
            log.append(("warmup", self.name))
            if "warmup" in e.fail:
                boom("warmup")
            return e.warm

    def vulkan(cfg):
        if "vulkan" in e.fail:
            boom("vulkan")
        return Model("vulkan", "vulkan")

    def ensure_cuda(_log):
        log.append(("ensure_cuda",))
        if "ensure_cuda" in e.fail:
            boom("ensure_cuda")

    m.setattr(mod, "_emit", lambda ev, **kw: log.append(("emit", ev, kw)))
    m.setattr(mod, "_log", lambda msg: log.append(("log", msg)))
    m.setattr(mod.time, "monotonic", lambda: next(clock))
    m.setattr(mod, "ParakeetTranscriber", lambda n, device: Model("onnx", device))
    m.setattr(mod, "_load_parakeet_vulkan", vulkan)
    m.setattr(
        mod, "FasterWhisperTranscriber", lambda model_name, **kw: Model("whisper", **kw)
    )
    m.setattr("wldictate.hardware.cuda_available", lambda: e.cuda)
    m.setattr(
        "wldictate.hardware.resolve_whisper_model", lambda mdl: ("base.en", e.note)
    )
    m.setattr("wldictate.addon_setup.parakeet_backend", lambda d, v="": e.backend)
    m.setattr("wldictate.addon_setup.ensure_cuda", ensure_cuda)
    m.setattr("wldictate.addon_setup.ensure_whisper", lambda _log: None)
    m.setattr("wldictate.transform.resolve_api_key", lambda c: "k" if e.key else None)
    m.setattr("wldictate.notify.notify", lambda msg: log.append(("notify", msg)))
    m.setattr(
        "wldictate.cloud.make_cloud_transcriber",
        lambda c: Model("cloud", "cloud") if e.cloud else None,
    )


def _run(mod, seed: int, monkeypatch):
    rng = random.Random(seed)
    e = _env(rng)
    log: list = []
    with monkeypatch.context() as m:
        _install(mod, m, e, log)
        cfg = Config()
        cfg.engine, cfg.device, cfg.cloud.fallback = e.engine, e.device, e.fallback
        try:
            t, engine = mod._load_engine(cfg)
            out = (getattr(t, "name", None), getattr(t, "device", None), engine)
        except (RuntimeError, _Base) as err:
            out = ("raised", type(err).__name__, str(err))
        try:
            named = mod._load_named(cfg, e.engine).name
        except (RuntimeError, _Base) as err:
            named = ("raised", type(err).__name__, str(err))
    return out, named, log


def test_engine_loading_matches_reference(monkeypatch):
    seen = set()
    for seed in range(2000):
        got = _run(worker, seed, monkeypatch)
        assert got == _run(ref, seed, monkeypatch), seed
        seen.add(got[0][-1] if got[0][0] != "raised" else got[0][1])
    assert {"parakeet", "parakeet-batch", "whisper", "cloud", "_Base", "_Boom"} <= seen


@pytest.mark.parametrize("name", ["C920", "it's", 'say "hi"', "MG-XU\\2"])
@pytest.mark.parametrize("fallback", [None, 3])
@pytest.mark.parametrize("error", [None, ValueError, KeyError])
def test_resolve_by_name_matches_reference(monkeypatch, name, fallback, error):
    def outcome(mod):
        log: list = []

        def resolve(n):
            if error:
                raise error("nope")
            return 9

        with monkeypatch.context() as m:
            m.setattr(mod, "_log", log.append)
            m.setattr("wldictate.audio.resolve_device", resolve)
            try:
                return mod._resolve_by_name(name, fallback), log
            except KeyError as err:
                return ("raised", str(err)), log

    assert outcome(worker) == outcome(ref)


@pytest.mark.parametrize("gpu", ["", "0000:01:00.0", "missing"])
def test_pin_gpu_matches_reference(monkeypatch, gpu):
    def outcome(mod):
        log: list = []
        found = SimpleNamespace(label="RTX 4090 (0000:01:00.0)", vendor="nvidia")
        with monkeypatch.context() as m:
            m.setattr(mod, "_log", log.append)
            m.setattr("wldictate.gpus.list_gpus", lambda: [found])
            m.setattr(
                "wldictate.gpus.find",
                lambda g, gs=None: found if g != "missing" else None,
            )
            m.setattr("wldictate.gpus.pin_cuda", lambda g, gs: log.append("pinned"))
            cfg = Config()
            cfg.gpu = gpu
            mod._pin_gpu(cfg)
        return log, cfg.gpu

    assert outcome(worker) == outcome(ref)
