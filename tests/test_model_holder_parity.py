"""Parity for the model_holder port (docs/rust-port-harness.md): the Rust
state machine and the Python reference give the same results and the same
log lines over random operation sequences, and concurrent first use loads
the model once."""

from __future__ import annotations

import random
import re
import threading
import time

import numpy as np

from tests.py_reference import model_holder as ref
from wldictate import model_holder


class _Fake:
    def __init__(self, n: int, *, warm: bool) -> None:
        self.device = f"dev{n}"
        self.n = n
        if warm:
            self.warmup = lambda: float(n)

    def transcribe(self, audio, *, final=False, prompt=None):
        return [(self.n, len(audio), final, prompt)]

    def recognize(self, audio):
        return f"r{self.n}"


def _make(mod, idle: float, rng_seed: int):
    loads: list[int] = []
    logs: list[str] = []
    rng = random.Random(rng_seed)

    def loader():
        loads.append(1)
        if rng.random() < 0.15:
            raise RuntimeError("load failed")
        return _Fake(len(loads), warm=rng.random() < 0.5)

    m = mod.ManagedTranscriber(loader, idle_unload_s=idle, log=logs.append)
    return m, loads, logs


def _step(m, op: int, arg: float):
    try:
        if op == 0:
            return m.transcribe(np.zeros(4, np.float32), final=arg > 0.5, prompt="p")
        if op == 1:
            return m.recognize(np.zeros(2, np.float32))
        if op == 2:
            return m.maybe_unload(now=m._last_used + arg * 120)
        if op == 3:
            return m.warmup()
        if op == 4:
            return m.adopt(_Fake(99, warm=False))
        if op == 5:
            return m.touch()
        return (m.loaded, m.device)
    except RuntimeError as e:
        return f"error {e}"


def _norm(logs: list[str]) -> list[str]:
    return [re.sub(r"[0-9.]+s$", "Ns", s) for s in logs]


def test_random_sequences_match():
    for seed in range(200):
        idle = random.Random(seed).choice([0.0, 30.0, 60.0])
        a, la, ga = _make(model_holder, idle, seed)
        b, lb, gb = _make(ref, idle, seed)
        ops = random.Random(seed + 10_000)
        for _ in range(40):
            op, arg = ops.randrange(7), ops.random()
            assert _step(a, op, arg) == _step(b, op, arg), seed
            assert (a.loaded, a.device, len(la)) == (b.loaded, b.device, len(lb))
        assert _norm(ga) == _norm(gb)


def test_concurrent_first_use_loads_once():
    loads = []

    def loader():
        loads.append(1)
        time.sleep(0.2)  # GIL released: other threads queue on the lock
        return _Fake(1, warm=False)

    m = model_holder.ManagedTranscriber(loader, idle_unload_s=60.0)
    out = []
    threads = [
        threading.Thread(target=lambda: out.append(m.ensure())) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert len(loads) == 1 and len(out) == 8 and all(o is out[0] for o in out)
