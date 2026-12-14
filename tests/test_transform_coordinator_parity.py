"""Parity for transform part 6 (docs/rust-port-harness.md):
TransformCoordinator, Rust decisions vs the Python reference, over random
scripts of submits (streamed and not, rollover merges), stepwise stream
deltas, polls, cancels, drains, revise markers, empty/think-only output,
LLM errors and emitter/formatter results. Every emitter, formatter,
notify and error call is compared in order."""

from __future__ import annotations

import random
import threading
import time

import pytest

from tests.py_reference import transform as ref
from wldictate import transform

M = "@@REVISE@@"
_PIECES = [
    "Hi",
    " there",
    "!",
    M,
    "<think>x",
    "</think>",
    "  ",
    "\n",
    "Sure:",
    '"',
    "é",
    "",
]


class _Emitter:
    def __init__(self, rng, log, publish):
        self.rng, self.log = rng, log
        if publish:
            self.publish = lambda d, **kw: log.append(("publish", d, kw))

    def merge_previous(self):
        r = self.rng.random() < 0.6
        self.log.append(("merge_previous", r))
        return r

    @property
    def logical(self):
        v = self.rng.choice([" prev. cmd.", "x", "  two", ""])
        self.log.append(("logical", v))
        return v

    def sync(self, desired, **kw):
        r = self.rng.choice([True, True, True, False, 1, 0])
        self.log.append(("sync", desired, kw, r))
        return r


class _Formatter:
    def __init__(self, rng, log):
        self.rng, self.log = rng, log

    def reseed(self, text):
        self.log.append(("reseed", text))

    def end_utterance(self):
        v = self.rng.choice([" ", "", "\n"])
        self.log.append(("end_utterance", v))
        return v


class _Transformer:
    """Releases one stream step (or the whole reply) per token; the driver
    waits until the worker is blocked again, so polls are deterministic."""

    def __init__(self, mod):
        self.mod = mod
        self.plans: list = []
        self.sem = threading.Semaphore(0)
        self.blocked = threading.Event()
        self.outstanding = 0
        self.started = 0
        self.futures: list = []

    def prefetch_context(self):
        return None

    def prewarm(self, *a):
        pass

    def _wait(self):
        self.blocked.set()
        self.sem.acquire()

    def transform(self, transcript, context=None, history=()):
        deltas, err = self.plans.pop(0)
        try:
            self._wait()
            if err:
                raise self.mod.TransformError(err)
            return "".join(deltas)
        finally:
            self.outstanding -= 1

    def transform_stream(self, transcript, context=None, history=()):
        deltas, err = self.plans.pop(0)
        try:
            for d in deltas:
                self._wait()
                yield d
            self._wait()
            if err:
                raise RuntimeError(err)
        finally:
            self.outstanding -= 1


def _until(cond, timeout=2.0):
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("worker stalled")
        time.sleep(0.001)


def _step(c, tr):
    if tr.outstanding == 0:
        return
    _until(tr.blocked.is_set)
    before = tr.outstanding
    tr.blocked.clear()
    tr.sem.release()
    _until(lambda: tr.blocked.is_set() or tr.outstanding < before)
    if tr.outstanding < before:
        # The task's future settles after its done/error event is queued.
        _until(lambda: sum(f.done() for f in tr.futures) >= tr.started - tr.outstanding)


def _script(rng):
    ops = [("hist",)] if rng.random() < 0.4 else []
    for _ in range(rng.randrange(4, 18)):
        k = rng.random()
        if k < 0.13:
            text = rng.choice(
                [" hello there.", " Hi there!", "x", " ", " cmd.", "Same."]
            )
            deltas = [rng.choice(_PIECES) for _ in range(rng.randrange(0, 6))]
            if rng.random() < 0.3:
                deltas = [M, " Better", " now."]
            elif rng.random() < 0.15:
                deltas = [rng.choice([" Hi there!", "x", "Same."])]
            err = rng.choice([None] * 6 + ["boom", "net down"])
            ops.append(("submit", text, rng.random() < 0.2, deltas, err))
        elif k < 0.6:
            ops.append(("step", rng.randrange(1, 5)))
        elif k < 0.86:
            ops.append(("poll",))
        elif k < 0.88:
            ops.append(("cancel",))
        elif k < 0.95:
            ops.append(("hist",))
        else:
            ops.append(("drain",))
    return ops


def _drive(mod, seed, monkeypatch):
    rng = random.Random(seed)
    stream = rng.random() < 0.7
    publish = rng.random() < 0.5
    ops = _script(rng)
    log: list = []
    with monkeypatch.context() as m:
        m.setattr(mod, "notify", lambda msg, **kw: log.append(("notify", msg, kw)))
        tr = _Transformer(mod)
        c = mod.TransformCoordinator(
            tr,
            _Emitter(random.Random(seed + 1), log, publish),
            _Formatter(random.Random(seed + 2), log),
            timeout_s=5.0,
            notify_enabled=rng.random() < 0.8,
            stream_enabled=stream,
            on_error=lambda msg: log.append(("error", msg)),
        )
        submit = c._pool.submit

        def record(fn, *a, **k):
            f = submit(fn, *a, **k)
            tr.futures.append(f)
            return f

        c._pool.submit = record
        try:
            for op in ops:
                log.append(("op", op[0]))
                if op[0] == "submit":
                    if op[1].strip():
                        tr.plans.append((op[3], op[4]))
                        tr.outstanding += 1
                        tr.started += 1
                    c.submit(op[1], merge_all=op[2])
                elif op[0] == "step":
                    for _ in range(op[1]):
                        _step(c, tr)
                elif op[0] == "poll":
                    c.poll()
                elif op[0] == "cancel":
                    c.cancel_pending()
                elif op[0] == "hist":
                    c._history.append(("prev", "Prev."))
                else:
                    c.drain(timeout_s=0.05)
                log.append(
                    ("state", c._stream is None, c._pending is None, list(c._history))
                )
        finally:
            tr.sem.release(1000)
            c.shutdown()
    return log


@pytest.mark.parametrize("chunk", range(4))
def test_coordinator_matches_reference(monkeypatch, chunk):
    for seed in range(chunk * 1000, (chunk + 1) * 1000):
        want = _drive(ref, seed, monkeypatch)
        got = _drive(transform, seed, monkeypatch)
        assert got == want, seed
