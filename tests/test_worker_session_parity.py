"""Parity for worker part 2 (docs/rust-port-harness.md): the live session
loop and the capture manager, Rust vs the Python reference, over random
gate/session scripts, spotters, coordinators, voice stops and failures."""

from __future__ import annotations

import random
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from tests.py_reference import worker as ref
from wldictate import worker
from wldictate.config import Config
from wldictate.emitter import CorrectingEmitter
from wldictate.handsfree import STOP_KEY

_FINALS = [
    None,
    "",
    "Hello there. ",
    "Stop dictation. ",
    "New line. ",
    "Scratch that. ",
    "Literally new line. ",
    "Send it. Stop dictation.",
    "and more words ",
]


class _Boom(RuntimeError):
    pass


class _Base(BaseException):
    """Not an ``Exception``: ``except Exception`` must let it through."""


class _World:
    """All fakes of one scenario; every call lands in ``log``."""

    def __init__(self, seed: int) -> None:
        self.r = random.Random(seed)
        r = self.r
        self.log: list = []
        self.calls = 0
        self.fail_at = r.choice([None, None, None] + list(range(1, 60)))
        self.fail_kind = _Base if r.random() < 0.1 else _Boom
        self.n_frames = r.choice([0, 3, 20, 60])
        self.batch = r.choice([1, 4, 16])
        self.frames = [np.array([i], np.float32) for i in range(self.n_frames)]
        self.stop = threading.Event()
        if not self.frames:
            self.stop.set()
        self.spot_at = r.choice([None, None, 2, 7])
        self.correcting = r.random() < 0.6
        self.contextual = r.random() < 0.4
        self.rate = r.choice([16000, 16000, 48000])
        self.drops = [r.choice([0, 0, 1, 3]) for _ in range(100)]
        self.clock = iter(float(i) * 2.0 for i in range(10_000))
        self.stop_phrase = r.choice(["stop dictation", ""])

    def rec(self, *entry):
        self.calls += 1
        self.log.append(entry)
        if self.calls == self.fail_at:
            raise self.fail_kind(f"fail at {entry[0]}")

    def gate_result(self):
        r = self.r
        ended = r.random() < 0.2
        return SimpleNamespace(
            utterance_started=r.random() < 0.2,
            speech_frames=[1] * r.choice([0, 0, 1, 2]),
            speculation_cancelled=r.random() < 0.1,
            utterance_maybe_ended=r.random() < 0.1,
            utterance_ended=ended,
            utterance_restarted=ended and r.random() < 0.3,
        )


def _install(mod, m, w: _World):
    rec = w.rec

    class Emitter:
        def sync(self, t):
            rec("sync", t)

        def merge_previous(self):
            rec("merge_previous")

        def press_key(self, k):
            rec("press_key", k)

        def reset_regions(self):
            rec("reset_regions")

        def set_clipboard(self, t):
            rec("set_clipboard", t)

        @property
        def previous_logical(self):
            rec("previous_logical")
            return " prev. "

        def close(self):
            rec("emitter.close")

    class Correcting(CorrectingEmitter):
        def __init__(self):
            pass

    for name in ("sync", "merge_previous", "press_key", "reset_regions"):
        setattr(Correcting, name, getattr(Emitter, name))
    Correcting.set_clipboard = Emitter.set_clipboard
    Correcting.previous_logical = Emitter.previous_logical  # type: ignore[assignment]
    Correcting.close = Emitter.close

    class Proxy:
        def __init__(self, inner, on_error=None):
            self.wrapped = inner

        def __getattr__(self, n):
            return getattr(self.wrapped, n)

    class Formatter:
        def __init__(self, **kw):
            pass

        def reseed(self, t):
            rec("reseed", t)

    class Gate:
        def __init__(self, vad, **kw):
            pass

        def process(self, frame):
            rec("gate.process", int(frame[0]))
            return w.gate_result()

        def flush(self):
            rec("gate.flush")
            return SimpleNamespace(utterance_ended=w.r.random() < 0.6)

    class Session:
        def __init__(self, *a, **kw):
            pass

        def start_utterance(self, carry=False):
            rec("start_utterance", carry)

        def feed(self, frames):
            rec("feed", len(frames))

        def cancel_speculation(self):
            rec("cancel_speculation")

        def speculate_final(self):
            rec("speculate_final")

        def finalize(self):
            rec("finalize")
            return w.r.choice(_FINALS)

        def discard_pending_period(self):
            rec("discard_pending_period")

        def tick(self):
            rec("tick")

        def stop(self):
            rec("session.stop")

    class Coordinator:
        def __init__(self, *a, **kw):
            pass

        def submit(self, t, merge_all=False):
            rec("submit", t, merge_all)

        def cancel_pending(self):
            rec("cancel_pending")

        def prefetch(self):
            rec("prefetch")

        def poll(self):
            rec("poll")

        def drain(self):
            rec("drain")

        def shutdown(self):
            rec("coordinator.shutdown")

    class Cap:
        sample_rate_in = w.rate

        def get_frames(self, timeout=0.1):
            rec("get_frames", timeout)
            chunk = w.frames[: w.batch]
            del w.frames[: w.batch]
            if not w.frames:
                w.stop.set()
            yield from chunk

        def take_dropped(self):
            rec("take_dropped")
            return w.drops.pop() if w.drops else 0

    class Captures:
        def acquire(self, device, device_name=None, *, flush=True):
            rec("acquire", device, device_name, flush)
            return Cap()

        def release(self):
            rec("release")

        def invalidate(self):
            rec("invalidate")

    class Stream:
        n = 0

        def feed(self, frame):
            Stream.n += 1
            rec("spot", int(frame[0]))
            return STOP_KEY if Stream.n == w.spot_at else None

    class Spotter:
        def has(self, key):
            return w.spot_at is not None

        def new_stream(self):
            return Stream()

    def emit(ev, **kw):
        rec("emit", ev, kw)

    m.setattr(
        mod, "make_emitter", lambda *a, **k: Correcting() if w.correcting else Emitter()
    )
    m.setattr(mod, "RenderProxy", Proxy)
    m.setattr(mod, "TextFormatter", Formatter)
    m.setattr(mod, "VadGate", Gate)
    m.setattr(mod, "make_vad", lambda b: None)
    m.setattr(mod, "StreamingSession", Session)
    m.setattr(mod, "TransformCoordinator", Coordinator)
    m.setattr(mod, "_emit", emit)
    m.setattr(mod, "_log", lambda msg: rec("log", msg))
    m.setattr(mod.time, "monotonic", lambda: next(w.clock))
    return Captures(), Spotter()


def _drive(mod, seed: int, monkeypatch):
    w = _World(seed)
    with monkeypatch.context() as m:
        captures, spotter = _install(mod, m, w)
        cfg = Config()
        cfg.hands_free.stop_phrase = w.stop_phrase
        transcriber = SimpleNamespace(live_decodes=True)
        mode = "contextual" if w.contextual else "standard"
        transformer = object() if w.contextual else None
        try:
            mod._run_session(
                cfg,
                transcriber,
                captures,
                7,
                "mic",
                w.stop,
                mode,
                transformer,
                spotter,
                w.r.random() < 0.3,
            )
            raised = None
        except (_Boom, _Base) as e:
            raised = (type(e).__name__, str(e))
    return w.log, raised


def test_session_loop_matches_reference(monkeypatch):
    outcomes = set()
    for seed in range(1500):
        got = _drive(worker, seed, monkeypatch)
        want = _drive(ref, seed, monkeypatch)
        assert got == want, seed
        outcomes.add(got[1][0] if got[1] else None)
        outcomes.update(e[1] for e in got[0] if e[0] == "emit")
    assert {None, "_Base", "voice_stop", "stopped", "error", "listening"} <= outcomes


# ── Capture manager ──────────────────────────────────────────────────────────


class _FakeCapture:
    def __init__(self, log, device, rng):
        self.log, self.device, self.rng = log, device, rng
        self.device_name = rng.choice(["C920", "MG-XU", None])
        self.active = True

    def start(self):
        self.log.append(("start", self.device))

    def stop(self):
        self.log.append(("stop", self.device))
        self.active = False
        if self.rng.random() < 0.1:
            raise _Boom("stop failed")

    def flush(self):
        self.log.append(("flush", self.device))


def _drive_captures(mod, seed: int, monkeypatch):
    rng = random.Random(seed)
    log: list = []
    with monkeypatch.context() as m:
        m.setattr(mod, "AudioCapture", lambda d: _FakeCapture(log, d, rng))
        mgr = mod._CaptureManager(persistent=rng.random() < 0.5)
        for _ in range(12):
            op = rng.randrange(6)
            try:
                if op <= 2:
                    cap = mgr.acquire(
                        rng.choice([None, 1, 2]),
                        rng.choice([None, "C920", "MG-XU"]),
                        flush=rng.random() < 0.7,
                    )
                    log.append(("got", cap.device, cap.device_name))
                    if rng.random() < 0.2:
                        cap.active = False  # died underneath
                elif op == 3:
                    mgr.release()
                elif op == 4:
                    mgr.invalidate()
                else:
                    mgr.shutdown()
            except _Boom as e:
                log.append(("raised", str(e)))
    return log


@pytest.mark.parametrize("seed", range(300))
def test_capture_manager_matches_reference(seed, monkeypatch):
    assert _drive_captures(worker, seed, monkeypatch) == _drive_captures(
        ref, seed, monkeypatch
    )
