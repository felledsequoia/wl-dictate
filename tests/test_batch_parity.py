"""Parity for the batch port (docs/rust-port-harness.md): the Rust session
flow and the Python reference emit the same events, make the same capture
calls and decode the same audio over random scenarios, failures included."""

from __future__ import annotations

import random
import threading

import numpy as np
import pytest

from tests.py_reference import batch as ref
from wldictate import batch
from wldictate.config import Config


class _Boom(RuntimeError):
    pass


class _Scenario:
    """One random session: frames, VAD probs, drops, and where it fails."""

    def __init__(self, seed: int) -> None:
        r = random.Random(seed)
        self.seed = seed
        n = r.choice([0, 1, 5, 40, 120])
        size = r.choice([160, 512])
        self.frames = [
            np.full(size, r.uniform(-0.5, 0.5), np.float32) for _ in range(n)
        ]
        self.probs = [r.random() for _ in range(n)]
        self.batch = r.choice([1, 7, 50])
        self.drops = [r.choice([0, 0, 0, 2]) for _ in range(200)]
        self.fail = r.choice(
            [None] * 6
            + ["make_vad", "acquire", "release", "invalidate", "frames", "prob"]
            + ["recognize", "emit_listening", "emit_commit", "type", "type_false"]
        )
        self.text = r.choice(["hello there.", "", "it costs $3.5 today."])
        self.onset = r.choice([0.3, 0.5, 0.9])
        self.min_speech = r.choice([0.0, 0.25, 1.0])


def _drive(mod, sc: _Scenario, monkeypatch):
    log: list = []
    stop = threading.Event()
    frames = list(sc.frames)
    drops = list(sc.drops)
    probs = iter(sc.probs * 2)
    clock = iter(float(i) * 0.75 for i in range(10_000))

    class Vad:
        def prob(self, frame):
            log.append(("prob", len(frame), float(frame[0])))
            if sc.fail == "prob" and len(log) > 3:
                raise _Boom("vad died")
            return next(probs)

    class Cap:
        def get_frames(self, timeout=0.1):
            log.append(("get_frames", timeout))
            if sc.fail == "frames" and len(frames) < len(sc.frames) // 2:
                raise _Boom("mic gone")
            chunk = frames[: sc.batch]
            del frames[: sc.batch]
            if not frames:
                stop.set()
            yield from chunk

        def take_dropped(self):
            return drops.pop() if drops else 0

    class Mgr:
        def acquire(self, device, name):
            log.append(("acquire", device, name))
            if sc.fail == "acquire":
                raise _Boom("busy")
            return Cap()

        def release(self):
            log.append(("release",))
            if sc.fail in ("release", "invalidate"):
                raise _Boom("release failed")

        def invalidate(self):
            log.append(("invalidate",))
            if sc.fail == "invalidate":
                raise _Boom("invalidate failed")

    class Model:
        def recognize(self, audio):
            log.append(("recognize", len(audio), float(np.sum(audio))))
            if sc.fail == "recognize":
                raise _Boom("decoder exploded")
            return sc.text

    class Emitter:
        def emit(self, text):
            log.append(("type", text))
            if sc.fail == "type":
                raise _Boom("wtype crashed")
            return sc.fail != "type_false"

        def close(self):
            log.append(("close",))

    def make_vad(backend):
        if sc.fail == "make_vad":
            raise _Boom("no vad")
        return Vad()

    def emit(ev, **kw):
        log.append(("ev", ev, kw))
        if (sc.fail, ev) in (
            ("emit_listening", "listening"),
            ("emit_commit", "commit"),
        ):
            raise _Boom("tray gone")

    class Clock:
        @staticmethod
        def monotonic():
            return next(clock)

    monkeypatch.setattr(mod, "make_vad", make_vad)
    monkeypatch.setattr(mod, "make_emitter", lambda *a, **k: Emitter())
    monkeypatch.setattr(mod.time, "monotonic", Clock.monotonic)
    if not frames:
        stop.set()
    cfg = Config.from_dict({"vad": {"onset": sc.onset, "min_speech_s": sc.min_speech}})
    try:
        mod.run_batch_session(cfg, Model(), Mgr(), 3, "mic", stop, emit)
        raised = None
    except _Boom as e:
        raised = str(e)
    return log, raised


def test_random_scenarios_match(monkeypatch):
    for seed in range(400):
        sc = _Scenario(seed)
        with monkeypatch.context() as m:
            got = _drive(batch, sc, m)
        with monkeypatch.context() as m:
            want = _drive(ref, sc, m)
        assert got == want, (seed, sc.fail)


def _native_messages(samples: int, decode_s: float, min_speech_s: float) -> list:
    from wldictate_native import batch_run_session

    msgs: list = []
    frame = np.zeros(samples, np.float32)
    ticks = iter([0.0, decode_s])

    class Clock:
        @staticmethod
        def monotonic():
            return next(ticks)

    class Cap:
        sent = False

        def get_frames(self, timeout=0.1):
            if not Cap.sent:
                Cap.sent = True
                yield frame

        def take_dropped(self):
            return 0

    class Mgr:
        def acquire(self, *a):
            return Cap()

        def release(self):
            pass

    class Vad:
        def prob(self, f):
            return 1.0

    class Model:
        def recognize(self, audio):
            return ""

    stop = threading.Event()
    stop.set()
    batch_run_session(
        onset=0.5,
        min_speech_s=min_speech_s,
        make_vad=Vad,
        captures=Mgr(),
        device=None,
        device_name=None,
        stop_event=stop,
        transcriber=Model(),
        format=str,
        type_text=lambda t: None,
        emit=lambda ev, **kw: msgs.append(kw.get("msg")),
        clock=Clock,
    )
    return [m for m in msgs if m]


# Ties and near-ties for Rust {:.N} vs Python {:.Nf}.
_SAMPLES = [16, 64, 80, 240, 2000, 4000, 20000, 42800, 41200, 1]
_SECONDS = [0.004, 0.005, 0.015, 0.125, 0.25, 0.375, 1.25, 2.675, 0.045]


@pytest.mark.parametrize("n", _SAMPLES)
@pytest.mark.parametrize("x", _SECONDS)
def test_message_rounding_matches_python(n, x):
    s = n / 16000
    assert _native_messages(n, x, 1e9) == [
        f"no speech detected ({s:.2f}s); nothing typed"
    ]
    assert _native_messages(n, x, 0.0) == [f"decoded {s:.1f}s audio in {x:.2f}s"]
