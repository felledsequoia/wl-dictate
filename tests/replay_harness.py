"""Replay harness for the live dictation path (docs/rust-port-harness.md).

A recording holds one real streaming session: the session's inputs (calls,
audio frames, clock readings), everything the session got back from the
outside (decoder results, decode-pool ``done()`` answers, decode timer
readings, emitter return values) and everything it sent out (typed edits,
commits, errors, finalize results).

Replaying feeds the same inputs and answers to a session implementation
(Python or Rust) and returns its output stream; two implementations are at
parity when the streams are byte-identical. Every decode runs on the
replay thread at the point the recording says it had finished, so a replay
is deterministic.

``Recorder`` wraps a live session's collaborators; ``replay`` drives a
session class from a recording. The recorder lives in
``utils/record_replay.py``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any

import numpy as np

from wldictate.transcriber import Word

FRAME = 512  # samples per capture frame (vad.FRAME_SAMPLES)
FIXTURES = Path(__file__).parent / "fixtures" / "replay"


def audio_sha(audio: np.ndarray) -> str:
    """Short digest of a float32 decode input (exact bytes)."""
    data = np.ascontiguousarray(audio, dtype=np.float32).tobytes()
    return hashlib.sha1(data).hexdigest()[:16]


def frame_of(pcm: np.ndarray, idx: int) -> np.ndarray:
    """Capture frame ``idx`` of int16 PCM as float32, as the recorder fed it."""
    return pcm[idx * FRAME : (idx + 1) * FRAME].astype(np.float32) / 32768.0


def words_json(words: list[Word]) -> list[list]:
    return [[w.text, w.start, w.end, w.prob] for w in words]


def words_of(rows: list[list]) -> list[Word]:
    return [Word(t, s, e, p) for t, s, e, p in rows]


# ── Recording ───────────────────────────────────────────────────────────────


class Recorder:
    """Collects one session's streams; the wrappers below write into it."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.events: list[dict] = []
        self.clock: list[float] = []
        self.timer: list[float] = []
        self.done: list[bool] = []
        self.results: list[str] = []  # per result() call: "ok" | "timeout"
        self.decodes: list[dict] = []
        self.jobs_ran: list[bool] = []
        self.out: list[list] = []

    def output(self, *item: Any) -> None:
        with self.lock:
            self.out.append(list(item))

    def save(self, path: Path, meta: dict, pcm: np.ndarray) -> None:
        streams = {
            k: getattr(self, k)
            for k in ("events", "clock", "timer", "done", "results", "decodes")
        }
        streams["jobs_ran"] = self.jobs_ran
        streams["out"] = self.out
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".json").write_text(
            json.dumps({"meta": meta, **streams}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        np.savez_compressed(path.with_suffix(".npz"), pcm=pcm)


class RecordingClock:
    def __init__(self, rec: Recorder, source: Callable[[], float] = time.monotonic):
        self._rec, self._source = rec, source

    def __call__(self) -> float:
        t = self._source()
        self._rec.clock.append(t)
        return t


class RecordingTimer:
    """Stands in for the ``time`` module inside ``wldictate.streaming``."""

    def __init__(self, rec: Recorder) -> None:
        self._rec = rec

    def monotonic(self) -> float:
        t = time.monotonic()
        with self._rec.lock:
            self._rec.timer.append(t)
        return t


class _RecFuture:
    def __init__(self, rec: Recorder, inner) -> None:
        self._rec, self._inner = rec, inner

    def done(self) -> bool:
        ans = self._inner.done()
        self._rec.done.append(ans)
        return ans

    def result(self, timeout: float | None = None):
        try:
            value = self._inner.result(timeout=timeout)
        except FutureTimeout:
            self._rec.results.append("timeout")
            raise
        except Exception:
            self._rec.results.append("ok")
            raise
        self._rec.results.append("ok")
        return value


def recording_pool(rec: Recorder):
    """Factory standing in for ``ThreadPoolExecutor`` in the session."""

    class RecordingPool:
        def __init__(self, *args, **kwargs) -> None:
            self._inner = ThreadPoolExecutor(*args, **kwargs)

        def submit(self, fn, *args, **kwargs):
            job = len(rec.jobs_ran)
            rec.jobs_ran.append(False)

            def run():
                rec.jobs_ran[job] = True
                return fn(*args, **kwargs)

            return _RecFuture(rec, self._inner.submit(run))

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            self._inner.shutdown(wait=wait, cancel_futures=cancel_futures)

    return RecordingPool


class RecordingTranscriber:
    def __init__(self, rec: Recorder, inner) -> None:
        self._rec, self._inner = rec, inner
        self.live_decodes = getattr(inner, "live_decodes", True)

    def transcribe(self, audio, *, final=False, prompt=None):
        entry = {
            "len": len(audio),
            "sha": audio_sha(audio),
            "final": final,
            "prompt": prompt,
        }
        with self._rec.lock:
            self._rec.decodes.append(entry)
        try:
            words = self._inner.transcribe(audio, final=final, prompt=prompt)
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"
            raise
        entry["words"] = words_json(words)
        return words


class RecordingEmitter:
    """Logs the session's emitter calls and their return values."""

    def __init__(self, rec: Recorder, inner, correcting: bool) -> None:
        self._rec, self._inner = rec, inner
        if correcting:
            self.begin_utterance = self._begin
            if hasattr(inner, "publish"):
                self.publish = self._publish

    def _begin(self, carry: bool = False) -> None:
        self._rec.output("begin", carry)
        self._inner.begin_utterance(carry)

    def _publish(self, text: str) -> None:
        self._rec.output("publish", text)
        self._inner.publish(text)

    def emit(self, text: str) -> bool:
        ok = self._inner.emit(text)
        self._rec.output("emit", text, ok)
        return ok

    def sync(self, text: str) -> bool:
        ok = self._inner.sync(text)
        self._rec.output("sync", text, ok)
        return ok


# ── Replay ──────────────────────────────────────────────────────────────────


class ReplayMismatch(AssertionError):
    pass


class _Stream:
    def __init__(self, name: str, values: list) -> None:
        self.name, self._values, self._i = name, values, 0

    def next(self):
        if self._i >= len(self._values):
            raise ReplayMismatch(f"{self.name}: more reads than recorded ({self._i})")
        v = self._values[self._i]
        self._i += 1
        return v

    def left(self) -> int:
        return len(self._values) - self._i


class _ReplayFuture:
    def __init__(self, pool: ReplayPool, job: int) -> None:
        self._pool, self._job = pool, job

    def done(self) -> bool:
        ans = self._pool.done.next()
        if ans:
            self._pool.run_until(self._job)
        return ans

    def result(self, timeout: float | None = None):
        if self._pool.results.next() == "timeout":
            raise FutureTimeout()
        self._pool.run_until(self._job)
        kind, value = self._pool.outcomes[self._job]
        if kind == "error":
            raise value
        return value


class ReplayPool:
    """Single-worker pool: jobs run in order, on the caller's thread, when
    the recording says they had finished."""

    def __init__(self, data: dict) -> None:
        self.done = _Stream("done", data["done"])
        self.results = _Stream("results", data["results"])
        self.ran = data["jobs_ran"]
        self.jobs: list[Callable[[], Any]] = []
        self.outcomes: dict[int, tuple[str, Any]] = {}
        self._next = 0

    def submit(self, fn, *args, **kwargs) -> _ReplayFuture:
        self.jobs.append(lambda: fn(*args, **kwargs))
        return _ReplayFuture(self, len(self.jobs) - 1)

    def run_until(self, job: int) -> None:
        while self._next <= job:
            i, self._next = self._next, self._next + 1
            try:
                self.outcomes[i] = ("ok", self.jobs[i]())
            except Exception as e:
                self.outcomes[i] = ("error", e)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        last = max((i for i, ran in enumerate(self.ran) if ran), default=-1)
        self.run_until(min(last, len(self.jobs) - 1))


class ReplayTranscriber:
    """Returns the recorded words, checking the input matches the recording.
    ``on_decode(audio, words)`` sees every decode (coverage parity)."""

    def __init__(self, data: dict, on_decode=None) -> None:
        self._decodes = _Stream("decodes", data["decodes"])
        self._on_decode = on_decode
        self.live_decodes = data["meta"].get("live_decodes", True)

    def transcribe(self, audio, *, final=False, prompt=None):
        rec = self._decodes.next()
        got = {
            "len": len(audio),
            "sha": audio_sha(audio),
            "final": final,
            "prompt": prompt,
        }
        want = {k: rec[k] for k in got}
        if got != want:
            raise ReplayMismatch(f"decode input differs: {got} != {want}")
        if "error" in rec:
            raise RuntimeError(rec["error"])
        words = words_of(rec["words"])
        if self._on_decode is not None:
            self._on_decode(audio, words)
        return words


class ReplayEmitter:
    def __init__(self, data: dict, out: list, correcting: bool) -> None:
        self._ret = _Stream(
            "emitter returns", [o[2] for o in data["out"] if o[0] in ("emit", "sync")]
        )
        self._out = out
        if correcting:
            self.begin_utterance = lambda carry=False: out.append(["begin", carry])
            if data["meta"].get("publish", True):
                self.publish = lambda text: out.append(["publish", text])

    def emit(self, text: str) -> bool:
        ok = self._ret.next()
        self._out.append(["emit", text, ok])
        return ok

    def sync(self, text: str) -> bool:
        ok = self._ret.next()
        self._out.append(["sync", text, ok])
        return ok


class _ReplayTime:
    def __init__(self, timer: _Stream) -> None:
        self._timer = timer

    def monotonic(self) -> float:
        return self._timer.next()


_RESTORE: list[tuple[Any, str, Any]] = []


def patch_module(module, pool_factory, timer) -> None:
    """Point ``module``'s pool and clock at the replay's; ``replay``
    restores them when it returns."""
    for attr, value in (("ThreadPoolExecutor", pool_factory), ("time", timer)):
        _RESTORE.append((module, attr, getattr(module, attr)))
        setattr(module, attr, value)


def load(name: str) -> tuple[dict, np.ndarray]:
    base = FIXTURES / name
    data = json.loads(base.with_suffix(".json").read_text(encoding="utf-8"))
    pcm = np.load(base.with_suffix(".npz"))["pcm"]
    return data, pcm


def replay(
    data: dict,
    pcm: np.ndarray,
    make_session: Callable[..., Any],
    on_decode=None,
) -> list[list]:
    """Drive a session from a recording; return its output stream.

    ``make_session(transcriber, formatter, emitter, pool_factory, timer,
    **kwargs)`` builds the implementation under test.
    """
    from wldictate.textproc import TextFormatter

    meta = data["meta"]
    out: list[list] = []
    clock = _Stream("clock", data["clock"])
    pool = ReplayPool(data)
    try:
        session = make_session(
            ReplayTranscriber(data, on_decode),
            TextFormatter(**meta["formatter"]),
            ReplayEmitter(data, out, meta["session"].get("correcting", False)),
            lambda *a, **k: pool,
            _ReplayTime(_Stream("timer", data["timer"])),
            on_commit=lambda text: out.append(["commit", text]),
            on_error=lambda msg: out.append(["error", msg]),
            clock=clock.next,
            **meta["session"],
        )
        for ev in data["events"]:
            _apply(session, ev, pcm, out)
    finally:
        while _RESTORE:
            module, attr, value = _RESTORE.pop()
            setattr(module, attr, value)
    for name, stream in (
        ("clock", clock),
        ("done", pool.done),
        ("results", pool.results),
    ):
        if stream.left():
            raise ReplayMismatch(f"{name}: {stream.left()} recorded reads never made")
    return out


def _apply(session, ev: dict, pcm: np.ndarray, out: list) -> None:
    op = ev["op"]
    if op == "feed":
        session.feed([frame_of(pcm, i) for i in ev["frames"]])
    elif op == "start_utterance":
        session.start_utterance(carry=ev["carry"])
    elif op == "finalize":
        out.append(["finalize", session.finalize()])
    else:  # tick, speculate_final, cancel_speculation, discard_pending_period, stop
        getattr(session, op)()


def python_session(transcriber, formatter, emitter, pool_factory, timer, **kwargs):
    """The Python ``StreamingSession`` with the replay pool and timer."""
    from tests.py_reference import streaming

    patch_module(streaming, pool_factory, timer)
    return streaming.StreamingSession(transcriber, formatter, emitter, **kwargs)
