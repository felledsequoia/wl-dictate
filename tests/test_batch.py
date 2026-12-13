"""Whole-recording (parakeet) engine: splitting, formatting, session flow."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from wldictate import batch, worker
from wldictate.batch import format_transcript, run_batch_session, split_long
from wldictate.config import Config

SR = 16000


def _tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_split_long_keeps_short_audio_whole():
    audio = _tone(30)
    chunks = split_long(audio, max_s=120)
    assert len(chunks) == 1 and len(chunks[0]) == len(audio)


def test_split_long_cuts_in_the_pause():
    pause = np.zeros(SR, np.float32)
    audio = np.concatenate([_tone(9.0), pause, _tone(6.0)])  # pause at 9-10 s
    chunks = split_long(audio, max_s=12, search_s=5)
    assert len(chunks) == 2
    assert 9 * SR <= len(chunks[0]) <= 10 * SR
    assert sum(len(c) for c in chunks) == len(audio)  # nothing lost


def test_format_transcript_spacing_and_decimals():
    cfg = Config()
    assert format_transcript("it costs $3.5 today.", cfg) == "It costs $3.5 today. "
    assert format_transcript("", cfg) == ""


class _FakeVad:
    def __init__(self, speech: bool) -> None:
        self._p = 0.9 if speech else 0.0

    def prob(self, frame) -> float:
        return self._p


class _FakeCapture:
    def __init__(self, audio: np.ndarray, stop: threading.Event) -> None:
        self._frames = [audio[i : i + 512] for i in range(0, len(audio) - 511, 512)]
        self._stop = stop

    def get_frames(self, timeout: float = 0.1):
        batch_, self._frames = self._frames[:50], self._frames[50:]
        if not self._frames:
            self._stop.set()
        yield from batch_

    def take_dropped(self) -> int:
        return 0


class _FakeManager:
    def __init__(self, capture) -> None:
        self.capture = capture
        self.released = self.invalidated = False

    def acquire(self, device, name):
        return self.capture

    def release(self) -> None:
        self.released = True

    def invalidate(self) -> None:
        self.invalidated = True


class _FakeParakeet:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[int] = []

    def recognize(self, audio: np.ndarray) -> str:
        self.calls.append(len(audio))
        return self.text


def _run(monkeypatch, *, speech: bool, text: str = "hello there."):
    monkeypatch.setenv("WL_DICTATE_EMIT", "null")
    monkeypatch.setattr(batch, "make_vad", lambda backend: _FakeVad(speech))
    stop = threading.Event()
    manager = _FakeManager(_FakeCapture(_tone(2.0), stop))
    model = _FakeParakeet(text)
    events: list[tuple[str, dict]] = []
    run_batch_session(
        Config(),
        model,
        manager,
        None,
        None,
        stop,
        lambda ev, **kw: events.append((ev, kw)),
    )
    return events, model, manager


def test_session_decodes_whole_recording_once(monkeypatch):
    events, model, manager = _run(monkeypatch, speech=True)
    names = [e for e, _ in events]
    assert names[0] == "listening" and names[-1] == "stopped"
    assert ("commit", {"text": "Hello there. "}) in events
    assert len(model.calls) == 1 and model.calls[0] >= 1.9 * SR
    assert manager.released and not manager.invalidated


def test_session_without_speech_types_nothing(monkeypatch):
    events, model, _ = _run(monkeypatch, speech=False)
    assert model.calls == []
    assert not any(e == "commit" for e, _ in events)
    assert events[-1][0] == "stopped"


def test_session_reports_decode_failure(monkeypatch):
    def boom(audio):
        raise RuntimeError("decoder exploded")

    monkeypatch.setenv("WL_DICTATE_EMIT", "null")
    monkeypatch.setattr(batch, "make_vad", lambda backend: _FakeVad(True))
    stop = threading.Event()
    model = _FakeParakeet("x")
    model.recognize = boom
    events: list = []
    run_batch_session(
        Config(),
        model,
        _FakeManager(_FakeCapture(_tone(1.0), stop)),
        None,
        None,
        stop,
        lambda ev, **kw: events.append((ev, kw)),
    )
    assert any(e == "error" and "decoder exploded" in kw["msg"] for e, kw in events)
    assert events[-1][0] == "stopped"


def test_engine_default_and_validation():
    assert Config().engine == "parakeet"
    for engine in ("whisper", "parakeet-batch"):
        assert Config.from_dict({"engine": engine}).engine == engine
    bad = Config.from_dict({"engine": "vosk"})
    assert bad.engine == "parakeet" and any("engine" in w for w in bad.warnings)
    assert (
        Config.from_dict(Config().to_dict()).parakeet_model == Config().parakeet_model
    )


def test_parakeet_session_gets_decode_budget():
    batch_cfg = Config.from_dict({"engine": "parakeet-batch"})
    assert worker.session_join_timeout(batch_cfg) > worker.session_join_timeout(
        Config()
    )


class _Loaded:
    device = "cpu"

    def warmup(self) -> float:
        return 0.0


@pytest.mark.parametrize("engine", ["parakeet", "parakeet-batch"])
def test_parakeet_load_failure_falls_back_to_whisper(monkeypatch, engine):
    def fail(cfg):
        raise ImportError("no onnx_asr")

    monkeypatch.setattr(worker, "_load_parakeet", fail)
    monkeypatch.setattr(worker, "_load_whisper", lambda cfg: _Loaded())
    monkeypatch.setattr(worker, "_emit", lambda *a, **k: None)
    transcriber, loaded = worker._load_engine(Config.from_dict({"engine": engine}))
    assert loaded == "whisper" and isinstance(transcriber, _Loaded)


@pytest.mark.parametrize("engine", ["parakeet", "parakeet-batch", "whisper"])
def test_total_load_failure_returns_none(monkeypatch, engine):
    def fail(cfg):
        raise RuntimeError("nope")

    monkeypatch.setattr(worker, "_load_parakeet", fail)
    monkeypatch.setattr(worker, "_load_whisper", fail)
    monkeypatch.setattr(worker, "_emit", lambda *a, **k: None)
    assert worker._load_engine(Config.from_dict({"engine": engine}))[0] is None
