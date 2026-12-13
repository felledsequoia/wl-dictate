"""Hands-free mode: wake listener, stop phrase (spotter + ASR command),
phrase stripping, and the session ending itself on a voice stop."""

from __future__ import annotations

import threading

import numpy as np
import pytest

import wldictate.worker as worker
from wldictate.config import Config
from wldictate.emitter import CorrectingEmitter
from wldictate.handsfree import (
    STOP_KEY,
    WAKE_KEY,
    HandsFreeController,
    WakeListener,
    normalize_phrase,
    strip_trailing_phrase,
)
from wldictate.textproc import TextFormatter
from wldictate.transcriber import FakeTranscriber, Word

from test_contextual_session import ScreenDevice


FRAME = 512


# ── Phrase helpers ───────────────────────────────────────────────────────────


def test_normalize_phrase():
    assert normalize_phrase("  Hey, Dictate! ") == "hey dictate"
    assert normalize_phrase("123 ...") == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (" Hello world. Stop dictation.", " Hello world."),
        ("Stop dictation.", ""),
        (" Hello. Dop dictation.", " Hello."),  # ASR slip still recognised
        (" Hello. Stop tactic.", " Hello."),
        (" I like green apples.", None),  # tail is not the phrase: keep
        ("dictation", None),  # fewer words than the phrase
    ],
)
def test_strip_trailing_phrase(text, expected):
    assert strip_trailing_phrase(text, "stop dictation") == expected


# ── Stop phrase routing ──────────────────────────────────────────────────────


def _speak(emitter: CorrectingEmitter, formatter: TextFormatter, raw: str) -> str:
    emitter.begin_utterance()
    formatter.on_utterance_start()
    text = formatter.format_delta(raw) + formatter.end_utterance()
    assert emitter.sync(text)
    return text


def test_stop_phrase_as_whole_utterance_is_a_command():
    device = ScreenDevice()
    emitter, formatter = CorrectingEmitter(device), TextFormatter()
    _speak(emitter, formatter, " keep this.")
    final = _speak(emitter, formatter, " stop dictation.")
    action = worker._handle_final(
        final, emitter, formatter, None, stop_phrase="stop dictation"
    )
    assert action == "stop"
    assert device.screen.strip() == "Keep this."


def test_stop_phrase_disabled_types_normally():
    device = ScreenDevice()
    emitter, formatter = CorrectingEmitter(device), TextFormatter()
    final = _speak(emitter, formatter, " stop dictation.")
    assert worker._handle_final(final, emitter, formatter, None, stop_phrase="") is None
    assert "Stop dictation." in device.screen


def test_spotted_stop_erases_only_the_phrase():
    device = ScreenDevice()
    emitter, formatter = CorrectingEmitter(device), TextFormatter()
    final = _speak(emitter, formatter, " send the report. stop dictation.")
    worker._finish_voice_stop(final, emitter, formatter, None, "stop dictation", False)
    assert device.screen == "Send the report."


# ── Session ends itself on a spotted stop phrase ─────────────────────────────


class FakeSource:
    """Capture stand-in: loud 'speech' frames, then silence."""

    sample_rate_in = 16000

    def __init__(self, speech_frames: int, total_frames: int) -> None:
        tone = 0.3 * np.sin(np.linspace(0, 200 * np.pi, FRAME)).astype(np.float32)
        self.frames = [
            tone if i < speech_frames else np.zeros(FRAME, np.float32)
            for i in range(total_frames)
        ]
        self.consumed = 0

    def get_frames(self, timeout=0.1):
        while self.consumed < len(self.frames):
            self.consumed += 1
            yield self.frames[self.consumed - 1]
            if self.consumed % 8 == 0:
                return  # hand control back to the loop like real batches
        threading.Event().wait(timeout)

    def take_dropped(self):
        return 0


class FakeCaptures:
    def __init__(self, source):
        self.source = source
        self.flush_args = []

    def acquire(self, device, device_name=None, *, flush=True):
        self.flush_args.append(flush)
        return self.source

    def release(self):
        pass

    def invalidate(self):
        pass


class FakeSpotStream:
    def __init__(self, fire_at: int, key: str) -> None:
        self.fire_at, self.key, self.n = fire_at, key, 0

    def feed(self, frame):
        self.n += 1
        return self.key if self.n == self.fire_at else None


class FakeSpotter:
    def __init__(self, fire_at: int, key: str = STOP_KEY) -> None:
        self.fire_at, self.key, self.streams = fire_at, key, []

    def has(self, key):
        return True

    def new_stream(self):
        stream = FakeSpotStream(self.fire_at, self.key)
        self.streams.append(stream)
        return stream


def _run_voice_stop_session(monkeypatch, spoken: str):
    device = ScreenDevice()
    monkeypatch.setattr(
        worker, "make_emitter", lambda *a, **k: CorrectingEmitter(device)
    )
    events = []
    monkeypatch.setattr(worker, "_emit", lambda ev, **k: events.append(ev))
    cfg = Config()
    cfg.vad.backend = "energy"
    cfg.typing.mode = "correcting"
    words = [
        Word(f" {w}", i * 0.2, i * 0.2 + 0.2) for i, w in enumerate(spoken.split())
    ]
    source = FakeSource(speech_frames=60, total_frames=400)
    stop = threading.Event()
    timer = threading.Timer(10.0, stop.set)  # safety net only
    timer.start()
    try:
        worker._run_session(
            cfg,
            FakeTranscriber([words]),
            FakeCaptures(source),
            None,
            None,
            stop,
            spotter=FakeSpotter(fire_at=50),
        )
    finally:
        timer.cancel()
    return device, events, source, stop


def test_session_stops_itself_and_erases_spotted_phrase(monkeypatch):
    device, events, source, stop = _run_voice_stop_session(
        monkeypatch, "Send it now. Stop dictation."
    )
    assert not stop.is_set(), "session must end on the phrase, not the timer"
    assert "voice_stop" in events and events[-1] == "stopped"
    assert device.screen.strip() == "Send it now."
    assert source.consumed < len(source.frames)  # stopped early


def test_session_stops_on_asr_command_without_spotter(monkeypatch):
    device = ScreenDevice()
    monkeypatch.setattr(
        worker, "make_emitter", lambda *a, **k: CorrectingEmitter(device)
    )
    events = []
    monkeypatch.setattr(worker, "_emit", lambda ev, **k: events.append(ev))
    cfg = Config()
    cfg.vad.backend = "energy"
    cfg.typing.mode = "correcting"
    words = [Word(" Stop", 0.0, 0.3), Word(" dictation.", 0.3, 0.8)]
    source = FakeSource(speech_frames=40, total_frames=400)
    stop = threading.Event()
    timer = threading.Timer(10.0, stop.set)
    timer.start()
    try:
        worker._run_session(
            cfg, FakeTranscriber([words]), FakeCaptures(source), None, None, stop
        )
    finally:
        timer.cancel()
    assert not stop.is_set()
    assert "voice_stop" in events
    assert device.screen.strip() == ""  # command and its held stop erased


def test_wake_start_keeps_queued_audio(monkeypatch):
    monkeypatch.setattr(
        worker, "make_emitter", lambda *a, **k: CorrectingEmitter(ScreenDevice())
    )
    monkeypatch.setattr(worker, "_emit", lambda ev, **k: None)
    cfg = Config()
    cfg.vad.backend = "energy"
    captures = FakeCaptures(FakeSource(0, 10))
    stop = threading.Event()
    stop.set()
    worker._run_session(
        cfg, FakeTranscriber([[]]), captures, None, None, stop, keep_buffer=True
    )
    worker._run_session(cfg, FakeTranscriber([[]]), captures, None, None, stop)
    assert captures.flush_args == [False, True]


# ── Wake listener / controller ───────────────────────────────────────────────


def _wait(cond, timeout=3.0):
    evt = threading.Event()
    for _ in range(int(timeout / 0.01)):
        if cond():
            return True
        evt.wait(0.01)
    return False


def test_wake_listener_fires_and_stops_consuming():
    source = FakeSource(speech_frames=0, total_frames=100)
    woke = []
    listener = WakeListener(
        FakeSpotter(5, WAKE_KEY), lambda: source, lambda: woke.append(1), lambda m: None
    )
    listener.start()
    assert _wait(lambda: woke)
    assert _wait(lambda: not listener.running)
    assert source.consumed == 5  # audio after the wake phrase stays queued


def test_wake_listener_ignores_stop_phrase():
    source = FakeSource(speech_frames=0, total_frames=30)
    woke = []
    listener = WakeListener(
        FakeSpotter(3, STOP_KEY), lambda: source, lambda: woke.append(1), lambda m: None
    )
    listener.start()
    assert _wait(lambda: source.consumed == 30)
    listener.stop()
    assert not woke


def test_wake_listener_mic_failure_backs_off():
    errors = []

    def broken():
        raise OSError("no mic")

    listener = WakeListener(
        FakeSpotter(1, WAKE_KEY), broken, lambda: None, errors.append
    )
    listener.start()
    assert _wait(lambda: errors and not listener.running)
    listener.start()  # within the retry window: no second attempt
    assert len(errors) == 1


def test_controller_reports_wake_once_and_disables():
    cfg = Config().hands_free
    cfg.wake_word = True
    source = FakeSource(speech_frames=0, total_frames=50)
    wakes = []
    ctl = HandsFreeController(
        cfg,
        lambda: source,
        lambda: wakes.append(1),
        log=lambda m: None,
        error=lambda m: None,
    )
    ctl.spotter = FakeSpotter(4, WAKE_KEY)
    ctl.idle_tick()
    assert _wait(lambda: wakes)
    assert ctl.pause() is True  # start right after the wake keeps audio
    assert ctl.pause() is False  # one start per wake
    assert ctl.session_spotter() is ctl.spotter
    ctl.set_enabled(False)
    assert ctl.session_spotter() is None and cfg.wake_word is False
    ctl.idle_tick()  # disabled: no listener restart
    assert not ctl._listener.running
