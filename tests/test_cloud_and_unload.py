"""Cloud fallback engine, idle model unload, and the new config/IPC keys."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

import wldictate.worker as worker
from wldictate import ipc
from wldictate.cloud import CloudTranscriber, encode_wav, make_cloud_transcriber, text_to_words
from wldictate.config import Config
from wldictate.model_holder import ManagedTranscriber
from wldictate.transcriber import FakeTranscriber, Word

SR = 16000


# ── Cloud transcriber ────────────────────────────────────────────────────────


class FakeTranscriptions:
    def __init__(self, reply="Hello, world."):
        self.reply = reply
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return type("R", (), {"text": self.reply})()


class FakeClient:
    def __init__(self, reply="Hello, world."):
        self.audio = type("A", (), {})()
        self.audio.transcriptions = FakeTranscriptions(reply)


def test_encode_wav_roundtrip():
    audio = np.linspace(-1, 1, SR, dtype=np.float32)
    with wave.open(io.BytesIO(encode_wav(audio))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (SR, 1, 2)
        assert w.getnframes() == SR


def test_text_to_words_keeps_punctuation_and_spans_audio():
    words = text_to_words("Hello, world.", 2.0)
    assert [w.text for w in words] == [" Hello,", " world."]
    assert words[0].start == 0.0 and words[-1].end == pytest.approx(2.0)
    assert text_to_words("   ", 1.0) == []


def test_cloud_transcribe_sends_one_wav_request():
    client = FakeClient()
    t = CloudTranscriber("https://x/v1", "whisper-large-v3-turbo", "k", language="en",
                         client=client)
    words = t.transcribe(np.zeros(SR, np.float32), final=True, prompt="ctx")
    call = client.audio.transcriptions.calls[0]
    assert call["model"] == "whisper-large-v3-turbo"
    assert call["language"] == "en" and call["prompt"] == "ctx"
    assert call["file"][0] == "audio.wav" and call["file"][1][:4] == b"RIFF"
    assert "".join(w.text for w in words) == " Hello, world."
    assert t.live_decodes is False
    assert t.transcribe(np.zeros(0, np.float32)) == []  # no request for nothing
    assert len(client.audio.transcriptions.calls) == 1


def test_cloud_recognize_chunks_long_audio(monkeypatch):
    monkeypatch.setattr("wldictate.cloud.CLOUD_CHUNK_S", 1.0)
    client = FakeClient("part")
    t = CloudTranscriber("u", "m", "k", client=client)
    assert t.recognize(np.zeros(int(2.5 * SR), np.float32)) == "part part part"


def test_make_cloud_transcriber_needs_a_key(monkeypatch, tmp_path):
    cfg = Config().cloud
    cfg.api_key_file = str(tmp_path / "missing.key")
    monkeypatch.delenv(cfg.api_key_env, raising=False)
    assert make_cloud_transcriber(cfg) is None


# ── Engine selection ─────────────────────────────────────────────────────────


@pytest.fixture
def quiet(monkeypatch):
    logs = []
    monkeypatch.setattr(worker, "_log", logs.append)
    return logs


def _cfg(tmp_path, monkeypatch, *, key: bool):
    cfg = Config()
    key_file = tmp_path / "groq.key"
    if key:
        key_file.write_text("gsk-test\n")
    cfg.cloud.api_key_file = str(key_file)
    monkeypatch.delenv(cfg.cloud.api_key_env, raising=False)
    return cfg


def test_no_gpu_with_key_picks_cloud(monkeypatch, tmp_path, quiet):
    monkeypatch.setattr("wldictate.hardware.cuda_available", lambda: False)
    assert worker._pick_engine(_cfg(tmp_path, monkeypatch, key=True)) == "cloud"


def test_no_gpu_without_key_stays_local(monkeypatch, tmp_path, quiet):
    monkeypatch.setattr("wldictate.hardware.cuda_available", lambda: False)
    assert worker._pick_engine(_cfg(tmp_path, monkeypatch, key=False)) == "parakeet"
    assert any("cloud fallback" in m for m in quiet)


def test_gpu_present_stays_local(monkeypatch, tmp_path, quiet):
    monkeypatch.setattr("wldictate.hardware.cuda_available", lambda: True)
    assert worker._pick_engine(_cfg(tmp_path, monkeypatch, key=True)) == "parakeet"


def test_pinned_device_or_fallback_off_stays_local(monkeypatch, tmp_path, quiet):
    monkeypatch.setattr("wldictate.hardware.cuda_available", lambda: False)
    cfg = _cfg(tmp_path, monkeypatch, key=True)
    cfg.device = "cpu"
    assert worker._pick_engine(cfg) == "parakeet"
    cfg.device, cfg.cloud.fallback = "auto", False
    assert worker._pick_engine(cfg) == "parakeet"
    cfg.engine = "cloud"  # explicit engine always wins
    assert worker._pick_engine(cfg) == "cloud"


def test_cloud_engine_without_key_falls_back_to_local(monkeypatch, tmp_path, quiet):
    cfg = _cfg(tmp_path, monkeypatch, key=False)
    cfg.engine = "cloud"
    errors = []
    monkeypatch.setattr(worker, "_emit", lambda ev, **k: errors.append(k.get("msg")))
    fake = FakeTranscriber([[]])
    fake.warmup = lambda: 0.0
    fake.device = "cpu"
    monkeypatch.setattr(worker, "_load_parakeet", lambda c: fake)
    transcriber, engine = worker._load_engine(cfg)
    assert transcriber is fake and engine == "parakeet"
    assert any("cloud transcription unavailable" in (m or "") for m in errors)


# ── Idle unload ──────────────────────────────────────────────────────────────


def test_managed_transcriber_unloads_when_idle_and_reloads_on_use():
    loads = []

    def loader():
        loads.append(1)
        return FakeTranscriber([[Word(" hi", 0, 1)]])

    m = ManagedTranscriber(loader, idle_unload_s=60.0)
    m.adopt(loader())
    assert m.loaded and len(loads) == 1
    assert not m.maybe_unload()  # not idle yet
    assert m.maybe_unload(now=m._last_used + 61.0)
    assert not m.loaded and m.device == "unloaded"
    assert [w.text for w in m.transcribe(np.zeros(SR, np.float32))] == [" hi"]
    assert m.loaded and len(loads) == 2


def test_managed_transcriber_never_unloads_when_disabled():
    m = ManagedTranscriber(lambda: FakeTranscriber([[]]), idle_unload_s=0.0)
    m.adopt(FakeTranscriber([[]]))
    assert not m.maybe_unload(now=1e12)
    assert m.loaded


# ── Config / IPC ─────────────────────────────────────────────────────────────


def test_config_new_sections_roundtrip_and_validate():
    cfg = Config.from_dict({
        "engine": "cloud",
        "model_idle_unload_s": 900,
        "hands_free": {"wake_word": True, "wake_phrase": "okay computer",
                       "wake_threshold": 7.0},
        "cloud": {"model": "whisper-1", "timeout_s": 500},
    })
    assert cfg.engine == "cloud" and cfg.model_idle_unload_s == 900.0
    assert cfg.hands_free.wake_word and cfg.hands_free.wake_phrase == "okay computer"
    assert cfg.hands_free.wake_threshold == 0.15  # out of range -> default
    assert cfg.cloud.model == "whisper-1" and cfg.cloud.timeout_s == 10.0
    again = Config.from_dict(cfg.to_dict())
    assert again.hands_free == cfg.hands_free and again.cloud == cfg.cloud
    assert not [w for w in again.warnings if "unknown" in w]


def test_config_rejects_wordless_phrases():
    cfg = Config.from_dict({"hands_free": {"wake_phrase": "!!", "stop_phrase": "42"}})
    assert cfg.hands_free.wake_phrase == "hey dictate"
    assert cfg.hands_free.stop_phrase == ""


def test_ipc_wake_commands_and_events():
    assert ipc.parse_command('{"cmd": "wake_on"}').cmd == "wake_on"
    assert ipc.parse_command('{"cmd": "wake_off"}').cmd == "wake_off"
    assert ipc.parse_event('{"ev": "wake"}').ev == "wake"
    assert ipc.parse_event('{"ev": "voice_stop"}').ev == "voice_stop"
