"""Hands-free control: wake phrase ("hey dictate") and stop phrase
("stop dictation") via open-vocabulary keyword spotting.

Engine: sherpa-onnx keyword spotter with the 3.3M-parameter GigaSpeech
zipformer (int8, ~5 MB, CPU). Chosen over openWakeWord because openWakeWord
ships no "hey dictate" model (it needs a custom-trained model per phrase),
while this spotter takes any English phrase as text. Measured on synthetic
clips (5 piper voices x 3 speeds + espeak) and 12.7 min of LibriSpeech:
"hey dictate" 29/34 detected, "stop dictation" 17/17, 0 false fires on
near-miss sentences and on the LibriSpeech speech; ~2 % of one CPU core.

The model is downloaded once (17.6 MB archive, SHA-256 pinned) into the XDG
cache the first time hands-free mode is used.

Phrase text handling, BPE tokenization of the keywords and spotting run in
Rust (``wldictate-core::handsfree`` / ``spm``, ``wldictate-io::kws``): the
spotter is sherpa-onnx's C API (``libsherpa-onnx-c-api.so`` from the same
wheel / add-on), so neither the ``sherpa_onnx`` Python module nor
``sentencepiece`` is imported. Model download, the wake listener thread and
the controller stay here until the worker moves (step 5).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Iterator, Protocol

import numpy as np
from wldictate_native import KeywordSpotterCore, hf_keywords_text, hf_usable_phrases
from wldictate_native import hf_normalize_phrase as normalize_phrase
from wldictate_native import hf_strip_trailing_phrase as strip_trailing_phrase

KWS_MODEL_NAME = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
KWS_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/"
    f"{KWS_MODEL_NAME}.tar.bz2"
)
KWS_MODEL_SHA256 = "f170013b4716e41b62b9bfd809687c207cef798ef9bc6534d524e17af9b6561a"
_MODEL_STEM = "epoch-12-avg-2-chunk-16-left-64.int8.onnx"
KWS_MODEL_FILES = (
    "tokens.txt",
    "bpe.model",
    f"encoder-{_MODEL_STEM}",
    f"decoder-{_MODEL_STEM}",
    f"joiner-{_MODEL_STEM}",
)
_DOWNLOAD_TIMEOUT_S = 10.0  # per socket operation
_DOWNLOAD_ATTEMPTS = 3
_CHUNK_BYTES = 1 << 16

WAKE_KEY = "WAKE"
STOP_KEY = "STOP"
_C_API = "libsherpa-onnx-c-api.so"

__all__ = ["normalize_phrase", "strip_trailing_phrase"]


class HandsFreeUnavailable(RuntimeError):
    """Keyword spotting cannot run (missing package, model, bad phrase)."""


# ── Model files ──────────────────────────────────────────────────────────────


def cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(base) / "wl-dictate" / "kws"


def model_dir() -> Path:
    return cache_dir() / KWS_MODEL_NAME


def _model_present(path: Path) -> bool:
    return all((path / name).is_file() for name in KWS_MODEL_FILES)


def ensure_model(log: Callable[[str], None] = lambda _m: None) -> Path:
    """Return the model directory, downloading it once if needed."""
    target = model_dir()
    if _model_present(target):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    log(f"downloading wake-word model ({KWS_MODEL_NAME}, 17.6 MB)...")
    last: Exception | None = None
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        try:
            archive = _download(target.parent)
            try:
                _extract(archive, target)
            finally:
                archive.unlink(missing_ok=True)
            return target
        except (OSError, HandsFreeUnavailable, tarfile.TarError) as e:
            last = e
            log(f"wake-word model download failed (attempt {attempt + 1}): {e}")
            time.sleep(min(8.0, 2.0**attempt))
    raise HandsFreeUnavailable(f"wake-word model download failed: {last}")


def _download(dest_dir: Path) -> Path:
    fd, tmp = tempfile.mkstemp(suffix=".tar.bz2", dir=dest_dir)
    digest = hashlib.sha256()
    try:
        with (
            os.fdopen(fd, "wb") as out,
            urllib.request.urlopen(KWS_MODEL_URL, timeout=_DOWNLOAD_TIMEOUT_S) as resp,
        ):
            while chunk := resp.read(_CHUNK_BYTES):
                digest.update(chunk)
                out.write(chunk)
    except BaseException:
        os.unlink(tmp)
        raise
    if digest.hexdigest() != KWS_MODEL_SHA256:
        os.unlink(tmp)
        raise HandsFreeUnavailable("wake-word model checksum mismatch")
    return Path(tmp)


def _extract(archive: Path, target: Path) -> None:
    """Copy only the needed files (by exact name; no path traversal)."""
    staging = Path(tempfile.mkdtemp(dir=target.parent))
    try:
        with tarfile.open(archive, "r:bz2") as tar:
            for name in KWS_MODEL_FILES:
                member = tar.getmember(f"{KWS_MODEL_NAME}/{name}")
                src = tar.extractfile(member)
                if src is None:
                    raise HandsFreeUnavailable(f"archive entry {name} is not a file")
                with src, open(staging / name, "wb") as dst:
                    while chunk := src.read(_CHUNK_BYTES):
                        dst.write(chunk)
        if target.exists():
            for old in target.iterdir():
                old.unlink()
            target.rmdir()
        staging.rename(target)
    except BaseException:
        for leftover in staging.glob("*"):
            leftover.unlink()
        staging.rmdir()
        raise


# ── Spotting ─────────────────────────────────────────────────────────────────


def _sherpa_lib() -> Path:
    """The sherpa-onnx C API library of the installed wheel / add-on."""
    spec = importlib.util.find_spec("sherpa_onnx")
    if spec is None or not spec.submodule_search_locations:
        raise HandsFreeUnavailable(
            "sherpa-onnx is not installed (no module 'sherpa_onnx')"
        )
    lib = Path(spec.submodule_search_locations[0]) / "lib" / _C_API
    if not lib.is_file():
        raise HandsFreeUnavailable(f"sherpa-onnx is not installed ({lib} missing)")
    return lib


def _keywords_text(model: Path, phrases: dict[str, str]) -> str | None:
    """Keywords-file text for the usable phrases; None when there are none."""
    usable = hf_usable_phrases(list(phrases.items()))
    if not usable:
        return None
    return hf_keywords_text(model / "bpe.model", usable)


class SpotStream:
    """Per-audio-stream spotting state (one per session / listener run)."""

    def __init__(self, stream) -> None:
        self._stream = stream

    def feed(self, frame: np.ndarray) -> str | None:
        """Feed one 16 kHz float32 frame; return a keyword key on a hit."""
        return self._stream.feed(np.ascontiguousarray(frame, dtype=np.float32))


class PhraseSpotter:
    """Spots a fixed set of phrases: {key: "lower case phrase"}."""

    def __init__(
        self, model: Path, phrases: dict[str, str], threshold: float, score: float
    ) -> None:
        lib = _sherpa_lib()
        keywords = _keywords_text(model, phrases)
        if keywords is None:
            raise HandsFreeUnavailable("no usable wake/stop phrase configured")
        self.phrases = dict(hf_usable_phrases(list(phrases.items())))
        try:
            self._spotter = KeywordSpotterCore(
                lib,
                model / "tokens.txt",
                model / KWS_MODEL_FILES[2],
                model / KWS_MODEL_FILES[3],
                model / KWS_MODEL_FILES[4],
                keywords,
                threshold,
                score,
            )
        except (RuntimeError, ValueError, OSError) as e:
            raise HandsFreeUnavailable(f"keyword spotter failed to load: {e}") from e

    def has(self, key: str) -> bool:
        return key in self.phrases

    def new_stream(self) -> SpotStream:
        return SpotStream(self._spotter.create_stream())


def build_spotter(cfg, log: Callable[[str], None]) -> PhraseSpotter:
    """Download (once) the engine and model, and load a spotter for the
    configured phrases."""
    from .addon_setup import ensure_handsfree
    from .addons import AddOnError

    try:
        ensure_handsfree(log)  # binary: the engine is an on-demand add-on
    except (AddOnError, OSError) as e:
        raise HandsFreeUnavailable(f"wake word engine download failed: {e}") from e
    model = ensure_model(log)
    phrases = {WAKE_KEY: cfg.wake_phrase, STOP_KEY: cfg.stop_phrase}
    return PhraseSpotter(model, phrases, cfg.wake_threshold, cfg.wake_score)


# ── Wake listener ────────────────────────────────────────────────────────────


class _FrameSource(Protocol):
    def get_frames(self, timeout: float = 0.1) -> Iterator[np.ndarray]: ...


#: After a failed mic open, wait this long before the listener retries.
LISTENER_RETRY_S = 5.0
_LISTENER_JOIN_S = 2.0


class WakeListener:
    """Background thread: listen for the wake phrase while not dictating.

    It stops consuming audio the moment the phrase is spotted, so speech
    right after "hey dictate" stays queued in the capture for the session.
    """

    def __init__(
        self,
        spotter: PhraseSpotter,
        acquire: Callable[[], _FrameSource],
        on_wake: Callable[[], None],
        on_error: Callable[[str], None],
    ) -> None:
        self._spotter = spotter
        self._acquire = acquire
        self._on_wake = on_wake
        self._on_error = on_error
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._failed_at = -LISTENER_RETRY_S
        self.woke_at = -1e9

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running or time.monotonic() - self._failed_at < LISTENER_RETRY_S:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="wake-listener"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_LISTENER_JOIN_S)
            self._thread = None

    def _run(self) -> None:
        try:
            source = self._acquire()
        except Exception as e:
            self._failed_at = time.monotonic()
            self._on_error(f"wake listener could not open the microphone: {e}")
            return
        stream = self._spotter.new_stream()
        while not self._stop.is_set():
            for frame in source.get_frames(timeout=0.1):
                if stream.feed(frame) == WAKE_KEY:
                    self.woke_at = time.monotonic()
                    self._on_wake()
                    return
                if self._stop.is_set():
                    return


#: A failed spotter build (offline, bad phrase) is retried this much later.
PREPARE_RETRY_S = 60.0
#: A session start this soon after a wake keeps the audio queued since the
#: wake phrase (the user's first words).
WAKE_KEEP_AUDIO_S = 3.0


class HandsFreeController:
    """Worker-side owner of the spotter (built in the background; the first
    use downloads the model) and of the wake listener between sessions."""

    def __init__(
        self,
        cfg,
        acquire: Callable[[], _FrameSource],
        on_wake: Callable[[], None],
        log: Callable[[str], None],
        error: Callable[[str], None],
    ) -> None:
        self._cfg = cfg
        self._acquire = acquire
        self._on_wake = on_wake
        self._log = log
        self._error = error
        self.enabled = cfg.wake_word
        self.spotter: PhraseSpotter | None = None
        self._preparing = threading.Lock()
        self._failed_at = -PREPARE_RETRY_S
        self._listener: WakeListener | None = None

    def set_enabled(self, on: bool) -> None:
        self.enabled = on
        self._cfg.wake_word = on
        if not on:
            self.pause()
        self._log(f"wake word {'on' if on else 'off'}")

    def session_spotter(self) -> PhraseSpotter | None:
        """Spotter for the in-session stop phrase (hands-free mode only)."""
        return self.spotter if self.enabled else None

    def idle_tick(self) -> None:
        """Main loop, no session running: keep the wake listener alive."""
        if not self.enabled:
            return
        if self.spotter is None:
            self._prepare_async()
            return
        if self._listener is None:
            self._listener = WakeListener(
                self.spotter, self._acquire, self._on_wake, self._error
            )
        self._listener.start()

    def pause(self) -> bool:
        """Stop listening (a session is starting). True when the start was
        caused by a wake within WAKE_KEEP_AUDIO_S (keep the queued audio)."""
        if self._listener is None:
            return False
        self._listener.stop()
        woke = time.monotonic() - self._listener.woke_at < WAKE_KEEP_AUDIO_S
        self._listener.woke_at = -1e9  # one start per wake
        return woke

    def _prepare_async(self) -> None:
        if time.monotonic() - self._failed_at < PREPARE_RETRY_S:
            return
        if not self._preparing.acquire(blocking=False):
            return  # already building

        def build() -> None:
            try:
                self.spotter = build_spotter(self._cfg, self._log)
                self._log(f'wake word ready: say "{self._cfg.wake_phrase}"')
            except Exception as e:  # thread boundary: report, retry later
                self._failed_at = time.monotonic()
                self._error(f"wake word unavailable: {e}")
            finally:
                self._preparing.release()

        threading.Thread(target=build, daemon=True, name="kws-prepare").start()
