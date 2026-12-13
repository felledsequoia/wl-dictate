"""Streaming voice activity detection.

``StreamingSileroVAD`` runs the Silero VAD ONNX model bundled with
faster-whisper one 512-sample (32 ms @ 16 kHz) frame at a time, holding the
LSTM state and 64-sample audio context across calls; i.e. true streaming use
rather than faster-whisper's batch helper.

``EnergyVAD`` is a dependency-free fallback (port of the old EMA-RMS logic).

``VadGate`` is the utterance state machine: onset debounce, pre-roll, offset
hold, and forced finalization for very long utterances.

Implemented in Rust (``wldictate-core::vad``, ``wldictate-io::vad``).
Silero runs through ``ort`` on the ``libonnxruntime`` shipped with the
onnxruntime package, the same runtime version as the Python binding.
"""

from __future__ import annotations

import glob
import os
import sys
from dataclasses import dataclass, field

import numpy as np
from wldictate_native import EnergyVad as _NativeEnergyVad
from wldictate_native import SileroVad as _NativeSilero
from wldictate_native import VadGateCore as _GateCore
from wldictate_native import VadUnavailableError

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512  # Silero v5/v6 frame size at 16 kHz
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE  # 0.032
_CONTEXT_SAMPLES = 64


#: Silero VAD v6 (MIT, github.com/snakers4/silero-vad), shipped with the
#: package so every engine has it without faster-whisper installed.
_SILERO_ASSET = os.path.join(os.path.dirname(__file__), "assets", "silero_vad_v6.onnx")


def _silero_model_path() -> str:
    if os.path.exists(_SILERO_ASSET):
        return _SILERO_ASSET
    try:  # older checkouts: faster-whisper's copy
        from faster_whisper.utils import get_assets_path
    except ImportError as e:
        raise VadUnavailableError(f"silero VAD model missing: {e}") from e
    candidates = sorted(glob.glob(os.path.join(get_assets_path(), "silero*.onnx")))
    if not candidates:
        raise VadUnavailableError("no bundled silero VAD model found")
    return candidates[-1]


def _ort_library(onnxruntime) -> str:
    """The shared C library of the installed onnxruntime package."""
    capi = os.path.join(os.path.dirname(onnxruntime.__file__), "capi")
    return os.path.join(capi, f"libonnxruntime.so.{onnxruntime.__version__}")


class StreamingSileroVAD:
    """Frame-by-frame Silero VAD with persistent recurrent state."""

    def __init__(self) -> None:
        try:
            import onnxruntime
        except ImportError as e:  # pragma: no cover - environment-dependent
            raise VadUnavailableError(f"silero VAD unavailable: {e}") from e

        model_path = _silero_model_path()
        self._native = _NativeSilero(_ort_library(onnxruntime), model_path)

    def reset(self) -> None:
        self._native.reset()

    def prob(self, frame: np.ndarray) -> float:
        """Speech probability for one 512-sample float32 frame."""
        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError(f"expected ({FRAME_SAMPLES},) frame, got {frame.shape}")
        return self._native.prob(np.ascontiguousarray(frame, dtype=np.float32))


class EnergyVAD:
    """EMA-RMS energy gate returning pseudo-probabilities (0.0 / 1.0).

    Thresholds are the old int16-scale values converted to float32 scale.
    """

    def __init__(self) -> None:
        self._native = _NativeEnergyVad()

    def reset(self) -> None:
        self._native.reset()

    def prob(self, frame: np.ndarray) -> float:
        return self._native.prob(np.ascontiguousarray(frame, dtype=np.float32))


def make_vad(backend: str = "auto"):
    """Build the configured VAD backend, falling back to energy on failure."""
    if backend == "energy":
        return EnergyVAD()
    try:
        return StreamingSileroVAD()
    except VadUnavailableError as e:
        if backend == "silero":
            raise
        print(f"WARNING: {e}; falling back to energy VAD", file=sys.stderr)
        return EnergyVAD()


@dataclass
class GateResult:
    """Outcome of feeding one frame to the gate."""

    speech_frames: list[np.ndarray] = field(default_factory=list)
    utterance_started: bool = False
    utterance_ended: bool = False
    forced: bool = False
    # Speculative finalize: silence has lasted ``speculative_silence_ms``;
    # the utterance will *probably* end. The engine can start the final decode
    # now so the result is ready when (if) the gate closes.
    utterance_maybe_ended: bool = False
    # Speech resumed after ``utterance_maybe_ended``: discard the speculation.
    speculation_cancelled: bool = False
    # Seamless rollover: the utterance hit max_utterance_s while speech was
    # STILL ACTIVE. It was force-ended (utterance_ended+forced) and a new one
    # begins immediately; no onset re-detection, no dropped audio, and the
    # caller should treat the two as one logical message (carry).
    utterance_restarted: bool = False


class VadGate:
    """Utterance segmentation on top of per-frame speech probabilities.

    - IDLE: keeps a pre-roll ring of recent frames. ``onset_frames``
      consecutive frames above ``onset`` start an utterance; the pre-roll is
      prepended so word onsets are not clipped.
    - SPEECH: every frame belongs to the utterance. Sustained probability
      below ``offset`` for ``min_silence_ms`` ends it. Utterances longer than
      ``max_utterance_s`` are force-ended (streaming commits keep latency low,
      this is just a safety bound).
    """

    def __init__(
        self,
        vad,
        *,
        onset: float = 0.5,
        offset: float = 0.35,
        onset_frames: int = 2,
        min_silence_ms: int = 500,
        pre_roll_ms: int = 320,
        max_utterance_s: float = 28.0,
        speculative_silence_ms: int = 200,
    ) -> None:
        self._vad = vad
        self._core = _GateCore(
            onset,
            offset,
            onset_frames,
            min_silence_ms,
            pre_roll_ms,
            max_utterance_s,
            speculative_silence_ms,
        )
        self.reset()

    @property
    def in_speech(self) -> bool:
        return self._core.in_speech

    def reset(self) -> None:
        self._core.reset()
        if hasattr(self._vad, "reset"):
            self._vad.reset()

    def process(self, frame: np.ndarray) -> GateResult:
        return _result(self._core.process(frame, self._vad.prob(frame)))

    def flush(self) -> GateResult:
        """Force-end any in-flight utterance (session stop)."""
        return _result(self._core.flush())


def _result(out: tuple) -> GateResult:
    frames, started, ended, forced, maybe, cancelled, restarted = out
    return GateResult(
        speech_frames=frames,
        utterance_started=started,
        utterance_ended=ended,
        forced=forced,
        utterance_maybe_ended=maybe,
        speculation_cancelled=cancelled,
        utterance_restarted=restarted,
    )
