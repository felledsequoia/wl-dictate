"""Audio capture: 16 kHz mono float32 frames, whatever the hardware speaks.

Strategy (fixes the old code, which opened the stream at the device default
rate while sizing blocks for 16 kHz and resampling with stateless np.interp):

1. Ask PortAudio for 16 kHz directly; on modern PipeWire/Pulse setups this
   almost always works and no resampling is needed.
2. Otherwise open at an integer multiple (48/32 kHz) and decimate with a
   stateful FIR low-pass (the last taps-1 input samples carry over between
   chunks, so chunk boundaries are artifact-free).
3. Otherwise open at the device default rate and use phase-continuous linear
   interpolation as a last resort.

The PortAudio callback only copies chunks into a bounded queue (drop-oldest
on overflow); resampling and re-framing to 512-sample VAD frames happen on
the consumer side.

Implemented in Rust (``wldictate-core::audio`` for the DSP,
``wldictate-io::audio`` for PortAudio, loaded from ``libportaudio.so.2``
like ``sounddevice``). The PortAudio callback no longer runs Python.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np
from wldictate_native import AUDIO_QUEUE_MAX_SECONDS as _QUEUE_MAX_SECONDS  # noqa: F401
from wldictate_native import AudioCaptureCore as _CaptureCore
from wldictate_native import FirDecimator as _NativeFir
from wldictate_native import LinearResampler as _NativeLinear
from wldictate_native import audio_list_inputs, audio_queue_chunks, audio_resolve_name
from wldictate_native import lowpass_taps as _lowpass_taps

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
#: ``_QUEUE_MAX_SECONDS``: seconds of audio the queue absorbs while the
#: consumer stalls (``wldictate-core::audio::QUEUE_MAX_SECONDS``).


# ── Device resolution ────────────────────────────────────────────────────────


def resolve_device(device_arg: str | int | None) -> int | None:
    """Resolve an index or (partial) device name to a device index."""
    if device_arg is None or isinstance(device_arg, int):
        return device_arg
    try:
        return int(device_arg)
    except ValueError:
        pass
    try:
        idx = audio_resolve_name(device_arg)
    except Exception as e:
        raise ValueError(f"cannot query audio devices: {e}") from e
    if idx is None:
        raise ValueError(f"no matching input device for: {device_arg!r}")
    return idx


def list_input_devices() -> list[tuple[int, str, int]]:
    return audio_list_inputs()


# ── Resamplers (stateful, chunk-boundary safe) ──────────────────────────────


def _f32(buf: bytearray) -> np.ndarray:
    return np.frombuffer(buf, dtype=np.float32)


class _Passthrough:
    def process(self, chunk: np.ndarray) -> np.ndarray:
        return chunk


def lowpass_taps(numtaps: int, cutoff: float) -> np.ndarray:
    """Windowed-sinc low-pass FIR (Hamming), unit gain at DC.

    Same taps as ``scipy.signal.firwin(numtaps, cutoff)``: ``cutoff`` is a
    fraction of the Nyquist rate.
    """
    return np.frombuffer(_lowpass_taps(numtaps, cutoff), dtype=np.float64).copy()


class _FirDecimator:
    """Integer-factor decimation: stateful FIR low-pass + strided pick."""

    NUMTAPS = _NativeFir.NUMTAPS

    def __init__(self, factor: int) -> None:
        self._native = _NativeFir(factor)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        if len(chunk) == 0:
            return chunk
        return _f32(self._native.process(np.ascontiguousarray(chunk, dtype=np.float32)))


class _LinearResampler:
    """Phase-continuous linear interpolation for arbitrary ratios (fallback)."""

    def __init__(self, in_rate: float) -> None:
        self._native = _NativeLinear(in_rate)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        return _f32(self._native.process(np.ascontiguousarray(chunk, dtype=np.float32)))


def _make_resampler(in_rate: int):
    if in_rate == SAMPLE_RATE:
        return _Passthrough()
    if in_rate % SAMPLE_RATE == 0:
        return _FirDecimator(in_rate // SAMPLE_RATE)
    return _LinearResampler(in_rate)


# ── Capture ──────────────────────────────────────────────────────────────────


class AudioCapture:
    """Bounded-queue microphone capture yielding 512-sample 16 kHz frames."""

    # Rates to try, best first. The device default is appended at open time.
    _PREFERRED_RATES = (SAMPLE_RATE, 48000, 32000)

    def __init__(self, device: int | None) -> None:
        self._core = _CaptureCore(device)

    @staticmethod
    def _queue_chunks(rate: int) -> int:
        """Queue capacity in 512-sample chunks for ``_QUEUE_MAX_SECONDS``."""
        return audio_queue_chunks(rate)

    def start(self) -> None:
        self._core.start()

    def stop(self) -> None:
        self._core.stop()

    def __enter__(self) -> "AudioCapture":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    @property
    def active(self) -> bool:
        return self._core.active

    @property
    def device(self) -> int | None:
        return self._core.device

    @property
    def sample_rate_in(self) -> int:
        return self._core.sample_rate_in

    @property
    def device_name(self) -> str | None:
        return self._core.device_name

    def take_dropped(self) -> int:
        """Return and reset the dropped-chunk counter."""
        return self._core.take_dropped()

    def flush(self) -> None:
        """Discard buffered audio (stale frames from an idle persistent stream)."""
        self._core.flush()

    def get_frames(self, timeout: float = 0.1) -> Iterator[np.ndarray]:
        """Wait up to ``timeout`` for audio; yield complete 512-sample frames."""
        buf = self._core.get_frames(timeout)
        if buf:
            yield from _f32(buf).reshape(-1, FRAME_SAMPLES)
