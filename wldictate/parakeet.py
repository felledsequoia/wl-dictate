"""NVIDIA Parakeet TDT 0.6B (ONNX Runtime) transcriber.

The model graphs and the decode (log-mel preprocessor, encoder, TDT greedy
search) run in Rust (``wldictate-engines::parakeet``) on the process's
``libonnxruntime``; ``onnx-asr`` only resolves and downloads model files.

Used by both engines: the live streaming engine (``engine: "parakeet"``)
calls :meth:`ParakeetTranscriber.transcribe` for timestamped words, exactly
like the Whisper backend; the whole-recording engine
(``engine: "parakeet-batch"``) calls :meth:`recognize` for plain text.

Measured on an RTX 3090 against faster-whisper large-v3-turbo on the window
sizes the live engine decodes (1-14 s): 18-56 ms per decode vs 129-197 ms
(Whisper greedy) and 160-291 ms (Whisper beam 5), with lower LibriSpeech WER
and built-in punctuation/capitalization.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from wldictate_native import BATCH_DECODE_BUDGET_S as _BATCH_DECODE_BUDGET_S
from wldictate_native import (
    PARAKEET_MAX_CHUNK_S,
    PARAKEET_PAD_BUCKET_S,
    PARAKEET_SPLIT_SEARCH_S,
    PARAKEET_WARM_MAX_S,
    parakeet_drop_trailing_stop,
    parakeet_split_points,
    parakeet_tokens_to_words,
    parakeet_transcribe,
)

from .coverage import MAX_UNCOVERED_S  # noqa: F401 - asserted equal in tests
from .transcriber import SAMPLE_RATE, Transcriber, Word

PARAKEET_DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v2"
_CUDA_EP = "CUDAExecutionProvider"
# Parakeet uses full attention: memory grows with input length, so long
# recordings are decoded in chunks cut at the quietest point near the limit.
# The transcribe/split logic and its constants live in Rust
# (wldictate-core::parakeet_words).
MAX_CHUNK_S: float = PARAKEET_MAX_CHUNK_S
SPLIT_SEARCH_S: float = PARAKEET_SPLIT_SEARCH_S
# Upper bound for decoding one recording, used by the worker's join timeout
# (CPU worst case: RTF ~0.06, so 10 min of audio ≈ 36 s). Defined in Rust
# (wldictate-core::worker) next to the join timeout that uses it.
BATCH_DECODE_BUDGET_S: float = _BATCH_DECODE_BUDGET_S
# Live decodes are zero-padded up to a multiple of this. onnxruntime's CUDA
# encoder runs ~4x slower whenever the input shape differs from the previous
# call (measured: 118 ms median on a growing window vs 41 ms bucketed); the
# live window grows ~0.5 s per decode, so 2 s buckets keep shapes repeating.
# Trailing silence does not change the transcript (LibriSpeech 320 clips:
# WER 2.36 % unpadded vs 2.31 % padded).
PAD_BUCKET_S: float = PARAKEET_PAD_BUCKET_S
# Bucket shapes warmed at load: a force-trimmed buffer (2 x max_buffer_s)
# plus trim context and join, plus the one-bucket-longer retry shape.
WARM_MAX_S: float = PARAKEET_WARM_MAX_S


class _Text:
    """``recognize(audio, sample_rate) -> str`` (onnx-asr's text adapter)."""

    def __init__(self, native) -> None:
        self._native = native

    def recognize(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        tokens = self._native.recognize(_f32(audio))[0]
        return "".join(tokens).lstrip(" ")


class _Result:
    def __init__(self, tokens, starts, ends, logprobs) -> None:
        self.tokens, self.timestamps = tokens, starts
        self.end_timestamps, self.logprobs = ends, logprobs


class _Timestamped(_Text):
    """``recognize(audio, sample_rate)`` -> tokens with timestamps."""

    def recognize(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE):
        return _Result(*self._native.recognize(_f32(audio)))


def _f32(audio: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(audio, dtype=np.float32)


def _preprocessor(features: int, cuda: bool) -> str:
    """onnx-asr's NeMo log-mel graph: the convolution variant on the GPU
    (what onnx-asr picks there), the STFT one on the CPU."""
    import onnx_asr.preprocessors

    data = os.path.join(os.path.dirname(onnx_asr.preprocessors.__file__), "data")
    return os.path.join(data, f"nemo{features}{'_conv' if cuda else ''}.onnx")


def _model_files(model_name: str) -> dict[str, Path]:
    """Resolve (downloading on first use) the model's files in the Hugging
    Face cache (Rust: ``wldictate-engines::parakeet_models``)."""
    from wldictate_native import parakeet_model_files

    return {role: Path(path) for role, path in parakeet_model_files(model_name)}


class ParakeetTranscriber(Transcriber):
    """Parakeet TDT: timestamped words (live) or text (batch)."""

    def __init__(
        self, model_name: str = PARAKEET_DEFAULT_MODEL, device: str = "auto"
    ) -> None:
        self._model_name = model_name
        self._device_pref = device
        # Text / timestamped decoders; Any: tests inject fakes.
        self._model: Any = None
        self._timestamped: Any = None
        self.device = "unloaded"

    def _want_cuda(self) -> bool:
        import onnxruntime

        if self._device_pref == "cpu":
            return False
        return _CUDA_EP in onnxruntime.get_available_providers()

    def load(self) -> None:
        import onnxruntime

        from wldictate_native import NativeParakeet

        from .vad import _ort_library

        files = _model_files(self._model_name)
        config = files.get("config")
        features = 80
        if config is not None:
            features = json.loads(Path(config).read_text()).get("features_size", 80)
        cuda = self._want_cuda()
        native = NativeParakeet(
            _ort_library(onnxruntime),
            files["encoder"],
            files["decoder_joint"],
            files["vocab"],
            config,
            _preprocessor(features, cuda),
            cuda,
        )
        self._model = _Text(native)
        self._timestamped = _Timestamped(native)
        # The CUDA provider may fail to register (CUDA/cuDNN libs missing):
        # report where the encoder actually runs.
        self.device = native.device

    def warmup(self) -> float:
        """Throwaway decodes at every live bucket size (CUDA kernels, cuDNN
        algorithm search per shape); returns total seconds."""
        rng = np.random.default_rng(0)
        t0 = time.monotonic()
        seconds = PAD_BUCKET_S
        while seconds <= WARM_MAX_S:
            n = int(seconds * SAMPLE_RATE)
            self.transcribe((rng.standard_normal(n) * 0.01).astype(np.float32))
            seconds += PAD_BUCKET_S
        return time.monotonic() - t0

    def recognize(self, audio: np.ndarray) -> str:
        """Decode 16 kHz float32 mono audio of any length."""
        if self._model is None:
            raise RuntimeError("model not loaded")
        parts = [
            self._model.recognize(chunk, sample_rate=SAMPLE_RATE).strip()
            for chunk in split_long(audio)
        ]
        return " ".join(p for p in parts if p)

    def transcribe(
        self, audio: np.ndarray, *, final: bool = False, prompt: str | None = None
    ) -> list[Word]:
        """Timestamped words for the live engine.

        Parakeet has no text prompt (``prompt`` is ignored; pause continuity
        comes from the engine's audio context). A decode that left speech
        untranscribed (TDT blank collapse, see ``coverage``) is retried with
        a differently shaped input; the variant covering the most speech
        wins. On interim decodes (``final=False``) a trailing full stop is
        dropped: the model ends every partial window with one, and typing it
        just to backspace it on the next decode is flicker. The final decode
        keeps it.
        """
        if self._timestamped is None:
            raise RuntimeError("model not loaded")
        return [Word(*w) for w in parakeet_transcribe(audio, final, self._words)]

    def _words(self, audio: np.ndarray) -> list[Word]:
        result = self._timestamped.recognize(audio, sample_rate=SAMPLE_RATE)
        return tokens_to_words(
            result.tokens or [],
            result.timestamps or [],
            result.end_timestamps,
            result.logprobs,
        )


def pad_to_bucket(audio: np.ndarray, bucket_s: float = PAD_BUCKET_S) -> np.ndarray:
    """Zero-pad ``audio`` to the next multiple of ``bucket_s`` seconds."""
    bucket = int(bucket_s * SAMPLE_RATE)
    short = (-len(audio)) % bucket
    if short == 0 and len(audio):
        return audio
    return np.pad(audio, (0, short or bucket)).astype(np.float32, copy=False)


def drop_trailing_stop(words: list[Word]) -> list[Word]:
    """Remove a single trailing '.' (not an ellipsis) from the last word."""
    if not words:
        return words
    out = parakeet_drop_trailing_stop([(w.text, w.start, w.end, w.prob) for w in words])
    return [*words[: len(out) - 1], Word(*out[-1])] if out else []


def split_long(
    audio: np.ndarray, max_s: float = MAX_CHUNK_S, search_s: float = SPLIT_SEARCH_S
) -> list[np.ndarray]:
    """Cut audio longer than ``max_s`` at the quietest point of the last
    ``search_s`` before each limit, so cuts land in pauses, not words."""
    cuts = parakeet_split_points(_f32(audio), max_s, search_s)
    return np.split(audio, cuts) if cuts else [audio]


def tokens_to_words(
    tokens: list[str],
    starts: list[float],
    ends: list[float] | None,
    logprobs: list[float] | None,
) -> list[Word]:
    """Group sub-word tokens into Whisper-style words.

    A token with a leading space starts a new word (" sa" + "w" -> " saw");
    punctuation tokens ("," ".") attach to the word before them, like
    Whisper's " length.". Word prob = exp(mean token logprob); word end =
    end of its last non-punctuation token (at most one frame long).
    """
    return [
        Word(*w)
        for w in parakeet_tokens_to_words(
            tokens, starts, ends or None, logprobs or None
        )
    ]
