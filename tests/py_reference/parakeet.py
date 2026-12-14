"""REFERENCE ONLY: wldictate/parakeet.py before the Rust port (3ddc21a).

NVIDIA Parakeet TDT 0.6B (ONNX via ``onnx-asr``) transcriber.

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

import math
import time
from typing import Any

import numpy as np

from wldictate.coverage import MAX_UNCOVERED_S, lost_speech
from wldictate.transcriber import SAMPLE_RATE, Transcriber, Word

PARAKEET_DEFAULT_MODEL = "nemo-parakeet-tdt-0.6b-v2"
_CUDA_EP = "CUDAExecutionProvider"
_CPU_EP = "CPUExecutionProvider"
# Parakeet uses full attention: memory grows with input length, so long
# recordings are decoded in chunks cut at the quietest point near the limit.
MAX_CHUNK_S = 120.0
SPLIT_SEARCH_S = 20.0
_QUIET_WINDOW = SAMPLE_RATE // 10  # 0.1 s energy windows for split search
# Upper bound for decoding one recording, used by the worker's join timeout
# (CPU worst case: RTF ~0.06, so 10 min of audio ≈ 36 s).
BATCH_DECODE_BUDGET_S = 60.0
# Encoder frame: 10 ms feature step x 8 subsampling.
_FRAME_S = 0.08
# Silent leads for the shifted retry variants (two and four encoder frames).
_RETRY_LEADS_S = (0.16, 0.32)
# Live decodes are zero-padded up to a multiple of this. onnxruntime's CUDA
# encoder runs ~4x slower whenever the input shape differs from the previous
# call (measured: 118 ms median on a growing window vs 41 ms bucketed); the
# live window grows ~0.5 s per decode, so 2 s buckets keep shapes repeating.
# Trailing silence does not change the transcript (LibriSpeech 320 clips:
# WER 2.36 % unpadded vs 2.31 % padded).
PAD_BUCKET_S = 2.0
# Bucket shapes warmed at load: a force-trimmed buffer (2 x max_buffer_s)
# plus trim context and join, plus the one-bucket-longer retry shape.
WARM_MAX_S = 24.0


class ParakeetTranscriber(Transcriber):
    """Parakeet TDT via onnx-asr: timestamped words (live) or text (batch)."""

    def __init__(
        self, model_name: str = PARAKEET_DEFAULT_MODEL, device: str = "auto"
    ) -> None:
        self._model_name = model_name
        self._device_pref = device
        # onnx-asr adapters (plain text / timestamped); Any: tests inject fakes.
        self._model: Any = None
        self._timestamped: Any = None
        self.device = "unloaded"

    def _providers(self) -> list[str]:
        import onnxruntime

        if self._device_pref == "cpu":
            return [_CPU_EP]
        if _CUDA_EP in onnxruntime.get_available_providers():
            return [_CUDA_EP, _CPU_EP]
        return [_CPU_EP]

    def load(self) -> None:
        import onnx_asr

        providers = self._providers()
        self._model = onnx_asr.load_model(self._model_name, providers=providers)
        self._timestamped = self._model.with_timestamps()
        # onnxruntime silently drops the CUDA EP when CUDA/cuDNN libs fail to
        # load; report the provider the sessions actually got.
        active = _session_providers(self._model)
        self.device = "cuda" if _CUDA_EP in active else "cpu"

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
        best: tuple[float, int, list[Word]] | None = None
        for padded, lead_s in _decode_variants(audio):
            words = [w.rebased(lead_s) for w in self._words(padded)]
            lost = lost_speech(audio, words)
            if lost <= MAX_UNCOVERED_S:
                best = (lost, -len(words), words)
                break
            if best is None or (lost, -len(words)) < best[:2]:
                best = (lost, -len(words), words)
        words = best[2] if best is not None else []
        if not final:
            words = drop_trailing_stop(words)
        return words

    def _words(self, audio: np.ndarray) -> list[Word]:
        result = self._timestamped.recognize(audio, sample_rate=SAMPLE_RATE)
        return tokens_to_words(
            result.tokens or [],
            result.timestamps or [],
            result.end_timestamps,
            result.logprobs,
        )


def _decode_variants(audio: np.ndarray):
    """(input, lead seconds) to try in order: the bucketed input, then
    shapes the collapse is not tied to; one more bucket of tail silence, or
    a short silent lead (shifts every frame boundary). All bucketed: an
    unwarmed input shape costs ~0.5 s on the CUDA EP."""
    yield pad_to_bucket(audio), 0.0
    yield np.pad(pad_to_bucket(audio), (0, int(PAD_BUCKET_S * SAMPLE_RATE))), 0.0
    for lead_s in _RETRY_LEADS_S:
        yield pad_to_bucket(np.pad(audio, (int(lead_s * SAMPLE_RATE), 0))), lead_s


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
    last = words[-1]
    text = last.text.rstrip()
    if not text.endswith(".") or text.endswith(".."):
        return words
    stripped = text[:-1]
    if not stripped.strip():
        return words[:-1]
    return [*words[:-1], Word(stripped, last.start, last.end, last.prob)]


def _session_providers(obj, depth: int = 4) -> set[str]:
    """Providers of every onnxruntime session reachable from ``obj``."""
    import onnxruntime

    if isinstance(obj, onnxruntime.InferenceSession):
        return set(obj.get_providers())
    if depth == 0 or not hasattr(obj, "__dict__"):
        return set()
    found: set[str] = set()
    for value in vars(obj).values():
        found |= _session_providers(value, depth - 1)
    return found


def _quietest(audio: np.ndarray, lo: int, hi: int) -> int:
    """Sample index at the centre of the lowest-energy window in [lo, hi)."""
    n = (hi - lo) // _QUIET_WINDOW
    if n < 1:
        return hi
    windows = audio[lo : lo + n * _QUIET_WINDOW].reshape(n, _QUIET_WINDOW)
    best = int(np.argmin(np.mean(windows * windows, axis=1)))
    return lo + best * _QUIET_WINDOW + _QUIET_WINDOW // 2


def split_long(
    audio: np.ndarray, max_s: float = MAX_CHUNK_S, search_s: float = SPLIT_SEARCH_S
) -> list[np.ndarray]:
    """Cut audio longer than ``max_s`` at the quietest point of the last
    ``search_s`` before each limit, so cuts land in pauses, not words."""
    max_n = int(max_s * SAMPLE_RATE)
    search_n = min(int(search_s * SAMPLE_RATE), max_n // 2)
    chunks: list[np.ndarray] = []
    start = 0
    while len(audio) - start > max_n:
        cut = _quietest(audio, start + max_n - search_n, start + max_n)
        chunks.append(audio[start:cut])
        start = cut
    chunks.append(audio[start:])
    return chunks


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
    words: list[Word] = []
    group: list[int] = []

    def flush() -> None:
        if not group:
            return
        text = "".join(tokens[i] for i in group)
        # End at the last spoken token: TDT emits punctuation late (often
        # inside the following silence), and the live engine splits its
        # audio-context words from new words on word END.
        spoken = [i for i in group if any(c.isalnum() for c in tokens[i])] or group
        last = spoken[-1]
        # A TDT end time is the start of the next decoding step, which can
        # skip up to 4 frames into the following word: cap it at one frame.
        end = starts[last] + _FRAME_S
        if ends:
            end = min(ends[last], end)
        lps = [logprobs[i] for i in group] if logprobs else [0.0]
        prob = math.exp(sum(lps) / len(lps))
        words.append(Word(text, starts[group[0]], end, prob))
        group.clear()

    for i, tok in enumerate(tokens):
        if tok[:1].isspace():
            flush()
        group.append(i)
    flush()
    return [w for w in words if w.text.strip()]
