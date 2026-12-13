"""Cloud transcription: any OpenAI-compatible ``/audio/transcriptions`` API.

Fallback for machines without an NVIDIA GPU, where local Parakeet/Whisper
run on the CPU and are slow. Default provider is Groq (whisper-large-v3-turbo,
fast and cheap); OpenAI (``whisper-1`` / ``gpt-4o-transcribe``) or a self-
hosted server work the same way via ``cloud.base_url`` / ``cloud.model``.

Cloud decoding is one request per finished utterance — no live re-decodes
(they would cost one request every half second). Audio leaves the machine,
so this only activates when an API key is configured (see ``cloud`` in the
config) and is logged and announced when it does.
"""

from __future__ import annotations

import io
import wave
from typing import Any

import numpy as np

from .transcriber import SAMPLE_RATE, Transcriber, Word

#: Upload chunk length for long batch recordings (25 MB request limits:
#: 300 s of 16 kHz 16-bit mono is ~9.6 MB).
CLOUD_CHUNK_S = 300.0
_MAX_RETRIES = 1  # one retry (the SDK backs off with jitter)


def encode_wav(audio: np.ndarray) -> bytes:
    """16 kHz float32 mono -> 16-bit PCM WAV bytes."""
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def text_to_words(text: str, duration_s: float) -> list[Word]:
    """Plain text -> Words with evenly spread timestamps.

    Cloud APIs return punctuated text (their word-timestamp lists drop the
    punctuation), and the live engine only needs timings for buffer trims,
    which cloud mode does not use.
    """
    tokens = text.split()
    if not tokens:
        return []
    step = duration_s / len(tokens)
    return [
        Word(f" {tok}", i * step, (i + 1) * step) for i, tok in enumerate(tokens)
    ]


class CloudTranscriber(Transcriber):
    """Final-only transcriber backed by a remote API."""

    #: The live engine must not stream interim decodes through this backend.
    live_decodes = False

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        *,
        timeout_s: float = 10.0,
        language: str = "",
        client: Any = None,
    ) -> None:
        self._model_name = model
        self._language = language
        self._timeout_s = timeout_s
        self._base_url = base_url
        self._api_key = api_key
        self._client = client  # tests inject a fake
        self.device = "cloud"

    def load(self) -> None:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                timeout=self._timeout_s,
                max_retries=_MAX_RETRIES,
            )

    def warmup(self) -> float:
        return 0.0  # nothing local to warm; a probe request would cost money

    def _request(self, audio: np.ndarray, prompt: str | None) -> str:
        if self._client is None:
            raise RuntimeError("cloud client not loaded")
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "file": ("audio.wav", encode_wav(audio), "audio/wav"),
            "response_format": "json",
        }
        if self._language:
            kwargs["language"] = self._language
        if prompt:
            kwargs["prompt"] = prompt
        result = self._client.audio.transcriptions.create(**kwargs)
        text = result if isinstance(result, str) else getattr(result, "text", "")
        return (text or "").strip()

    def transcribe(
        self, audio: np.ndarray, *, final: bool = False, prompt: str | None = None
    ) -> list[Word]:
        if len(audio) == 0:
            return []
        return text_to_words(self._request(audio, prompt), len(audio) / SAMPLE_RATE)

    def recognize(self, audio: np.ndarray) -> str:
        """Whole-recording decode (parakeet-batch engine on a CPU machine)."""
        step = int(CLOUD_CHUNK_S * SAMPLE_RATE)
        parts = [self._request(audio[i : i + step], None) for i in range(0, len(audio), step)]
        return " ".join(p for p in parts if p)


def make_cloud_transcriber(cloud_cfg) -> CloudTranscriber | None:
    """Build the configured cloud backend, or None when no key is set."""
    from .transform import resolve_api_key

    key = resolve_api_key(cloud_cfg)
    if not key:
        return None
    transcriber = CloudTranscriber(
        cloud_cfg.base_url,
        cloud_cfg.model,
        key,
        timeout_s=cloud_cfg.timeout_s,
        language=cloud_cfg.language,
    )
    transcriber.load()
    return transcriber
