"""Cloud transcription: any OpenAI-compatible ``/audio/transcriptions`` API.

Fallback for machines without an NVIDIA GPU, where local Parakeet/Whisper
run on the CPU and are slow. Default provider is Groq (whisper-large-v3-turbo,
fast and cheap); OpenAI (``whisper-1`` / ``gpt-4o-transcribe``) or a self-
hosted server work the same way via ``cloud.base_url`` / ``cloud.model``.

Cloud decoding is one request per finished utterance; no live re-decodes
(they would cost one request every half second). Audio leaves the machine,
so this only activates when an API key is configured (see ``cloud`` in the
config) and is logged and announced when it does.

WAV encoding, word spreading and the upload (multipart, one retry) run in
Rust (``wldictate-engines::cloud``).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from wldictate_native import (
    NativeHttpError,
    cloud_encode_wav,
    cloud_post,
    cloud_wav_from_pcm,
)
from wldictate_native import cloud_text_to_words as _text_to_words

from . import httpclient
from .transcriber import SAMPLE_RATE, Transcriber, Word

#: Upload chunk length for long batch recordings (25 MB request limits:
#: 300 s of 16 kHz 16-bit mono is ~9.6 MB).
CLOUD_CHUNK_S = 300.0
_MAX_RETRIES = 1  # one retry, with jittered backoff (wldictate-engines::cloud)

#: ``(form fields, wav bytes) -> reply JSON``: one transcription request.
Sender = Callable[[dict[str, str], bytes], dict]


def encode_wav(audio: np.ndarray) -> bytes:
    """16 kHz float32 mono -> 16-bit PCM WAV bytes."""
    if audio.dtype == np.float32:
        return cloud_encode_wav(np.ascontiguousarray(audio))
    # Other dtypes scale in their own precision, as numpy always did.
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    return cloud_wav_from_pcm(pcm.tobytes())


def text_to_words(text: str, duration_s: float) -> list[Word]:
    """Plain text -> Words with evenly spread timestamps.

    Cloud APIs return punctuated text (their word-timestamp lists drop the
    punctuation), and the live engine only needs timings for buffer trims,
    which cloud mode does not use.
    """
    return [Word(t, s, e) for t, s, e in _text_to_words(text, duration_s)]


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
        sender: Sender | None = None,
    ) -> None:
        self._model_name = model
        self._language = language
        self._timeout_s = timeout_s
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._api_key = api_key
        self._sender = sender  # tests inject a fake
        self.device = "cloud"

    def load(self) -> None:
        if self._sender is None:
            self._sender = self._post

    def warmup(self) -> float:
        return 0.0  # nothing local to warm; a probe request would cost money

    def _post(self, fields: dict[str, str], wav: bytes) -> dict:
        try:
            return cloud_post(
                self._url, self._api_key, list(fields.items()), wav, self._timeout_s
            )
        except NativeHttpError as e:
            raise httpclient.HttpError(*e.args) from None

    def _request(self, audio: np.ndarray, prompt: str | None) -> str:
        if self._sender is None:
            raise RuntimeError("cloud client not loaded")
        fields = {"model": self._model_name, "response_format": "json"}
        if self._language:
            fields["language"] = self._language
        if prompt:
            fields["prompt"] = prompt
        text = self._sender(fields, encode_wav(audio)).get("text")
        return text.strip() if isinstance(text, str) else ""

    def transcribe(
        self, audio: np.ndarray, *, final: bool = False, prompt: str | None = None
    ) -> list[Word]:
        if len(audio) == 0:
            return []
        return text_to_words(self._request(audio, prompt), len(audio) / SAMPLE_RATE)

    def recognize(self, audio: np.ndarray) -> str:
        """Whole-recording decode (parakeet-batch engine on a CPU machine)."""
        step = int(CLOUD_CHUNK_S * SAMPLE_RATE)
        parts = [
            self._request(audio[i : i + step], None) for i in range(0, len(audio), step)
        ]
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
