"""Parakeet on parakeet.cpp (ggml) with the Vulkan backend.

The GPU path for machines without CUDA (AMD). Same model family and the same
live-decode logic as :class:`~wldictate.parakeet.ParakeetTranscriber` (bucket
padding, blank-collapse retries, trailing-stop drop); only the decoder under
it changes. ``libparakeet.so`` and the GGUF weights are add-ons
(:mod:`wldictate.addons`). The C API calls and the timestamp-JSON to words
mapping run in Rust (``wldictate-engines::parakeet_cpp``).

Measured on an RTX 3090, live re-decodes on LibriSpeech (505 s, 985
decodes): median 232 ms with f16 weights, 267 ms with q8_0, WER 2.11 %.
ONNX Runtime + CUDA on the same card: 102 ms. CUDA stays the NVIDIA default.

ggml's Vulkan teardown crashes at process exit (seen with parakeet.cpp
v0.6.1 on the NVIDIA driver, also after ``parakeet_capi_free``), so the
worker ends with ``os._exit`` once this backend was loaded (:data:`LOADED`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from wldictate_native import (
    NativeParakeetCppError,
    ParakeetCppContext,
    ParakeetCppLib,
    parakeet_cpp_doc_to_words,
)

from .parakeet import ParakeetTranscriber, split_long
from .transcriber import Word

DECODER_DEFAULT = 0  # transducer head for TDT models
VULKAN_DEVICE = "Vulkan0"
_DEVICE_ENV = "PARAKEET_DEVICE"

#: True once a parakeet.cpp context was created in this process.
LOADED = False


class ParakeetCppError(RuntimeError):
    """parakeet.cpp failed to load a model or to decode."""


class ParakeetCppTranscriber(ParakeetTranscriber):
    """Parakeet TDT on parakeet.cpp: timestamped words (live) or text (batch)."""

    def __init__(
        self,
        lib_path: Path,
        gguf_path: Path,
        device: str = VULKAN_DEVICE,
        pci: str = "",
    ) -> None:
        super().__init__(gguf_path.name, device="vulkan")
        self._lib_path = lib_path
        self._gguf_path = gguf_path
        self._ggml_device = device
        self._pci = pci.lower()  # chosen GPU; wins over ``device``
        self._lib: ParakeetCppLib | None = None
        self._ctx: ParakeetCppContext | None = None

    def load(self) -> None:
        global LOADED
        # ggml quietly runs on the CPU when the requested device is missing,
        # so check first: no usable Vulkan GPU must fail here (the worker
        # then falls back to ONNX Runtime on the CPU).
        self._lib = ParakeetCppLib(self._lib_path)
        if self._pci:
            self._ggml_device = self._device_for_pci(self._pci)
        os.environ[_DEVICE_ENV] = self._ggml_device
        name = self._lib.device(self._ggml_device)
        if name is None:
            raise ParakeetCppError(
                f"no {self._ggml_device} device (no Vulkan GPU or driver)"
            )
        try:
            ctx = self._lib.load(self._gguf_path)
        except NativeParakeetCppError as e:
            raise ParakeetCppError(
                f"parakeet.cpp could not load {self._gguf_path.name}: {e}"
            ) from None
        LOADED = True
        self._ctx = ctx
        # ParakeetTranscriber checks these for "loaded"; no self-reference,
        # so dropping the transcriber frees the model at once.
        self._timestamped = self._model = True
        self.device = f"vulkan ({name})" if name else "vulkan"

    def _device_for_pci(self, pci: str) -> str:
        """ggml's name ("Vulkan1") for the GPU at a PCI address."""
        name = self._lib.device_for_pci(pci)  # type: ignore[union-attr]
        if name is not None:
            return name
        raise ParakeetCppError(f"the chosen GPU {pci} has no Vulkan device")

    def close(self) -> None:
        """Free the model (VRAM). Safe to call twice."""
        if self._ctx is not None:
            self._ctx.close()
        self._ctx = None
        self._timestamped = self._model = None
        self.device = "unloaded"

    def __del__(self) -> None:  # idle unload drops the last reference
        try:
            self.close()
        except Exception:
            pass

    def recognize(self, audio: np.ndarray) -> str:
        """Decode 16 kHz float32 mono audio of any length."""
        parts = [self._decode(chunk)[0].strip() for chunk in split_long(audio)]
        return " ".join(p for p in parts if p)

    def _words(self, audio: np.ndarray) -> list[Word]:
        return [Word(*w) for w in self._decode(audio)[1]]

    def _decode(self, audio: np.ndarray) -> tuple[str, list]:
        """``(text, [(word, start, end, prob)])`` of one decode."""
        if self._lib is None or self._ctx is None:
            raise RuntimeError("model not loaded")
        pcm = np.ascontiguousarray(audio, dtype=np.float32)
        try:
            return self._ctx.decode(pcm)
        except NativeParakeetCppError as e:
            raise ParakeetCppError(f"parakeet.cpp decode failed: {e}") from None


def doc_to_words(doc: dict) -> list[Word]:
    """parakeet.cpp's timestamp JSON to Whisper-style words.

    Matches :func:`~wldictate.parakeet.tokens_to_words`: a leading space on
    each word, and the word end is the last *spoken* token plus one frame.
    parakeet.cpp's own word end is the next word's start and can reach far
    into a pause (TDT emits punctuation late); the live engine splits
    audio-context words on word END, so that would duplicate words. Tokens
    belong to the word whose start they follow; trailing punctuation
    characters are taken as one token each and skipped.
    """
    return [Word(*w) for w in parakeet_cpp_doc_to_words(json.dumps(doc))]
