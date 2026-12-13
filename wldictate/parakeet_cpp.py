"""Parakeet on parakeet.cpp (ggml) with the Vulkan backend.

The GPU path for machines without CUDA (AMD). Same model family and the same
live-decode logic as :class:`~wldictate.parakeet.ParakeetTranscriber` (bucket
padding, blank-collapse retries, trailing-stop drop); only the decoder under
it changes. ``libparakeet.so`` and the GGUF weights are add-ons
(:mod:`wldictate.addons`).

Measured on an RTX 3090, live re-decodes on LibriSpeech (505 s, 985
decodes): median 232 ms with f16 weights, 267 ms with q8_0, WER 2.11 %.
ONNX Runtime + CUDA on the same card: 102 ms. CUDA stays the NVIDIA default.

ggml's Vulkan teardown crashes at process exit (seen with parakeet.cpp
v0.6.1 on the NVIDIA driver, also after ``parakeet_capi_free``), so the
worker ends with ``os._exit`` once this backend was loaded (:data:`LOADED`).
"""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

from .parakeet import ParakeetTranscriber, split_long
from .transcriber import SAMPLE_RATE, Word

DECODER_DEFAULT = 0  # transducer head for TDT models
VULKAN_DEVICE = "Vulkan0"
_DEVICE_ENV = "PARAKEET_DEVICE"

#: True once a parakeet.cpp context was created in this process.
LOADED = False


class ParakeetCppError(RuntimeError):
    """parakeet.cpp failed to load a model or to decode."""


class _Lib:
    """ctypes binding for the parts of parakeet_capi.h used here (ABI v10)."""

    def __init__(self, path: Path) -> None:
        lib = ctypes.CDLL(str(path))
        lib.parakeet_capi_load.restype = ctypes.c_void_p
        lib.parakeet_capi_load.argtypes = [ctypes.c_char_p]
        lib.parakeet_capi_load_error.restype = ctypes.c_char_p
        lib.parakeet_capi_free.argtypes = [ctypes.c_void_p]
        lib.parakeet_capi_free_string.argtypes = [ctypes.c_void_p]
        lib.parakeet_capi_last_error.restype = ctypes.c_char_p
        lib.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]
        # ggml device registry (exported by the same library).
        lib.ggml_backend_dev_by_name.restype = ctypes.c_void_p
        lib.ggml_backend_dev_by_name.argtypes = [ctypes.c_char_p]
        lib.ggml_backend_dev_description.restype = ctypes.c_char_p
        lib.ggml_backend_dev_description.argtypes = [ctypes.c_void_p]
        lib.parakeet_capi_transcribe_pcm_batch_json.restype = ctypes.c_void_p
        lib.parakeet_capi_transcribe_pcm_batch_json.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self.c = lib


class ParakeetCppTranscriber(ParakeetTranscriber):
    """Parakeet TDT on parakeet.cpp: timestamped words (live) or text (batch)."""

    def __init__(self, lib_path: Path, gguf_path: Path, device: str = VULKAN_DEVICE) -> None:
        super().__init__(gguf_path.name, device="vulkan")
        self._lib_path = lib_path
        self._gguf_path = gguf_path
        self._ggml_device = device
        self._lib: _Lib | None = None
        self._ctx: int | None = None

    def load(self) -> None:
        global LOADED
        # ggml quietly runs on the CPU when the requested device is missing,
        # so check first: no usable Vulkan GPU must fail here (the worker
        # then falls back to ONNX Runtime on the CPU).
        os.environ[_DEVICE_ENV] = self._ggml_device
        self._lib = _Lib(self._lib_path)
        dev = self._lib.c.ggml_backend_dev_by_name(self._ggml_device.encode())
        if not dev:
            raise ParakeetCppError(f"no {self._ggml_device} device (no Vulkan GPU or driver)")
        name = (self._lib.c.ggml_backend_dev_description(dev) or b"").decode(errors="replace")
        ctx = self._lib.c.parakeet_capi_load(str(self._gguf_path).encode())
        if not ctx:
            reason = self._lib.c.parakeet_capi_load_error().decode(errors="replace")
            raise ParakeetCppError(f"parakeet.cpp could not load {self._gguf_path.name}: {reason}")
        LOADED = True
        self._ctx = ctx
        # ParakeetTranscriber checks these for "loaded"; no self-reference,
        # so dropping the transcriber frees the model at once.
        self._timestamped = self._model = True
        self.device = f"vulkan ({name})" if name else "vulkan"

    def close(self) -> None:
        """Free the model (VRAM). Safe to call twice."""
        if self._lib is not None and self._ctx:
            self._lib.c.parakeet_capi_free(self._ctx)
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
        parts = [self._decode(chunk)["text"].strip() for chunk in split_long(audio)]
        return " ".join(p for p in parts if p)

    def _words(self, audio: np.ndarray) -> list[Word]:
        return doc_to_words(self._decode(audio))

    def _decode(self, audio: np.ndarray) -> dict:
        if self._lib is None or not self._ctx:
            raise RuntimeError("model not loaded")
        pcm = np.ascontiguousarray(audio, dtype=np.float32)
        n = (ctypes.c_int * 1)(len(pcm))
        c = self._lib.c
        out = c.parakeet_capi_transcribe_pcm_batch_json(
            self._ctx,
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n,
            1,
            SAMPLE_RATE,
            DECODER_DEFAULT,
        )
        if not out:
            err = (c.parakeet_capi_last_error(self._ctx) or b"").decode(errors="replace")
            raise ParakeetCppError(f"parakeet.cpp decode failed: {err}")
        try:
            return json.loads(ctypes.string_at(out))[0]
        finally:
            c.parakeet_capi_free_string(out)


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
    frame = float(doc.get("frame_sec") or 0.08)
    token_ts = [float(t["t"]) for t in doc.get("tokens", [])]
    items = doc.get("words", [])
    words: list[Word] = []
    for i, w in enumerate(items):
        text = str(w["w"])
        start = float(w["start"])
        next_start = float(items[i + 1]["start"]) if i + 1 < len(items) else float("inf")
        own = [t for t in token_ts if start <= t < next_start] or [start]
        punct = len(text) - len(text.rstrip(".,?!;:"))
        spoken = own[: len(own) - punct] if punct < len(own) else own[:1]
        end = min(float(w["end"]), spoken[-1] + frame)
        words.append(Word(" " + text, start, max(end, start), float(w.get("conf", 1.0))))
    return [w for w in words if w.text.strip()]
