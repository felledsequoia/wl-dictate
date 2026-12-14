"""REFERENCE ONLY: wldictate/model_holder.py before the Rust port (270fcc2).

Load-on-demand transcriber with idle unload.

The worker keeps the ASR model resident for instant dictation, which pins
~3.6 GB of GPU memory (Parakeet on CUDA) even when nobody dictates for
hours. With ``model_idle_unload_s`` set, the model is dropped after that much
idle time and reloaded when dictation next starts. The reload happens after
the microphone is already capturing (30 s queue), so no speech is lost; the
first words just appear a moment later.
"""

from __future__ import annotations

import gc
import threading
import time
from typing import Callable

import numpy as np

from wldictate.transcriber import Transcriber, Word


class ManagedTranscriber(Transcriber):
    """Wraps a concrete transcriber; loads lazily, unloads when idle."""

    def __init__(
        self,
        loader: Callable[[], Transcriber],
        *,
        idle_unload_s: float = 0.0,
        live_decodes: bool = True,
        log: Callable[[str], None] = lambda _m: None,
    ) -> None:
        self._loader = loader
        self._idle_unload_s = idle_unload_s
        self._log = log
        self._lock = threading.Lock()
        self._inner: Transcriber | None = None
        self._last_used = time.monotonic()
        self.live_decodes = live_decodes

    @property
    def loaded(self) -> bool:
        return self._inner is not None

    @property
    def device(self) -> str:
        inner = self._inner
        return getattr(inner, "device", "unloaded") if inner else "unloaded"

    def adopt(self, inner: Transcriber) -> None:
        """Install an already loaded+warmed model (worker startup)."""
        with self._lock:
            self._inner = inner
            self._last_used = time.monotonic()

    def ensure(self) -> Transcriber:
        with self._lock:
            if self._inner is None:
                t0 = time.monotonic()
                self._log("reloading model after idle unload...")
                self._inner = self._loader()
                self._log(f"model reloaded in {time.monotonic() - t0:.2f}s")
            self._last_used = time.monotonic()
            return self._inner

    def touch(self) -> None:
        self._last_used = time.monotonic()

    def maybe_unload(self, now: float | None = None) -> bool:
        """Drop the model if idle long enough. Call only between sessions."""
        if self._idle_unload_s <= 0 or self._inner is None:
            return False
        now = time.monotonic() if now is None else now
        if now - self._last_used < self._idle_unload_s:
            return False
        with self._lock:
            self._inner = None
        gc.collect()  # release onnxruntime/CTranslate2 sessions -> GPU memory
        self._log(f"model unloaded after {self._idle_unload_s:.0f}s idle")
        return True

    def warmup(self) -> float:
        return getattr(self.ensure(), "warmup", lambda: 0.0)()

    def transcribe(
        self, audio: np.ndarray, *, final: bool = False, prompt: str | None = None
    ) -> list[Word]:
        return self.ensure().transcribe(audio, final=final, prompt=prompt)

    def recognize(self, audio: np.ndarray) -> str:
        return self.ensure().recognize(audio)  # type: ignore[attr-defined]
