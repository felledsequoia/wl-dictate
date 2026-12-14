"""Load-on-demand transcriber with idle unload.

The worker keeps the ASR model resident for instant dictation, which pins
~3.6 GB of GPU memory (Parakeet on CUDA) even when nobody dictates for
hours. With ``model_idle_unload_s`` set, the model is dropped after that much
idle time and reloaded when dictation next starts. The reload happens after
the microphone is already capturing (30 s queue), so no speech is lost; the
first words just appear a moment later.

The state machine and its lock live in Rust
(``wldictate-engines::model_holder``); this class keeps the transcriber API.
"""

from __future__ import annotations

import gc
from typing import Callable

import numpy as np

from wldictate_native import NativeModelHolder

from .transcriber import Transcriber, Word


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
        self._idle_unload_s = idle_unload_s
        self._log = log
        self._native = NativeModelHolder(loader, float(idle_unload_s), log)
        self.live_decodes = live_decodes

    @property
    def loaded(self) -> bool:
        return self._native.loaded

    @property
    def _last_used(self) -> float:
        return self._native.last_used

    @property
    def device(self) -> str:
        inner = self._native.current()
        return getattr(inner, "device", "unloaded") if inner else "unloaded"

    def adopt(self, inner: Transcriber) -> None:
        """Install an already loaded+warmed model (worker startup)."""
        self._native.adopt(inner)

    def ensure(self) -> Transcriber:
        return self._native.ensure()

    def touch(self) -> None:
        self._native.touch()

    def maybe_unload(self, now: float | None = None) -> bool:
        """Drop the model if idle long enough. Call only between sessions."""
        dropped = self._native.take_if_idle(now)
        if dropped is None:
            return False
        del dropped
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
