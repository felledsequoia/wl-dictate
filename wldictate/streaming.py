"""Realtime streaming transcription engine (LocalAgreement-2).

While an utterance is in progress, the engine re-decodes the utterance buffer
every ``infer_interval_s`` and *commits* the longest prefix of words on which
two consecutive hypotheses agree.

Two typing modes share the engine:

- **commit** (append-only): committed text is emitted immediately and never
  revised; words appear roughly a second behind speech.
- **correcting** (live rewrite): after every decode the *full* current
  hypothesis (stable prefix + tentative tail) is rendered and synced to the
  screen through a ``CorrectingEmitter``; raw words appear instantly and are
  visibly fixed in place as the hypothesis refines; the final decode replaces
  the tail once more and the utterance becomes immutable.

Decodes run on a single background thread (CTranslate2 models must not be
called concurrently); if a decode is still in flight when the next tick
arrives, the tick is skipped; natural backpressure with no queue growth.

All engine logic is synchronous and injectable (transcriber, emitter, clock),
so it is fully unit-testable without a GPU, model, or microphone.

Implemented in Rust (``rust/wldictate-core/src/streaming/``). The session
looks up ``ThreadPoolExecutor`` and ``time`` in this module when it is
built, so the session recorder (``utils/record_replay.py``) can patch them.
"""

from __future__ import annotations

import time  # noqa: F401  (patch point: decode timer)
from concurrent.futures import ThreadPoolExecutor  # noqa: F401  (patch point: pool)

from wldictate_native import FINAL_DECODE_TIMEOUT_S, StreamingSession
from wldictate_native import streaming_normalize as _normalize

__all__ = [
    "FINAL_DECODE_TIMEOUT_S",
    "NATIVE",
    "SAMPLE_RATE",
    "StreamingSession",
    "_normalize",
]

SAMPLE_RATE = 16000
#: The session is the native one (tests/test_replay.py passes it the
#: replay pool and timer explicitly).
NATIVE = True
