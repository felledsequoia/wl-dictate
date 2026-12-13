"""Buffer-trim cut points for the streaming engine.

Long utterances are trimmed: committed audio is cut off the front of the
buffer so decode cost stays bounded. A cut in the wrong place loses or
duplicates a word for good; the word is half on each side, or wholly on
the kept side after its text was already counted as trimmed.

Decoder timestamps cannot place the cut alone: Parakeet TDT emits a token
up to ~0.15 s before the word's acoustic onset (often inside the preceding
pause), so the timestamp gap between two words can point at the pause
*before* the earlier one. Measured on 20 LibriSpeech chapters: every
remaining streaming error sat on a trim point.

So each candidate cut is verified by the decoder itself: the audio left of
the cut must end with the last trimmed word, and the audio right of it must
start with the next hypothesis word. Unverifiable candidates are skipped;
the buffer keeps growing (more decode cost, no lost words) until a verified
cut exists or a hard cap forces the best unverified one.

Implemented in Rust (``rust/wldictate-core/src/trimcut.rs``).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import wldictate_native as _native
from wldictate_native import FORCE_TRIM_FACTOR, MAX_CANDIDATES, VERIFY_WINDOW_S

from .transcriber import Word

__all__ = [
    "FORCE_TRIM_FACTOR",
    "MAX_CANDIDATES",
    "VERIFY_WINDOW_S",
    "candidate_indices",
    "gap_cut",
    "verify_cut",
]

Decode = Callable[[np.ndarray], list[Word]]
Normalize = Callable[[str], str]


def gap_cut(audio: np.ndarray, word: Word, nxt: Word | None) -> int:
    """Sample index of the quietest 20 ms between ``word``'s last frame and
    just past ``nxt``'s start (or a short tail when there is no next word)."""
    return _native.gap_cut(np.ascontiguousarray(audio, dtype=np.float32), word, nxt)


def candidate_indices(
    committed: list[Word], sentence_end: tuple[str, ...]
) -> list[int]:
    """Committed-word indices to cut after, best first: the last sentence
    end, then the latest words (a later cut frees more buffer)."""
    return _native.candidate_indices([w.text for w in committed], list(sentence_end))


def verify_cut(
    decode: Decode,
    audio: np.ndarray,
    cut: int,
    left_word: str,
    right_word: str | None,
    normalize: Normalize,
) -> bool:
    """True if the decoder hears ``left_word`` last before ``cut`` and
    ``right_word`` (if any) first after it."""
    return _native.verify_cut(decode, audio, cut, left_word, right_word, normalize)
