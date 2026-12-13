"""REFERENCE ONLY: wldictate/trimcut.py before the Rust port (a5acd37).
Parity oracle for the replay and parity tests. Do not import from app code.

Buffer-trim cut points for the streaming engine.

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
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from wldictate.transcriber import SAMPLE_RATE, Word

#: Energy window and slack for the quietest-point search (see gap_cut).
_CUT_WINDOW = SAMPLE_RATE // 50
_CUT_SLACK_S = 0.08
_CUT_TAIL_S = 0.3
#: Audio decoded on each side of a candidate cut to verify it.
VERIFY_WINDOW_S = 4.0
#: Candidates verified per attempt (each costs two short decodes).
MAX_CANDIDATES = 3
#: Buffer length (x max_buffer) at which an unverified cut is forced.
FORCE_TRIM_FACTOR = 2.0

Decode = Callable[[np.ndarray], list[Word]]
Normalize = Callable[[str], str]


def gap_cut(audio: np.ndarray, word: Word, nxt: Word | None) -> int:
    """Sample index of the quietest 20 ms between ``word``'s last frame and
    just past ``nxt``'s start (or a short tail when there is no next word)."""
    lo = max(0, int((word.end - _CUT_SLACK_S) * SAMPLE_RATE))
    if nxt is not None:
        hi = int((nxt.start + _CUT_SLACK_S) * SAMPLE_RATE)
    else:
        hi = int((word.end + _CUT_TAIL_S) * SAMPLE_RATE)
    hi = min(hi, len(audio))
    n = (hi - lo) // _CUT_WINDOW
    if n < 1:
        return min(max(0, int(word.end * SAMPLE_RATE)), len(audio))
    frames = audio[lo : lo + n * _CUT_WINDOW].reshape(n, _CUT_WINDOW)
    best = int(np.argmin(np.mean(frames * frames, axis=1)))
    return lo + best * _CUT_WINDOW + _CUT_WINDOW // 2


def candidate_indices(
    committed: list[Word], sentence_end: tuple[str, ...]
) -> list[int]:
    """Committed-word indices to cut after, best first: the last sentence
    end, then the latest words (a later cut frees more buffer)."""
    order: list[int] = []
    for i in range(len(committed) - 1, -1, -1):
        if committed[i].text.rstrip().endswith(sentence_end):
            order.append(i)
            break
    for i in range(len(committed) - 1, -1, -1):
        if i not in order:
            order.append(i)
        if len(order) >= MAX_CANDIDATES:
            break
    return order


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
    span = int(VERIFY_WINDOW_S * SAMPLE_RATE)
    left = decode(audio[max(0, cut - span) : cut])
    if not left or normalize(left[-1].text) != left_word:
        return False
    right = decode(audio[cut : cut + span])
    if right_word is None:
        # Nothing expected yet: the kept audio must not re-say the last word.
        return not right or normalize(right[0].text) != left_word
    return bool(right) and normalize(right[0].text) == right_word
