"""Personal lexicon: fix recognized words that merely *sound like* your words.

Parakeet takes no prompt, so a name or a project that is not ordinary English
("harvestr", "wl-dictate") comes out as the nearest common words ("harvester",
"wild dictate"). Given a lexicon of your own words, :class:`LexiconMatcher`
swaps such a word, or a run of two or three words, for the lexicon entry that
sounds like it and is spelled almost the same.

Confidence rules, all of them required:

* ordinary English is never touched: the most frequent
  :data:`PROTECT_RANK` words of ``data/common_words.txt`` are skipped;
* a single word needs 5+ letters, a run of words 7+ letters joined and at least one word
  outside the :data:`SPAN_RANK` most frequent (so "the only" or "rate limit" are safe);
* the sound-alike keys (:mod:`wldictate.phonetic`) must be equal, or one edit
  apart for keys of 4+ letters (then the first letters must also agree);
* the spelling must be similar enough (0.75 for one word, 0.8 for a run);
* if two different entries are equally good, nothing is changed.

The entry is written exactly as spelled in the lexicon (the formatter
capitalises sentence starts afterwards, as it does for Word fixes).

Pure and deterministic (same text in, same text out), as the live correcting
mode re-renders the whole draft on every update.

``LexiconMatcher`` and ``letters`` are implemented in Rust
(``rust/wldictate-core/src/lexicon.rs``, with the remaining thresholds);
this module still reads the common-words file.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import wldictate_native as _native

COMMON_WORDS_FILE = Path(__file__).parent / "data" / "common_words.txt"
PROTECT_RANK = 25_000  # words this frequent are ordinary English: never replaced
SPAN_RANK = 8_000  # a multi-word span must contain a word rarer than this

letters = _native.letters


@lru_cache(maxsize=4)
def load_common(limit: int = PROTECT_RANK) -> frozenset[str]:
    """The ``limit`` most frequent English words (empty set if the file is missing)."""
    try:
        lines = COMMON_WORDS_FILE.read_text(encoding="utf-8").split("\n", limit)[:limit]
    except OSError:
        return frozenset()
    return frozenset(w for w in lines if w)


class LexiconMatcher(_native.LexiconMatcher):
    """Indexed lexicon; :meth:`apply` corrects text. Immutable once built."""

    __slots__ = ()

    def __new__(cls, entries: Iterable[str], common: frozenset[str] | None = None):
        common = load_common() if common is None else common
        return super().__new__(cls, entries, common, load_common(SPAN_RANK))
