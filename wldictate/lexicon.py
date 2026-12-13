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
* the spelling must be similar enough (:data:`MIN_SIMILARITY`);
* if two different entries are equally good, nothing is changed.

The entry is written exactly as spelled in the lexicon (the formatter
capitalises sentence starts afterwards, as it does for Word fixes).

Pure and deterministic (same text in, same text out), as the live correcting
mode re-renders the whole draft on every update.

``LexiconMatcher`` and ``letters`` are implemented in Rust
(``rust/wldictate-core/src/lexicon.rs``); this module still reads the
common-words file. The Python versions below are the fallback for source
runs without the native module; they are deleted when port step 1 is
complete (docs/rust-port-harness.md).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from .phonetic import phonetic_key, similarity

COMMON_WORDS_FILE = Path(__file__).parent / "data" / "common_words.txt"
PROTECT_RANK = 25_000  # words this frequent are ordinary English: never replaced
MIN_SIMILARITY = {1: 0.75, 2: 0.8, 3: 0.8}  # by number of words in the heard span
SPAN_RANK = 8_000  # a multi-word span must contain a word rarer than this
MIN_WORD_LETTERS = 5
MIN_SPAN_LETTERS = 7
MIN_NEAR_KEY = 4  # shorter sound keys must match exactly
MAX_SPAN_WORDS = 3
_PLURAL_ENDINGS = ("es", "s")  # longest first
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'’-]*[A-Za-z]|[A-Za-z]")
_NOT_LETTER = re.compile(r"[^a-z]")


@lru_cache(maxsize=4)
def load_common(limit: int = PROTECT_RANK) -> frozenset[str]:
    """The ``limit`` most frequent English words (empty set if the file is missing)."""
    try:
        lines = COMMON_WORDS_FILE.read_text(encoding="utf-8").split("\n", limit)[:limit]
    except OSError:
        return frozenset()
    return frozenset(w for w in lines if w)


def letters(text: str) -> str:
    return _NOT_LETTER.sub("", text.lower())


class LexiconMatcher:
    """Indexed lexicon; :meth:`apply` corrects text. Immutable once built."""

    def __init__(
        self, entries: Iterable[str], common: frozenset[str] | None = None
    ) -> None:
        self._common = load_common() if common is None else common
        self._frequent = load_common(SPAN_RANK)
        self._by_key: dict[str, list[str]] = {}
        self._near: dict[str, set[str]] = {}  # one-deletion form -> keys
        self._exact: set[str] = set()
        for entry in sorted({" ".join(str(e).split()) for e in entries}):
            self._add(entry)
        self.size = len(self._exact)
        self._resolve = lru_cache(maxsize=8192)(self._resolve_uncached)

    def __bool__(self) -> bool:
        return bool(self._by_key)

    def _add(self, entry: str) -> None:
        flat = letters(entry)
        if len(flat) < MIN_WORD_LETTERS - 1 or not entry:
            return
        key = phonetic_key(flat)
        self._exact.add(flat)
        self._by_key.setdefault(key, []).append(entry)
        for form in self._forms(key):
            self._near.setdefault(form, set()).add(key)

    # ── matching ─────────────────────────────────────────────────────────

    @staticmethod
    def _forms(key: str) -> set[str]:
        """The key plus every one-letter deletion: keys within one edit share a form."""
        return {key} | {key[:i] + key[i + 1 :] for i in range(len(key))}

    def _candidates(self, key: str) -> list[tuple[int, str]]:
        found = [(0, e) for e in self._by_key.get(key, ())]
        if len(key) < MIN_NEAR_KEY:
            return found
        near: set[str] = set()
        for form in self._forms(key):
            near |= self._near.get(form, set())
        near.discard(key)
        return found + [(1, e) for k in sorted(near) for e in self._by_key[k]]

    def _resolve_uncached(self, heard: str, words: int) -> str | None:
        """Best lexicon entry for ``heard`` (letters only, lower), or None."""
        key = phonetic_key(heard)
        scored: list[tuple[int, float, str]] = []
        for dist, entry in self._candidates(key):
            flat = letters(entry)
            if flat == heard and words == 1:
                return None  # already the lexicon spelling (a split-up one is joined)
            if dist == 1 and flat[:1] != heard[:1]:
                continue
            sim = similarity(heard, flat)
            if sim >= MIN_SIMILARITY[words]:
                scored.append((dist, -sim, entry))
        if not scored:
            return None
        scored.sort()
        if (
            len(scored) > 1
            and scored[0][:2] == scored[1][:2]
            and scored[0][2] != scored[1][2]
        ):
            return None  # ambiguous: leave the text alone
        return scored[0][2]

    def _allowed(self, parts: list[str]) -> bool:
        flat = "".join(letters(p) for p in parts)
        if len(parts) == 1:
            low = parts[0].lower()
            return (
                len(flat) >= MIN_WORD_LETTERS
                and low not in self._common
                and "'" not in low
            )
        if len(flat) < MIN_SPAN_LETTERS or any("-" in p or "'" in p for p in parts):
            return False
        return not all(p.lower() in self._frequent for p in parts)

    def apply(self, text: str) -> str:
        if not self._by_key or not text:
            return text
        tokens = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
        out: list[str] = []
        pos = i = 0
        while i < len(tokens):
            hit = self._match_at(text, tokens, i)
            if hit is None:
                i += 1
                continue
            used, entry = hit
            start, end = tokens[i][0], tokens[i + used - 1][1]
            out.append(text[pos:start] + entry)
            pos, i = end, i + used
        out.append(text[pos:])
        return "".join(out)

    def _match_at(self, text: str, tokens: list, i: int) -> tuple[int, str] | None:
        for n in range(min(MAX_SPAN_WORDS, len(tokens) - i), 0, -1):
            run = tokens[i : i + n]
            if not all(_plain_gap(text[a[1] : b[0]]) for a, b in zip(run, run[1:])):
                continue  # words must be separated by plain whitespace only
            parts = [t[2] for t in run]
            if not self._allowed(parts):
                continue
            entry = self._resolve_plural(
                parts[-1], "".join(letters(p) for p in parts), n
            )
            if entry:
                return n, entry
        return None

    def _resolve_plural(self, last: str, heard: str, words: int) -> str | None:
        """Resolve ``heard``, keeping a plural ending ("s"/"es") of the last word.

        Without this a lexicon word's own plural is one edit from the singular
        and gets "corrected" to it, and a misheard plural loses its "s".
        """
        if words == 1 and heard in self._exact:
            return None  # already a lexicon spelling
        for ending in _PLURAL_ENDINGS if words == 1 else ():
            if (
                not last.lower().endswith(ending)
                or len(heard) - len(ending) < MIN_WORD_LETTERS
            ):
                continue
            stem = heard[: -len(ending)]
            if stem in self._exact:
                return None  # plural of a lexicon word: leave it alone
            entry = self._resolve(stem, words)
            if entry and not letters(entry).endswith(ending):
                return entry + (last[-len(ending) :])
        return self._resolve(heard, words)


def _plain_gap(gap: str) -> bool:
    return bool(gap) and gap.isspace()


try:
    import wldictate_native as _native
except ImportError:  # native module not built: Python versions above
    pass
else:
    letters = _native.letters  # noqa: F811

    class LexiconMatcher(_native.LexiconMatcher):  # noqa: F811
        """Indexed lexicon; :meth:`apply` corrects text. Immutable once built."""

        __slots__ = ()

        def __new__(cls, entries: Iterable[str], common: frozenset[str] | None = None):
            common = load_common() if common is None else common
            return super().__new__(cls, entries, common, load_common(SPAN_RANK))
