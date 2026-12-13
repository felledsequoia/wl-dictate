"""Sound-alike keys and edit distance, pure Python, no dependencies.

:func:`phonetic_key` is a Metaphone-style key: the consonant skeleton of how
a word is *said*, so "harvester" and "harvestr" (or "wild dictate" and
"wl-dictate" once spaces and hyphens are removed) land within one edit of
each other. Differences from textbook Metaphone, on purpose:

* ``W`` is always kept and ``Y`` before a vowel: lexicon entries are often
  abbreviations ("wl", "vllm") whose letters are all pronounced.
* Only the key is compared, never shown; it need not be a real Metaphone.

Chosen over Double Metaphone: one key per word keeps the index and the
tests small, and the spelling-similarity check does the disambiguation.

Implemented in Rust (``rust/wldictate-core/src/phonetic.rs``). The Python
below is the fallback for source runs without the native module; it is
deleted when port step 1 is complete (docs/rust-port-harness.md).
"""

from __future__ import annotations

import re
from functools import lru_cache

_VOWELS = frozenset("AEIOU")
_SKIP_START = ("AE", "GN", "KN", "PN", "WR")
_SOFT = frozenset("EIY")
_NON_LETTER = re.compile(r"[^A-Z]")
_PLAIN = {
    "B": "B",
    "F": "F",
    "J": "J",
    "L": "L",
    "M": "M",
    "N": "N",
    "P": "P",
    "R": "R",
}
_PLAIN |= {"S": "S", "W": "W", "Q": "K", "V": "F", "Z": "S", "X": "KS"}


def _initial(word: str) -> str:
    if word.startswith(_SKIP_START):
        return word[1:]
    if word.startswith("X"):
        return "S" + word[1:]
    if word.startswith("WH"):
        return "W" + word[2:]
    return word


def _c(w: str, i: int, prev: str, nxt: str) -> tuple[str, int]:
    """Key and extra letters consumed for C."""
    if nxt == "H":
        return ("K" if prev == "S" else "X"), 1
    if w[i + 1 : i + 3] == "IA":
        return "X", 0
    if nxt in _SOFT:
        return ("" if prev == "S" else "S"), 0
    return "K", 0


def _g(w: str, i: int, prev: str, nxt: str) -> tuple[str, int]:
    if nxt == "H":
        return ("K" if w[i + 2 : i + 3] in _VOWELS else ""), 1
    if nxt == "N":
        return ("" if i + 2 >= len(w) else "K"), 0
    if nxt in _SOFT and prev != "G":
        return "J", 0
    return "K", 0


def _t(w: str, i: int, nxt: str) -> tuple[str, int]:
    if w[i + 1 : i + 3] in ("IA", "IO"):
        return "X", 0
    if nxt == "H":
        return "0", 1
    return ("" if w[i + 1 : i + 3] == "CH" else "T"), 0


def _letter(w: str, i: int) -> tuple[str, int]:
    """Key for ``w[i]`` and how many following letters it swallows."""
    ch = w[i]
    prev, nxt = (w[i - 1] if i else ""), w[i + 1 : i + 2]
    if ch == "C":
        return _c(w, i, prev, nxt)
    if ch == "G":
        return _g(w, i, prev, nxt)
    if ch == "T":
        return _t(w, i, nxt)
    if ch == "K":
        return ("" if prev == "C" else "K"), 0
    if ch == "B" and prev == "M" and i + 1 == len(w):
        return "", 0
    if ch == "D":
        return ("J", 1) if nxt == "G" and w[i + 2 : i + 3] in _SOFT else ("T", 0)
    if ch == "H":
        return (
            ("H", 0)
            if nxt in _VOWELS and (not prev or prev not in "CSPTG")
            else ("", 0)
        )
    if ch == "P" and nxt == "H":
        return "F", 1
    if ch == "S" and (nxt == "H" or w[i + 1 : i + 3] in ("IO", "IA")):
        return "X", (1 if nxt == "H" else 0)
    if ch == "Y":
        return ("Y", 0) if nxt in _VOWELS else ("", 0)
    return _PLAIN.get(ch, ""), 0


@lru_cache(maxsize=65536)
def phonetic_key(text: str) -> str:
    """Sound-alike key of ``text`` (letters only; case, spaces, hyphens ignored)."""
    word = _initial(_NON_LETTER.sub("", text.upper()))
    out: list[str] = (
        ["A"] if word[:1] in _VOWELS else []
    )  # any initial vowel counts the same
    i = len(out)
    while i < len(word):
        if word[i] == word[i - 1] and word[i] != "C":
            i += 1
            continue
        key, skip = _letter(word, i)
        out.append(key)
        i += 1 + skip
    return "".join(out)


def edit_distance(a: str, b: str, limit: int | None = None) -> int:
    """Levenshtein distance; returns ``limit + 1`` early once it must exceed ``limit``."""
    if len(a) < len(b):
        a, b = b, a
    if limit is not None and len(a) - len(b) > limit:
        return limit + 1
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
        if limit is not None and min(row) > limit:
            return limit + 1
    return row[-1]


def similarity(a: str, b: str) -> float:
    """Spelling similarity in [0, 1]: 1 - edit distance / longer length."""
    longest = max(len(a), len(b))
    return 1.0 if not longest else 1.0 - edit_distance(a, b) / longest


try:
    from wldictate_native import edit_distance, phonetic_key, similarity  # noqa: F401, F811
except ImportError:  # native module not built: Python versions above
    pass
