"""Qt-free helpers for the "Add word fix" dialog: recent dictated words and
rule merging. Words live in memory only; nothing dictated is written to disk.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Mapping

MAX_RECENT = 20
_WORD = re.compile(r"[\w'’]+(?:-[\w'’]+)*")


class RecentWords:
    """The last few distinct words dictated, most recent first."""

    def __init__(self, limit: int = MAX_RECENT) -> None:
        self._limit = limit
        self._words: deque[str] = deque()

    def add_text(self, text: str) -> None:
        for word in _WORD.findall(text or ""):
            self._add(word)

    def _add(self, word: str) -> None:
        key = word.lower()
        self._words = deque(w for w in self._words if w.lower() != key)
        self._words.appendleft(word)
        while len(self._words) > self._limit:
            self._words.pop()

    def words(self) -> list[str]:
        return list(self._words)

    def last(self) -> str:
        return self._words[0] if self._words else ""


def _norm(heard: str) -> str:
    return " ".join(heard.split()).lower()


def existing_rule(rules: Mapping[str, str], heard: str) -> str | None:
    """The saved replacement for ``heard`` (ignoring case and spacing), if any."""
    key = _norm(heard)
    for k, v in rules.items():
        if _norm(k) == key:
            return v
    return None


def merge_rule(rules: Mapping[str, str], heard: str, wanted: str) -> dict[str, str]:
    """A copy of ``rules`` with the new rule added; replaces a rule for the
    same heard text. Raises ValueError for empty fields."""
    heard_clean, wanted_clean = " ".join(heard.split()), wanted.strip()
    if not heard_clean or not wanted_clean:
        raise ValueError("Both fields are needed.")
    key = _norm(heard_clean)
    merged = {k: v for k, v in rules.items() if _norm(k) != key}
    merged[heard_clean] = wanted_clean
    return merged
