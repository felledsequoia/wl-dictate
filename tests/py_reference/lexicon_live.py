"""Lexicon source files and the live provider the formatter asks per delta.

The lexicon is the union of:

* the "wanted" side of Word fixes,
* ``contextual.vocabulary``,
* the mined list ``$XDG_DATA_HOME/wl-dictate/lexicon.txt`` (one word per line,
  built from your own text by ``utils/mine_lexicon.py``; local only).

:func:`fixes` is what ``TextFormatter(fixes=...)`` is given. With
``lexicon.enabled`` off (the default) it returns the plain Word fixes object,
so behaviour is exactly as before. With it on, Word fixes run first, then the
sound-alike correction. Both rebuild only when the config or mined file
changes on disk.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from wldictate import wordfix
from wldictate.config import Config, config_path
from wldictate.lexicon import LexiconMatcher
from wldictate.wordfix import WordFixer

MAX_MINED_ENTRIES = 5000


def lexicon_path() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(base) / "wl-dictate" / "lexicon.txt"


def read_mined(path: Path | None = None) -> list[str]:
    try:
        text = (path or lexicon_path()).read_text(encoding="utf-8")
    except OSError:
        return []
    return [w for w in text.splitlines() if w.strip()][:MAX_MINED_ENTRIES]


def entries_for(cfg: Config, mined: list[str] | None = None) -> list[str]:
    """Every lexicon entry for ``cfg`` (mined words only if ``lexicon.use_mined``)."""
    out = list(cfg.word_fixes.values()) + list(cfg.contextual.vocabulary)
    if cfg.lexicon.use_mined:
        out += read_mined() if mined is None else mined
    return out


class Corrector:
    """Word fixes, then lexicon correction. Same ``apply(text)`` as WordFixer."""

    def __init__(self, fixer: WordFixer, matcher: LexiconMatcher) -> None:
        self.fixer, self.matcher = fixer, matcher

    def apply(self, text: str) -> str:
        return self.matcher.apply(self.fixer.apply(text))


def build(cfg: Config, mined: list[str] | None = None) -> WordFixer | Corrector:
    fixer = WordFixer(cfg.word_fixes)
    if not cfg.lexicon.enabled:
        return fixer
    matcher = LexiconMatcher(entries_for(cfg, mined))
    return Corrector(fixer, matcher) if matcher else fixer


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


class _Live:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stamp: tuple | None = None
        self._built: WordFixer | Corrector = wordfix.EMPTY

    def get(self, path: Path | None = None) -> WordFixer | Corrector:
        path = path or config_path()
        stamp = (str(path), _mtime(path), _mtime(lexicon_path()))
        if not stamp[1]:
            return self._built
        with self._lock:
            if stamp != self._stamp:
                try:
                    cfg = Config.from_dict(json.loads(path.read_text(encoding="utf-8")))
                except (OSError, ValueError):
                    return self._built  # mid-write or broken: keep the last build
                self._built, self._stamp = build(cfg), stamp
            return self._built


_live = _Live()


def fixes(path: Path | None = None) -> WordFixer | Corrector:
    """Provider for ``TextFormatter(fixes=...)``; replaces ``wordfix.current``."""
    return _live.get(path)
