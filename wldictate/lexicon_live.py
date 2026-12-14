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

from pathlib import Path

from wldictate_native import (
    LEXICON_MAX_MINED_ENTRIES,
    Corrector,
    LexiconLive,
    lexicon_build,
    lexicon_entries_for,
    lexicon_read_mined,
)
from wldictate_native import lexicon_path as _lexicon_path

from . import wordfix
from .config import Config, config_path
from .lexicon import COMMON_WORDS_FILE
from .wordfix import WordFixer

# Rust: wldictate-core::lexicon_live (entries, build decision) and
# wldictate-io::lexicon_live (files, reload cache).
MAX_MINED_ENTRIES = LEXICON_MAX_MINED_ENTRIES

__all__ = [
    "MAX_MINED_ENTRIES",
    "Corrector",
    "build",
    "entries_for",
    "fixes",
    "lexicon_path",
    "read_mined",
]


def lexicon_path() -> Path:
    return Path(_lexicon_path())


def read_mined(path: Path | None = None) -> list[str]:
    return lexicon_read_mined(str(path or lexicon_path()))


def entries_for(cfg: Config, mined: list[str] | None = None) -> list[str]:
    """Every lexicon entry for ``cfg`` (mined words only if ``lexicon.use_mined``)."""
    return lexicon_entries_for(cfg.to_dict(), mined)


def build(cfg: Config, mined: list[str] | None = None) -> WordFixer | Corrector:
    return lexicon_build(cfg.to_dict(), mined, str(COMMON_WORDS_FILE))


class _Live:
    def __init__(self) -> None:
        self._native = LexiconLive(wordfix.EMPTY, str(COMMON_WORDS_FILE))

    def get(self, path: Path | None = None) -> WordFixer | Corrector:
        return self._native.get(str(path or config_path()))


_live = _Live()


def fixes(path: Path | None = None) -> WordFixer | Corrector:
    """Provider for ``TextFormatter(fixes=...)``; replaces ``wordfix.current``."""
    return _live.get(path)
