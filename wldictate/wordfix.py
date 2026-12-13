"""Word fixes: the user's own find-and-replace, applied after recognition.

Rules come from the ``word_fixes`` setting (``{"heard": "wanted"}``). Each
rule matches a whole word or phrase, ignoring case; any run of spaces in a
phrase matches any run of spaces in the text. Longer rules win over shorter
ones that overlap. The replacement is written as given, except that it takes
a capital first letter when the matched text started with one (not when it
was all capitals) (the formatter then
handles sentence starts as usual).

Runs on recognized text, so it works the same for every engine and backend.
:class:`~wldictate.textproc.TextFormatter` applies it to the whole utterance
draft in live mode, before the re-type diff, so a wrong word never flashes.

:func:`current` re-reads the rules when the config file changes, so a rule
added in Settings or the tray applies to the next utterance without a
worker restart.

``WordFixer``, ``parse_rules`` and ``format_rules`` are implemented in Rust
(``rust/wldictate-core/src/wordfix.rs``); the config reload stays here.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from wldictate_native import WordFixer, format_rules, parse_rules

__all__ = ["EMPTY", "RULE_SEP", "WordFixer", "current", "format_rules", "parse_rules"]

RULE_SEP = "->"
EMPTY = WordFixer({})


class _Live:
    """The rules from the config file, reloaded when its mtime changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stamp: tuple[str, float] | None = None
        self._fixer = EMPTY

    def get(self, path: Path | None = None) -> WordFixer:
        from .config import Config, config_path

        path = path or config_path()
        try:
            stamp = (str(path), path.stat().st_mtime)
        except OSError:
            return self._fixer
        with self._lock:
            if stamp != self._stamp:
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    return self._fixer  # mid-write or broken: keep the last rules
                self._fixer = WordFixer(Config.from_dict(raw).word_fixes)
                self._stamp = stamp
            return self._fixer


_live = _Live()


def current(path: Path | None = None) -> WordFixer:
    """Rules from the saved config, re-read only when the file changed."""
    return _live.get(path)
