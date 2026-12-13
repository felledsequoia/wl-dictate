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
(``rust/wldictate-core/src/wordfix.rs``). The Python versions below are the
fallback for source runs without the native module; they are deleted when
port step 1 is complete (docs/rust-port-harness.md).
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Mapping
from pathlib import Path

# Word characters, plus joiners that make one token ("wl-dictate", "don't").
_WORD_EDGE_BEFORE = r"(?<![\w'’-])"
_WORD_EDGE_AFTER = r"(?![\w'’-]|-\w)"
RULE_SEP = "->"
# Endings carried over to the replacement: plural and possessive forms of a
# rule match too ("harvesters" -> "harvestrs", "harvester's" -> "harvestr's").
_ENDING = r"(?P<ending>'s|’s|es|s)?"


class WordFixer:
    """Compiled set of rules. Immutable; cheap to apply."""

    def __init__(self, rules: Mapping[str, str]) -> None:
        clean: dict[str, str] = {}
        for heard, wanted in rules.items():
            key = " ".join(str(heard).split()).lower()
            if key and str(wanted).strip():
                clean[key] = str(wanted).strip()
        self.rules = clean
        self._pattern: re.Pattern[str] | None = None
        if clean:
            alternatives = [
                r"\s+".join(re.escape(w) for w in key.split())
                for key in sorted(clean, key=len, reverse=True)
            ]
            self._pattern = re.compile(
                _WORD_EDGE_BEFORE
                + "(?P<core>"
                + "|".join(alternatives)
                + ")"
                + _ENDING
                + _WORD_EDGE_AFTER,
                re.IGNORECASE,
            )

    def __bool__(self) -> bool:
        return self._pattern is not None

    def apply(self, text: str) -> str:
        if self._pattern is None or not text:
            return text
        return self._pattern.sub(self._replace, text)

    def _replace(self, m: re.Match[str]) -> str:
        matched = m.group("core")
        wanted = self.rules[" ".join(matched.split()).lower()]
        ending = (m.group("ending") or "").lower()
        shouting = len(matched) > 1 and matched.isupper()  # "HARVESTER": as written
        if matched[:1].isupper() and not shouting and wanted[:1].islower():
            wanted = wanted[0].upper() + wanted[1:]
        return wanted + ending


def parse_rules(text: str) -> dict[str, str]:
    """``heard -> wanted`` lines to a dict. Blank or invalid lines are skipped."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        heard, sep, wanted = line.partition(RULE_SEP)
        heard, wanted = " ".join(heard.split()), wanted.strip()
        if sep and heard and wanted:
            out[heard] = wanted
    return out


def format_rules(rules: Mapping[str, str]) -> str:
    return "\n".join(f"{heard} {RULE_SEP} {wanted}" for heard, wanted in rules.items())


try:
    from wldictate_native import WordFixer, format_rules, parse_rules  # noqa: F401, F811
except ImportError:  # native module not built: Python versions above
    pass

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
