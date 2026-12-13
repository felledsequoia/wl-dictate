"""wl-dictate Rust core (rust/), built as wldictate_native. One section per ported module."""

from collections.abc import Callable, Iterable, Mapping
from typing import Protocol

# wldictate/notify.py

def notify(
    message: str, *, title: str = "Dictation Tool", timeout_ms: int = 3000
) -> None:
    """Show a desktop notification over D-Bus. Returns at once; best effort."""

def flush(timeout_ms: int = 1000) -> bool:
    """Wait up to timeout_ms for toasts still being sent. True when none is left."""

# wldictate/commands.py
def match_command(text: str) -> str | None:
    """Action id when text is exactly a voice command, else None."""

def strip_literal(text: str) -> str | None:
    """Text with the leading "literally" guard removed, or None."""

# wldictate/phonetic.py
def phonetic_key(text: str) -> str:
    """Sound-alike key of text (letters only; case, spaces, hyphens ignored)."""

def edit_distance(a: str, b: str, limit: int | None = None) -> int:
    """Levenshtein distance; returns limit + 1 early once it must exceed limit."""

def similarity(a: str, b: str) -> float:
    """Spelling similarity in [0, 1]: 1 - edit distance / longer length."""

# wldictate/wordfix.py
RULE_SEP: str

class WordFixer:
    """Compiled set of rules. Immutable; cheap to apply."""

    def __init__(self, rules: Mapping[object, object]) -> None: ...
    @property
    def rules(self) -> dict[str, str]: ...
    def __bool__(self) -> bool: ...
    def apply(self, text: str) -> str: ...

def parse_rules(text: str) -> dict[str, str]:
    """heard -> wanted lines to a dict. Blank or invalid lines are skipped."""

def format_rules(rules: Mapping[object, object]) -> str:
    """A mapping to heard -> wanted lines."""

# wldictate/lexicon.py

class LexiconMatcher:
    """Indexed lexicon; apply corrects text. Immutable once built."""

    def __new__(
        cls, entries: Iterable[object], common: Iterable[str], frequent: Iterable[str]
    ): ...
    @property
    def size(self) -> int: ...
    def __bool__(self) -> bool: ...
    def apply(self, text: str) -> str: ...

def letters(text: str) -> str:
    """text lowercased, letters a-z only."""

# wldictate/textproc.py
class _Fixer(Protocol):
    def apply(self, text: str) -> str: ...

class TextFormatter:
    """Stateful formatter turning commit deltas into typeable text."""

    def __init__(
        self,
        *,
        sentence_trailing_space: bool = True,
        capitalize_sentences: bool = True,
        fixes: Callable[[], _Fixer] | None = None,
    ) -> None: ...
    def on_utterance_start(self) -> None: ...
    def set_lead(self, lead: str) -> None: ...
    def terminal(self, punct: str) -> str: ...
    def format_delta(self, raw: str) -> str: ...
    def reseed(self, text: str) -> None: ...
    def peek(self, raw: str) -> str: ...
    def end_utterance(self) -> str: ...

def clean_text(text: str, *, utterance_start: bool) -> str:
    """Normalize one chunk of raw transcript text."""

# wldictate/config.py
def config_normalize(raw: object) -> tuple[dict[str, object], list[str]]:
    """Config.from_dict(raw) as (Config().to_dict()-shaped dict, warnings)."""

def normalize_phrase(phrase: str) -> str:
    """handsfree.normalize_phrase: lowercase words only; "" when none."""
