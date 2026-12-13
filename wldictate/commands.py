"""LLM-free voice edit commands.

When a finalized utterance is EXACTLY one of these phrases (after
normalization), it is executed as an edit instead of being typed/transformed:

- "scratch that": delete the previous utterance (and the spoken command)
- "new line": replace the spoken command with a line break
- "press enter": remove the spoken command and hit Return
- "stop dictation": remove the spoken command and end dictation
  (``hands_free.stop_phrase``; matched by :func:`match_command`'s caller)

Deliberately exact-match: fuzzy matching would eat real dictation.

Implemented in Rust (``rust/wldictate-core/src/commands.rs``). The Python
below is the fallback for source runs without the native module; it is
deleted when port step 1 is complete (docs/rust-port-harness.md).
"""

from __future__ import annotations

import re

_RE_NORMALIZE = re.compile(r"[^a-z ]+")

#: normalized phrase -> action id
_PHRASES = {
    "scratch that": "scratch",
    "delete that": "scratch",
    "undo that": "scratch",
    "new line": "newline",
    "newline": "newline",
    "press enter": "enter",
    "hit enter": "enter",
    "press tab": "tab",
    "press escape": "escape",
    "copy that": "copy",
}


def match_command(text: str) -> str | None:
    """Action id when ``text`` is exactly a voice command, else None."""
    normalized = _RE_NORMALIZE.sub("", text.lower())
    normalized = " ".join(normalized.split())
    return _PHRASES.get(normalized)


_RE_LITERAL = re.compile(r"^(\s*)[Ll]iterally[,.]?\s*(\S.*)$", re.DOTALL)


def strip_literal(text: str) -> str | None:
    """Verbatim escape: an utterance starting with "literally" bypasses the
    contextual transform; return the text with the guard word removed
    (leading separator preserved), or None when the guard isn't present.
    """
    m = _RE_LITERAL.match(text)
    if not m or not re.search(r"\w", m.group(2)):
        return None  # no real content after the guard word
    return m.group(1) + m.group(2)


try:
    from wldictate_native import match_command, strip_literal  # noqa: F401, F811
except ImportError:  # native module not built: Python versions above
    pass
