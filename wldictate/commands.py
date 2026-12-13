"""LLM-free voice edit commands.

When a finalized utterance is EXACTLY one of these phrases (after
normalization), it is executed as an edit instead of being typed/transformed:

- "scratch that": delete the previous utterance (and the spoken command)
- "new line": replace the spoken command with a line break
- "press enter": remove the spoken command and hit Return
- "stop dictation": remove the spoken command and end dictation
  (``hands_free.stop_phrase``; matched by :func:`match_command`'s caller)

Deliberately exact-match: fuzzy matching would eat real dictation.

Implemented in Rust (``rust/wldictate-core/src/commands.rs``, which holds
the full phrase table).
"""

from wldictate_native import match_command, strip_literal

__all__ = ["match_command", "strip_literal"]
