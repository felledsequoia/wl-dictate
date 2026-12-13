"""Incremental transcript cleanup and spacing.

Ported from the batch regex cleanup in the old ``whisper_dictate.py``, reworked
to operate on per-commit deltas: the formatter owns all spacing state so text
joins correctly across commits and across utterances.

Spacing is decided from *evidence*, not guessed from character classes:
Whisper's word tokens carry their own leading space when they start a new word
(" hello") and don't when they continue one ("times" after " some"). The
formatter honors that, tracks the last emitted character, and never emits two
adjacent spaces or a space at the start of a session.

Implemented in Rust (``rust/wldictate-core/src/textproc.rs``).
"""

from wldictate_native import TextFormatter, clean_text

__all__ = ["TextFormatter", "clean_text"]
