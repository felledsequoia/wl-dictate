"""Qt-free helpers for the "Add word fix" dialog: recent dictated words and
rule merging. Words live in memory only; nothing dictated is written to disk.

Rust: ``wldictate-core::wordfix_recent``.
"""

from __future__ import annotations

from collections.abc import Mapping

from wldictate_native import RecentWords, wordfix_existing_rule, wordfix_merge_rule

MAX_RECENT = 20

__all__ = ["MAX_RECENT", "RecentWords", "existing_rule", "merge_rule"]


def existing_rule(rules: Mapping[str, str], heard: str) -> str | None:
    """The saved replacement for ``heard`` (ignoring case and spacing), if any."""
    return wordfix_existing_rule(rules, heard)


def merge_rule(rules: Mapping[str, str], heard: str, wanted: str) -> dict[str, str]:
    """A copy of ``rules`` with the new rule added; replaces a rule for the
    same heard text. Raises ValueError for empty fields."""
    return wordfix_merge_rule(rules, heard, wanted)
