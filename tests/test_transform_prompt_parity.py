"""Parity for transform part 1 (docs/rust-port-harness.md): prompt text and
LLM output cleaning, Rust vs the Python reference regexes, over random
strings built from the pieces the cleaners look for."""

from __future__ import annotations

import random

import pytest

from tests.py_reference import transform as ref
from wldictate import transform

_PIECES = [
    "<think>",
    "</think>",
    "<think",
    "think>",
    "```",
    "``",
    "`",
    "```py\n",
    "```c++\n",
    "@@REVISE@@",
    "@@RE",
    "@@",
    ":",
    "：",
    "\n",
    "\r",
    " ",
    "  ",
    "\t",
    "\x1c",
    "\x1f",
    "\u3000",
    "\xa0",
    "\u2028",
    '"',
    "'",
    "“",
    "”",
    "Here is",
    "here's",
    "HERE'S",
    "Sure",
    "sure,",
    "OKAY",
    "of course",
    "Of Course",
    "translation",
    "TRANSLATED",
    "rewritten",
    "corrected",
    "cleaned",
    "polished",
    "output",
    "Result",
    "reply",
    "response",
    "Version",
    "翻译",
    "译文",
    "重写",
    "输出",
    "结果",
    "回复",
    "这是",
    "以下是",
    "以下为",
    "中文",
    "ſure",
    "oKay",
    "\u212aay",
    "İ",
    "ı",
    "x",
    "Hello",
    "the",
    "a",
    "3:30",
    "Note",
    "TODO",
    "é",
    "🙂",
    "Dear team",
]


def _text(rng: random.Random) -> str:
    n = rng.randrange(0, 14)
    parts = []
    for _ in range(n):
        if rng.random() < 0.15:
            parts.append("y" * rng.randrange(1, 60))  # push the {0,N} limits
        else:
            parts.append(rng.choice(_PIECES))
    return "".join(parts)


def test_cleaners_match_reference():
    rng = random.Random(7)
    changed = 0
    for i in range(60000):
        t = _text(rng)
        assert transform._clean_output(t) == ref._clean_output(t), (i, t)
        assert transform._clean_partial(t) == ref._clean_partial(t), (i, t)
        changed += transform._clean_output(t) != t.strip()
    assert changed > 5000


def test_preamble_limits_match_reference():
    # Every keyword at every offset/suffix length around the regex bounds.
    for kw in ["sure", "here is", "translation", "翻译", "这是", "Output"]:
        for before in range(0, 34):
            for after in range(0, 54, 3):
                t = "b" * before + kw + "a" * after + ": rest"
                assert transform._clean_output(t) == ref._clean_output(t), t
                assert transform._clean_partial(t) == ref._clean_partial(t), t


@pytest.mark.parametrize("max_chars", [-5, -1, 0, 1, 3, 4000])
def test_truncate_matches_reference(max_chars):
    for t in ["", "abc", "é🙂x" * 3, "a" * 5000]:
        assert transform._truncate(t, max_chars) == ref._truncate(t, max_chars)


def test_prompt_matches_reference():
    assert transform.SYSTEM_PROMPT == ref.SYSTEM_PROMPT
    assert transform.REVISE_MARKER == ref.REVISE_MARKER
    rng = random.Random(3)
    for _ in range(500):
        ctx = transform.ScreenContext(*(_text(rng) for _ in range(4)))
        hint = rng.choice(["", "casual", "{braces}"])
        assert transform._user_prefix(ctx, hint) == ref._user_prefix(ctx, hint)
        assert transform.build_user_message(ctx, "hi") == ref.build_user_message(
            ctx, "hi"
        )
