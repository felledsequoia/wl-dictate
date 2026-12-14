"""Parity for wordfix_recent (docs/rust-port-harness.md): word finding,
recent-word ordering and rule lookup/merge, Rust vs the Python reference."""

from __future__ import annotations

import random

import pytest

from tests.py_reference import wordfix_recent as ref
from wldictate import wordfix_recent as new

_PIECES = list("aZé_1'’-- \t\n.,ßİΣς") + [
    "don't",
    "re-run",
    "x--y",
    "Ǆ",
    "ﬃ",
    "٣",
    "\u00a0",
    "\u2028",
]


def _text(rng):
    return "".join(rng.choice(_PIECES) for _ in range(rng.randrange(0, 20)))


def _run(mod, seed):
    rng = random.Random(seed)
    limit = rng.choice([20, 3, 1, 0, -1])
    r = mod.RecentWords(limit)
    out = []
    for _ in range(rng.randrange(1, 8)):
        text = rng.choice([_text(rng), None, ""])
        try:
            r.add_text(text)
            out.append(("ok", r.words(), r.last()))
        except IndexError as e:
            out.append(("IndexError", str(e)))
            break
    return out


def test_recent_words_match_reference():
    for seed in range(5000):
        assert _run(new, seed) == _run(ref, seed), seed


def _rules(rng):
    return {_text(rng): _text(rng) for _ in range(rng.randrange(0, 5))}


@pytest.mark.parametrize("seed", range(4))
def test_rules_match_reference(seed):
    rng = random.Random(seed)
    for _ in range(2000):
        rules = _rules(rng)
        heard = rng.choice([_text(rng), *rules] if rules else [_text(rng)])
        wanted = _text(rng)
        assert new.existing_rule(rules, heard) == ref.existing_rule(rules, heard)
        try:
            want = ("ok", list(ref.merge_rule(rules, heard, wanted).items()))
        except ValueError as e:
            want = ("ValueError", str(e))
        try:
            got = ("ok", list(new.merge_rule(rules, heard, wanted).items()))
        except ValueError as e:
            got = ("ValueError", str(e))
        assert got == want, (rules, heard, wanted)
