"""Rust port parity: wldictate_native against the original Python kept in
tests/py_reference/, on fixed cases and many generated inputs."""

import random

import pytest

native = pytest.importorskip("wldictate_native")

from tests.py_reference import commands as py_commands  # noqa: E402

SEED = 1729
N_RANDOM = 20_000
#: Characters that exercise the normalizers: case, punctuation, Python \s
#: edge cases (0x1c-0x1f, NBSP, ideographic space), \w edge cases, the
#: Kelvin sign (lowercases to "k") and dotted capital I.
ALPHABET = "abcdeilnrtyLIS ,.!?'\t\n\x1c\x1f\u00a0\u3000_9\u00e9\u212a\u0130"
WORDS = [
    "scratch",
    "that",
    "delete",
    "undo",
    "new",
    "line",
    "newline",
    "press",
    "hit",
    "enter",
    "tab",
    "escape",
    "copy",
    "literally",
    "Literally",
    "LITERALLY",
]


def _random_text(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 24)))
    seps = [" ", "  ", ", ", ". ", "\t", "", "\n", ".", ","]
    parts = [rng.choice(WORDS) for _ in range(rng.randint(1, 4))]
    return rng.choice(["", " ", "\n"]) + "".join(p + rng.choice(seps) for p in parts)


def _cases():
    rng = random.Random(SEED)
    fixed = [
        "",
        " ",
        "Scratch that. ",
        "Literally.",
        "Literally. ",
        "Literallyfoo",
        "literally\x1cx",
    ]
    return fixed + [_random_text(rng) for _ in range(N_RANDOM)]


@pytest.mark.parametrize("name", ["match_command", "strip_literal"])
def test_commands_parity(name):
    rust, py = getattr(native, name), getattr(py_commands, name)
    bad = [(t, rust(t), py(t)) for t in _cases() if rust(t) != py(t)]
    assert not bad, bad[:5]


def test_commands_module_uses_native():
    from wldictate import commands

    assert commands.match_command is native.match_command
    assert commands.strip_literal is native.strip_literal
