"""Rust port parity: wldictate_native against the original Python kept in
tests/py_reference/, on fixed cases and many generated inputs."""

import random

import pytest

native = pytest.importorskip("wldictate_native")

from tests.py_reference import commands as py_commands  # noqa: E402
from tests.py_reference import lexicon as py_lexicon  # noqa: E402
from tests.py_reference import phonetic as py_phonetic  # noqa: E402
from tests.py_reference import textproc as py_textproc  # noqa: E402
from tests.py_reference import wordfix as py_wordfix  # noqa: E402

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


PHONETIC_ALPHABET = (
    "abcdefghijklmnopqrstuvwxyzAEIOUCHGTSWXY -'\u00df\u00e9\u0130\u212a1"
)
LEX_WORDS = [
    "harvester",
    "harvestr",
    "wild dictate",
    "wl-dictate",
    "hyprland",
    "Hyperland",
    "knight",
    "night",
    "phone",
    "fone",
    "vllm",
    "parakeet",
    "ghost",
    "laugh",
    "school",
    "science",
    "nation",
    "fudge",
    "lamb",
    "whistle",
    "xenon",
    "aeon",
    "gnome",
    "write",
    "bob",
    "chic",
    "match",
    "cia",
    "thought",
    "yes",
    "",
]


def _phonetic_cases():
    rng = random.Random(SEED + 1)
    out = list(LEX_WORDS)
    for _ in range(N_RANDOM):
        if rng.random() < 0.6:
            out.append(
                "".join(
                    rng.choice(PHONETIC_ALPHABET) for _ in range(rng.randint(0, 12))
                )
            )
        else:
            out.append(
                rng.choice(LEX_WORDS)
                + rng.choice(["", " ", "-"])
                + rng.choice(LEX_WORDS)
            )
    return out


def test_phonetic_key_parity():
    bad = [
        (t, native.phonetic_key(t), py_phonetic.phonetic_key(t))
        for t in _phonetic_cases()
    ]
    bad = [b for b in bad if b[1] != b[2]]
    assert not bad, bad[:5]


def test_edit_distance_and_similarity_parity():
    rng = random.Random(SEED + 2)
    words = _phonetic_cases()
    bad = []
    for _ in range(N_RANDOM):
        a, b = rng.choice(words), rng.choice(words)
        limit = rng.choice([None, -2, -1, 0, 1, 2, 3, 5])
        if native.edit_distance(a, b, limit) != py_phonetic.edit_distance(a, b, limit):
            bad.append((a, b, limit))
        if native.similarity(a, b) != py_phonetic.similarity(a, b):
            bad.append((a, b, "sim"))
    assert not bad, bad[:5]


def test_phonetic_module_uses_native():
    from wldictate import phonetic

    assert phonetic.phonetic_key is native.phonetic_key


#: Rule and text material: case variants, endings, joiners, whitespace
#: kinds, and characters with special IGNORECASE / casing behaviour
#: (long s, Kelvin sign, dotted I, final sigma, titlecase dz, ligatures).
WF_WORDS = [
    "harvester",
    "Harvester",
    "HARVESTER",
    "wild",
    "dictate",
    "new",
    "york",
    "nasa",
    "s",
    "es",
    "ss",
    "sigma",
    "\u03c3\u03bf\u03c6\u03bf\u03c2",
    "\u03a3\u039f\u03a6\u039f\u03a3",
    "\u017fun",
    "\u212aelvin",
    "\u0130stanbul",
    "istanbul",
    "\u01c5ungla",
    "\ufb05op",
    "\u00e9t\u00e9",
    "na\u0301ive",
    "x2",
    "_x",
    "\u2460",
]
WF_JOIN = [
    " ",
    "  ",
    "\t",
    "\n",
    "\u00a0",
    "\x1c",
    "-",
    "'",
    "\u2019",
    "'s ",
    "es ",
    "s ",
    ", ",
    ". ",
    "",
]


def _wf_text(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(WF_WORDS) + rng.choice(WF_JOIN) for _ in range(n))


def _wf_rules(rng: random.Random) -> dict:
    rules = {}
    for _ in range(rng.randint(0, 5)):
        heard = _wf_text(rng, rng.randint(1, 2)) if rng.random() < 0.8 else " "
        wanted = rng.choice(
            [
                "harvestr",
                "wl-dictate",
                "New York",
                "NASA",
                "knew",
                "x",
                " ",
                "\u00dfeta",
                "\u01c6x",
            ]
        )
        rules[heard] = wanted
    return rules


def test_wordfixer_parity():
    rng = random.Random(SEED + 3)
    bad = []
    for _ in range(3000):
        rules = _wf_rules(rng)
        rust, py = native.WordFixer(rules), py_wordfix.WordFixer(rules)
        if rust.rules != py.rules or bool(rust) != bool(py):
            bad.append(("rules", rules))
        for _ in range(5):
            text = _wf_text(rng, rng.randint(0, 8))
            try:
                expected = py.apply(text)
            except KeyError:  # Python bug, see docs/rust-port-log.md
                continue
            if rust.apply(text) != expected:
                bad.append((rules, text, rust.apply(text), expected))
    assert not bad, bad[:5]


def test_wordfix_rule_text_parity():
    rng = random.Random(SEED + 4)
    bad = []
    for _ in range(5000):
        lines = [
            rng.choice(["", " ", "a", "wild  dictate", "x->y", "\u00a0b"])
            + rng.choice(["->", " -> ", "-", ""])
            + rng.choice(["", " c ", "d->e", "wl-dictate"])
            for _ in range(rng.randint(0, 5))
        ]
        text = rng.choice(["\n", "\r\n", "\r", "\x1c", "\u2028"]).join(lines)
        if native.parse_rules(text) != py_wordfix.parse_rules(text):
            bad.append(text)
        rules = py_wordfix.parse_rules(text)
        if native.format_rules(rules) != py_wordfix.format_rules(rules):
            bad.append(("fmt", rules))
    assert not bad, bad[:5]


def test_wordfix_module_uses_native():
    from wldictate import wordfix

    assert wordfix.WordFixer is native.WordFixer
    assert isinstance(wordfix.EMPTY, native.WordFixer) and not wordfix.EMPTY


LEX_ENTRIES = [
    "harvestr",
    "wl-dictate",
    "Hyprland",
    "vLLM",
    "parakeet",
    "Parakeets",
    "kubernetes",
    "harvestor",
    "harvestar",
    "Nothingnew",
    "Ratelimit",
    "ixud",
    "Plexamp",
    "swaync",
    "felledsequoia",
    "onnxruntime",
    "  spaced   entry ",
    "abc",
    "O'Neill",
    "wl dictate",
]
LEX_HEARD = [
    "harvester",
    "harvesters",
    "Harvester's",
    "wild",
    "dictate",
    "hyperland",
    "Hyperland",
    "the",
    "only",
    "rate",
    "limit",
    "nothing",
    "new",
    "parakeets",
    "para",
    "keet",
    "cuban",
    "eighties",
    "plex",
    "amp",
    "sway",
    "NC",
    "felled",
    "sequoia",
    "o'neill",
    "x-ray",
    "market",
    "a",
    "harvestrs",
    "harvestors",
    "onyx",
    "runtime",
]
LEX_GAPS = [" ", "  ", "\n", ", ", ". ", "-", "\u00a0", "\x1c", "' ", "\u2019"]


def test_lexicon_parity():
    rng = random.Random(SEED + 5)
    common_sets = [frozenset(), frozenset({"market", "harvester", "the", "only"}), None]
    bad = []
    for _ in range(300):
        entries = rng.sample(LEX_ENTRIES, rng.randint(0, 8))
        common = rng.choice(common_sets)
        rust = __import__("wldictate.lexicon", fromlist=["x"]).LexiconMatcher(
            entries, common
        )
        py = py_lexicon.LexiconMatcher(entries, common)
        if (rust.size, bool(rust)) != (py.size, bool(py)):
            bad.append(("size", entries))
        for _ in range(20):
            text = "".join(
                rng.choice(LEX_HEARD) + rng.choice(LEX_GAPS)
                for _ in range(rng.randint(0, 6))
            )
            if rust.apply(text) != py.apply(text):
                bad.append((entries, common, text, rust.apply(text), py.apply(text)))
    assert not bad, bad[:3]


def test_letters_parity():
    for text in _phonetic_cases()[:5000]:
        assert native.letters(text) == py_lexicon.letters(text), text


def test_lexicon_module_uses_native():
    from wldictate import lexicon

    assert issubclass(lexicon.LexiconMatcher, native.LexiconMatcher)
    assert lexicon.LexiconMatcher(["harvestr"]).apply("the harvester") == "the harvestr"


#: Raw-delta material: annotations, punctuation runs, decimals, quotes,
#: brackets, Unicode spaces/letters, and capitalized common words.
TP_PIECES = [
    " hello",
    "hello",
    " world",
    "times",
    " Probably",
    " The",
    " Bob",
    " it’s",
    " Don't",
    ".",
    ",",
    "!",
    "?",
    ";",
    ":",
    "...",
    " .",
    " ,",
    ". ",
    "..",
    "…",
    "%",
    "'",
    "’",
    '"',
    "“",
    " (coughs)",
    "[music]",
    " (",
    ")",
    "[",
    "]",
    "}",
    " 3.5",
    " $1.50",
    "1.",
    ".5",
    " and",
    " So",
    " and then.",
    "talk.And",
    " ß",
    " ǆ",
    " é",
    " İ",
    " 42",
    "_x",
    " x²",
    "\n",
    "\t",
    "\u00a0",
    "\x1c",
    "\u2028",
    "  ",
    " Thursday",
    " Will",
    " I",
    " a",
]


def _tp_raw(rng: random.Random) -> str:
    return "".join(rng.choice(TP_PIECES) for _ in range(rng.randint(0, 4)))


def test_clean_text_parity():
    rng = random.Random(SEED + 6)
    bad = []
    for _ in range(20000):
        raw, start = _tp_raw(rng), rng.random() < 0.5
        got = native.clean_text(raw, utterance_start=start)
        if got != py_textproc.clean_text(raw, utterance_start=start):
            bad.append(
                (raw, start, got, py_textproc.clean_text(raw, utterance_start=start))
            )
    assert not bad, bad[:5]


def _tp_drive(fmt, ops):
    out = []
    for op, arg in ops:
        out.append(repr(getattr(fmt, op)(*arg)))
    return out


def test_text_formatter_parity():
    rng = random.Random(SEED + 7)
    fix = py_wordfix.WordFixer({"hello": "Howdy", "times": "tymes", "and then": "&"})
    bad = []
    for _ in range(3000):
        kw = {
            "sentence_trailing_space": rng.random() < 0.7,
            "capitalize_sentences": rng.random() < 0.7,
        }
        fixes = (lambda: fix) if rng.random() < 0.3 else None
        ops = []
        for _ in range(rng.randint(1, 12)):
            r = rng.random()
            if r < 0.55:
                ops.append(("format_delta", (_tp_raw(rng),)))
            elif r < 0.65:
                ops.append(("peek", (_tp_raw(rng),)))
            elif r < 0.75:
                ops.append(("on_utterance_start", ()))
            elif r < 0.83:
                ops.append(("end_utterance", ()))
            elif r < 0.89:
                ops.append(("terminal", (rng.choice([".", "?", "!"]),)))
            elif r < 0.95:
                ops.append(("set_lead", (rng.choice(["", ".", ","]),)))
            else:
                ops.append(
                    (
                        "reseed",
                        (rng.choice(["", "x.", "Hi there. ", "a\u00a0", "ok?)"]),),
                    )
                )
        rust = _tp_drive(native.TextFormatter(**kw, fixes=fixes), ops)
        py = _tp_drive(py_textproc.TextFormatter(**kw, fixes=fixes), ops)
        if rust != py:
            bad.append((kw, ops, rust, py))
    assert not bad, bad[:3]


def test_textproc_module_uses_native():
    from wldictate import textproc

    assert textproc.TextFormatter is native.TextFormatter
    assert textproc.clean_text is native.clean_text
