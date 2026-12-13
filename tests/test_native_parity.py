"""Rust port parity: wldictate_native against the original Python kept in
tests/py_reference/, on fixed cases and many generated inputs."""

import random
import re

import pytest

native = pytest.importorskip("wldictate_native")

from tests.py_reference import commands as py_commands  # noqa: E402
from tests.py_reference import config as py_config  # noqa: E402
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


class _FixedPyWordFixer(py_wordfix.WordFixer):
    """The reference with the logged bug fixed: the replacement comes from
    the rule that matched (one named group per rule), not from a lookup by
    the lowercased matched text."""

    def __init__(self, rules: dict) -> None:
        super().__init__(rules)
        if not self.rules:
            return
        self._keys = sorted(self.rules, key=len, reverse=True)
        alts = [
            f"(?P<r{i}>" + r"\s+".join(re.escape(w) for w in key.split()) + ")"
            for i, key in enumerate(self._keys)
        ]
        src = self._pattern.pattern
        start = src.index("(?P<core>") + len("(?P<core>")
        end = src.index(")" + py_wordfix._ENDING)
        self._pattern = re.compile(
            src[:start] + "|".join(alts) + src[end:], re.IGNORECASE
        )

    def _replace(self, m: re.Match[str]) -> str:
        i = next(i for i in range(len(self._keys)) if m.group(f"r{i}") is not None)
        key = self._keys[i]
        saved = self.rules
        self.rules = {" ".join(m.group("core").split()).lower(): saved[key]}
        try:
            return super()._replace(m)
        finally:
            self.rules = saved


def test_wordfixer_parity():
    rng = random.Random(SEED + 3)
    bad = []
    for _ in range(3000):
        rules = _wf_rules(rng)
        rust, py = native.WordFixer(rules), _FixedPyWordFixer(rules)
        if rust.rules != py.rules or bool(rust) != bool(py):
            bad.append(("rules", rules))
        for _ in range(5):
            text = _wf_text(rng, rng.randint(0, 8))
            expected = py.apply(text)
            if rust.apply(text) != expected:
                bad.append((rules, text, rust.apply(text), expected))
    assert not bad, bad[:5]


def test_wordfix_uses_matched_rule():
    # "İ" lowercases to "i̇" (two chars): the Python lookup raised KeyError.
    fix = native.WordFixer({"istanbul": "Constantinople"})
    assert fix.apply("İstanbul now") == "Constantinople now"
    # "ſun" matches "sun" (IGNORECASE); "sun" is also another rule's key.
    fix = native.WordFixer({"\u017fun": "A", "sun": "B"})
    assert fix.apply("sun") == "A"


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


#: Values of every JSON type plus odd cases: bool for int fields, ints for
#: float fields, NaN/inf, out-of-range numbers, wrong containers, non-str
#: keys, tuples (not lists), strings with quotes for repr().
CFG_VALUES = [
    None,
    True,
    False,
    0,
    1,
    -1,
    5,
    200,
    10**30,
    10**40,
    -(10**45),
    0.0,
    0.05,
    0.3,
    0.5,
    2.0,
    7.5,
    99.0,
    -3.0,
    float("nan"),
    float("inf"),
    "",
    "x",
    "auto",
    "cuda",
    "vulkan",
    "q8_0",
    "whisper",
    "cloud",
    "commit",
    "wtype",
    "energy",
    "off",
    "always",
    "anthropic",
    " 0000:0A:00.0 ",
    "0000:0a:00.9",
    "Hey, Dictate!",
    "123",
    "it's",
    ["a", "b"],
    ["a", 1],
    [],
    ("a",),
    {},
    {"k": "v"},
    {"k": 1},
    {1: "v"},
]


def _cfg_section(rng, fields):
    keys = list(fields) + ["bogus", 3]
    return {rng.choice(keys): rng.choice(CFG_VALUES) for _ in range(rng.randint(0, 4))}


def _cfg_contextual(rng):
    out = _cfg_section(rng, py_config.ContextualConfig().to_dict())
    if rng.random() < 0.5:
        names = ["local", "new", "anthropic", 7, "it's"]
        profs = {}
        for _ in range(rng.randint(0, 3)):
            fields = ["backend", "base_url", "model", "api_key_env", "nope"]
            profs[rng.choice(names)] = (
                _cfg_section(rng, fields)
                if rng.random() < 0.8
                else rng.choice(CFG_VALUES)
            )
        out["profiles"] = profs if rng.random() < 0.9 else rng.choice(CFG_VALUES)
    if rng.random() < 0.3:
        out["profile"] = rng.choice(["local", "new", "missing", 3])
    return out


def _cfg_raw(rng):
    base = py_config.Config().to_dict()
    if rng.random() < 0.03:
        return rng.choice(CFG_VALUES)
    raw = {}
    for key in rng.sample(list(base) + ["nope", "warnings"], rng.randint(0, 8)):
        if key == "contextual" and rng.random() < 0.9:
            raw[key] = _cfg_contextual(rng)
        elif (
            isinstance(base.get(key), dict)
            and key != "word_fixes"
            and rng.random() < 0.9
        ):
            raw[key] = _cfg_section(rng, base[key])
        else:
            raw[key] = rng.choice(CFG_VALUES)
    return raw


def _same(a, b):
    """Equality that treats NaN as equal to NaN."""
    return repr(a) == repr(b)


def test_config_from_dict_parity():
    from wldictate.config import Config

    rng = random.Random(SEED + 8)
    bad = []
    for _ in range(20000):
        raw = _cfg_raw(rng)
        rust, py = Config.from_dict(raw), py_config.Config.from_dict(raw)
        if not _same(rust.to_dict(), py.to_dict()) or rust.warnings != py.warnings:
            bad.append((raw, rust.warnings, py.warnings))
    assert not bad, bad[:3]


def test_config_types_match():
    from wldictate.config import Config

    raw = {
        "streaming": {"max_buffer_s": 4},
        "input_device": True,
        "contextual": {"timeout_s": 5},
    }
    rust, py = Config.from_dict(raw), py_config.Config.from_dict(raw)
    flat = lambda d: [(k, type(v)) for k, v in d.items()]  # noqa: E731
    assert flat(rust.to_dict()) == flat(py.to_dict())
    assert type(rust.streaming.max_buffer_s) is float and rust.input_device is True
    assert type(rust.contextual.profiles["local"]).__name__ == "ContextualProfile"


def test_config_uses_native():
    from wldictate import config

    assert config._native is native
    assert config.Config.from_dict({"x": 10**200}).warnings == [
        "unknown config key ignored: x"
    ]
