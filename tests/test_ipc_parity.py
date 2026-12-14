"""Parity for ipc (docs/rust-port-harness.md): command/event parsing and
formatting, Rust (with its Python-json reader/writer) vs the Python
reference, over random well-formed and mangled JSON lines."""

from __future__ import annotations

import json
import random

import pytest

from tests.py_reference import ipc as ref
from wldictate import ipc as new

_KEYS = ["cmd", "ev", "device", "device_name", "mode", "text", "msg", "x"]
_STRS = ["start", "stop", "quit", "wake_on", "wake_off", "ready", "commit", "error"]
_STRS += ["log", "wake", "voice_stop", "listening", "stopped", "standard", "contextual"]
_STRS += ["reboot", "", "é😀", 'a"b\\c\n', "\u2028", "\x7f", "Mic 2"]


def _value(rng, depth=0):
    k = rng.random()
    if k < 0.45:
        return rng.choice(_STRS)
    if k < 0.6:
        return rng.choice([0, 3, -1, 17, 2**70, -(2**64)])
    if k < 0.7:
        return rng.choice([True, False, None])
    if k < 0.8:
        return rng.choice([1.5, -0.0, 1e300, float("nan"), float("inf"), float("-inf")])
    if depth < 2 and k < 0.9:
        return [_value(rng, depth + 1) for _ in range(rng.randrange(3))]
    if depth < 2:
        return {
            rng.choice(_KEYS): _value(rng, depth + 1) for _ in range(rng.randrange(3))
        }
    return None


_RAW = [
    "",
    " ",
    "hello",
    "{",
    "}",
    "[1]",
    '"x"',
    "{broken",
    "{}",
    "{ }",
    "1",
    "null",
    '{"cmd": "start",}',
    '{"cmd" "start"}',
    "{'cmd': 'start'}",
    '{"cmd": "start"} x',
    '{"cmd": 01}',
    '{"device": 1.}',
    '{"device": .5}',
    '{"device": 1e5}',
    '{"device": 1E+2}',
    '{"device": -}',
    '{"device": -0}',
    '{"device": NaN}',
    '{"device": -Infinity}',
    '{"cmd": "\\u0073tart"}',
    '{"cmd": "st\\art"}',
    '{"cmd": "\\ud83d\\ude00"}',
    '{"cmd": "a\tb"}',
    '{"cmd": "stop", "cmd": "start"}',
    '{"cmd": "start", "device": 9' + "9" * 4300 + "}",
    '{"cmd": "start", "device": 9' + "9" * 4299 + "}",
    '{"cmd": "start", "device": true}',
    '\ufeff{"cmd": "stop"}',
    '\u3000{"cmd": "stop"}\u3000',
    '{"cmd":"stop"}\x0b',
    '{"ev": "commit", "text": "\\/"}',
    '{"ev":"log","msg":"\\b\\f"}',
    '{"ev": "wake"}\n',
    '{"cmd": tru}',
    '{"cmd": nulL}',
    '{"device": [1, [2, {"a": {}}]]}',
]


def _mangle(rng, s):
    for _ in range(rng.randrange(3)):
        i = rng.randrange(len(s) + 1)
        k = rng.random()
        if k < 0.4 and s:
            s = s[:i] + s[i + 1 :]
        elif k < 0.8:
            s = s[:i] + rng.choice('{}[]",: \t\\u0e-+.1NIaE') + s[i:]
        else:
            s = s[:i] + s[i:][::-1]
    return s


def _line(rng):
    k = rng.random()
    if k < 0.15:
        return rng.choice(_RAW)
    obj = {rng.choice(_KEYS): _value(rng) for _ in range(rng.randrange(1, 5))}
    if rng.random() < 0.6:
        obj[rng.choice(["cmd", "ev"])] = rng.choice(_STRS)
    s = json.dumps(
        obj, ensure_ascii=rng.random() < 0.5, indent=rng.choice([None, None, 1])
    )
    if rng.random() < 0.3:
        s = _mangle(rng, s)
    pad = rng.choice(["", " ", "\n", "\t ", "\r\n", "\x1c", "\u00a0"])
    return pad + s + pad[::-1]


def _outcome(fn, line):
    try:
        return ("ok", repr(fn(line)))
    except RecursionError:
        return ("RecursionError",)


@pytest.mark.parametrize("chunk", range(4))
def test_parsing_matches_reference(chunk):
    rng = random.Random(chunk)
    n = 0
    for _ in range(25000):
        line = _line(rng)
        for name in ("parse_command", "parse_event"):
            want = _outcome(getattr(ref, name), line)
            got = _outcome(getattr(new, name), line)
            assert got == want, (name, line)
            n += want[1] != "None"
    assert n > 3000


def test_raw_cases_match_reference():
    for line in [*_RAW, "[" * 100000, '{"a":' * 100000]:
        for name in ("parse_command", "parse_event"):
            assert _outcome(getattr(new, name), line) == _outcome(
                getattr(ref, name), line
            ), line[:40]


@pytest.mark.parametrize("seed", range(2))
def test_formatting_matches_reference(seed):
    rng = random.Random(seed)
    for _ in range(20000):
        args = [
            rng.choice([None, *_STRS[:6]]) if rng.random() < 0.7 else _value(rng)
            for _ in range(4)
        ]
        args[0] = args[0] if args[0] is not None else "start"
        for fn, call in (
            ("format_command", lambda m: m.format_command(*args)),
            (
                "format_event",
                lambda m: m.format_event(args[0], text=args[1], msg=args[2]),
            ),
        ):
            try:
                want = call(ref)
            except (TypeError, ValueError) as e:
                want = type(e).__name__
            try:
                got = call(new)
            except (TypeError, ValueError) as e:
                got = type(e).__name__
            assert got == want, (fn, args)
            if isinstance(want, str) and want.startswith("{"):
                assert repr(new.parse_command(got)) == repr(ref.parse_command(want))
