"""Parity for lexicon_live (docs/rust-port-harness.md): mined-file
parsing, lexicon entries, the fixer/corrector decision and the reload
cache, Rust vs the Python reference."""

from __future__ import annotations

import json
import os
import random

import pytest

from tests.py_reference import lexicon_live as ref
from wldictate import lexicon_live as new
from wldictate.config import Config

_WORDS = [
    "Hyprland",
    "harvestr",
    "wl-dictate",
    "Kubernetes",
    "nvim",
    "Pipewire",
    "foo",
    "bar",
]
_HEARD = [
    "hyperland",
    "harvester",
    "wild dictate",
    "cube are net is",
    "foo",
    "pipe wire",
]
_TEXTS = [
    "the hyperland config and harvester bot",
    "ask wild dictate about pipe wire",
    "foo bar baz Kubernetes cube are net is",
    "two harvesters ran on nothing new",
    "",
]
_LINE_BREAKS = ["\n", "\r\n", "\r", "\u2028", "\x0c", "\x1c", "\x85"]


def _mined_text(rng):
    lines = [
        rng.choice([*_WORDS, "", " ", "\t", "Ǆungle", "\ufeffBOM"])
        for _ in range(rng.randrange(12))
    ]
    if rng.random() < 0.1:
        lines = ["w%d" % i for i in range(5003)]
    return "".join(w + rng.choice(_LINE_BREAKS) for w in lines)


def _raw_config(rng):
    raw = {}
    if rng.random() < 0.8:
        raw["word_fixes"] = {
            rng.choice(_HEARD): rng.choice(_WORDS) for _ in range(rng.randrange(4))
        }
    if rng.random() < 0.8:
        raw["lexicon"] = {
            k: rng.choice([True, False, "yes", 1])
            for k in ("enabled", "use_mined")
            if rng.random() < 0.8
        }
    if rng.random() < 0.7:
        raw["contextual"] = {"vocabulary": rng.sample(_WORDS, rng.randrange(4))}
    return raw


def _write_mined(tmp, rng):
    path = tmp / "wl-dictate" / "lexicon.txt"
    path.parent.mkdir(exist_ok=True)
    if path.is_dir():
        path.rmdir()
    k = rng.random()
    if k < 0.1:
        path.unlink(missing_ok=True)
    elif k < 0.15:
        path.unlink(missing_ok=True)
        path.mkdir()
    elif k < 0.2:
        path.write_bytes(b"ok\n\xff\xfe bad\n")
    else:
        path.write_text(_mined_text(rng), encoding="utf-8", newline="")


def _describe(built):
    return (
        type(built).__name__.replace("LexiconMatcher", "?"),
        hasattr(built, "matcher"),
        [built.apply(t) for t in _TEXTS],
    )


def _call(fn):
    try:
        return ("ok", fn())
    except ValueError:
        return ("ValueError",)


@pytest.mark.parametrize("chunk", range(3))
def test_build_and_entries_match_reference(tmp_path, monkeypatch, chunk):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    rng = random.Random(chunk)
    for _ in range(300):
        _write_mined(tmp_path, rng)
        cfg = Config.from_dict(_raw_config(rng))
        mined = rng.choice([None, None, [], rng.sample(_WORDS, 2)])
        assert _call(lambda: new.read_mined()) == _call(lambda: ref.read_mined())
        assert _call(lambda: new.entries_for(cfg, mined)) == _call(
            lambda: ref.entries_for(cfg, mined)
        )
        want = _call(lambda: _describe(ref.build(cfg, mined)))
        got = _call(lambda: _describe(new.build(cfg, mined)))
        assert got == want, cfg


def _live_run(mod, base, seed, monkeypatch):
    rng = random.Random(seed)
    base.mkdir()
    monkeypatch.setenv("XDG_DATA_HOME", str(base))
    cfg_path = base / "config.json"
    live = mod._Live()
    out = []
    t = 1_000_000
    for _ in range(25):
        k = rng.random()
        if k < 0.35:
            cfg_path.write_text(json.dumps(_raw_config(rng)))
        elif k < 0.42:
            cfg_path.write_text("{broken")
        elif k < 0.47:
            cfg_path.unlink(missing_ok=True)
        elif k < 0.65:
            _write_mined(base, rng)
            m = base / "wl-dictate" / "lexicon.txt"
            if m.is_file():
                t += rng.choice([0, 1])
                os.utime(m, (t, t))
        if cfg_path.exists() and rng.random() < 0.8:
            t += rng.choice([0, 1, 1])
            os.utime(cfg_path, (t, t + rng.random()))
        out.append(_call(lambda: _describe(live.get(cfg_path))))
    return out


@pytest.mark.parametrize("seed", range(40))
def test_live_reload_matches_reference(tmp_path, monkeypatch, seed):
    want = _live_run(ref, tmp_path / "ref", seed, monkeypatch)
    got = _live_run(new, tmp_path / "new", seed, monkeypatch)
    assert got == want
