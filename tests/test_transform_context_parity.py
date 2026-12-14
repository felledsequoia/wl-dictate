"""Parity for transform part 2 (docs/rust-port-harness.md): screen context
capture (wl-paste, hyprctl + grim screenshot), Rust vs the Python
reference, over random command results and failures."""

from __future__ import annotations

import json
import random
import subprocess
from types import SimpleNamespace

from tests.py_reference import transform as ref
from wldictate import transform


class _Base(BaseException):
    pass


def _window_json(rng: random.Random) -> str:
    def num():
        return rng.choice(
            [0, 1, -3, 800, 1120, 1121, 2240, 4000, 1.5, 0.0, 1e17, 2e-5, True, False]
        )

    if rng.random() < 0.5:  # a real window
        return json.dumps({"at": [rng.randrange(0, 3000), 40], "size": [num(), num()]})
    at = rng.choice([[num(), num()], "ab", "abc", [1], None, [1, "x"], [None, 2.5]])
    size = rng.choice([[num(), num()], [num()], "ab", ["8", 6], None, [3, None]])
    data: object = {"at": at, "size": size}
    if rng.random() < 0.1:
        data = rng.choice([[], "x", {"at": at}, {"size": size}])
    text = json.dumps(data)
    return rng.choice([text, text, text, "not json", ""])


def _outcome(rng: random.Random):
    k = rng.random()
    if k < 0.06:
        return _Base("interrupted")
    if k < 0.18:
        return rng.choice([TimeoutError("slow"), FileNotFoundError("gone")])
    return None


def _script(seed: int):
    rng = random.Random(seed)
    results = {
        "wl-paste": [
            (
                _outcome(rng),
                rng.choice([0, 0, 1, -9]),
                rng.choice(["sel", "", "x" * 70, "PNG\x00bin", "é🙂", " a\nb "]),
            )
            for _ in range(2)
        ],
        "hyprctl": (_outcome(rng), rng.choice([0, 0, 0, 1]), _window_json(rng)),
        "grim": (_outcome(rng), rng.choice([0, 0, 2]), rng.choice([b"PNG", b""])),
    }
    window = rng.choice([("kitty", "zsh"), ("", ""), ("firefox", "t" * 350)])
    opts = dict(
        max_chars=rng.choice([0, 5, 64, 4000]),
        include_screenshot=rng.random() < 0.7,
    )
    return results, window, opts


def _drive(mod, seed: int, monkeypatch):
    results, window, opts = _script(seed)
    calls: list = []
    pastes = iter(results["wl-paste"])

    def run(cmd, **kw):
        calls.append((list(cmd), sorted(kw.items(), key=lambda x: x[0])))
        err, rc, out = next(pastes) if cmd[0] == "wl-paste" else results[cmd[0]]
        if err is not None:
            raise err
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")

    with monkeypatch.context() as m:
        m.setattr(subprocess, "run", run)
        m.setattr(mod, "focused_window", lambda env: window)
        try:
            out = mod.capture_context(env={"A": "1"}, **opts)
            out = (
                out.window_class,
                out.window_title,
                out.selection,
                out.clipboard,
                out.screenshot,
            )
        except _Base as e:
            out = ("raised", str(e))
    return out, calls


def test_capture_context_matches_reference(monkeypatch):
    shots = errors = 0
    for seed in range(4000):
        got = _drive(transform, seed, monkeypatch)
        assert got == _drive(ref, seed, monkeypatch), seed
        shots += got[0][-1] == b"PNG"
        errors += got[0][0] == "raised"
    assert shots > 80 and errors > 100
