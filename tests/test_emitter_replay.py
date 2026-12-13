"""Replay parity for the emitter (docs/rust-port-harness.md).

Both recordings' utterance ops (begin / emit / sync) drive
``CorrectingEmitter(WtypeEmitter)`` from the native module and from the
pre-port reference, plus bulk (paste) replacements, region merges and key
presses. Every side effect is captured on one log: virtual-keyboard calls,
``subprocess.run`` argv/stdin/kwargs, clipboard reads/writes, restore
timers, vkbd failure reports and stderr lines. Faults (keyboard failures
before/after keys land, wtype exit codes, timeouts, missing binary, launch
errors) are injected from a seeded schedule; any divergence in call order
shows up as a log difference.
"""

from __future__ import annotations

import random
import subprocess
import threading
from types import SimpleNamespace

import pytest

from tests import replay_harness as rh
from tests.py_reference import emitter as ref
from wldictate import emitter as native

FIXTURES = sorted(p.stem for p in rh.FIXTURES.glob("*.json"))
SEEDS = (0, 1, 2, 3)
LONG = "The quick brown fox jumps over the lazy dog. " * 4  # >= paste minimum


class World:
    """Scripted host shared by the keyboard, subprocess and clipboard."""

    def __init__(self, seed: int | None) -> None:
        self.rng = random.Random(seed)
        self.faulty = seed is not None
        self.log: list = []
        self.sent = 0
        self.clip: str | None = "previous clip"

    def draw(self, choices: tuple[str, ...]) -> str:
        if not self.faulty or self.rng.random() < 0.75:
            return choices[0]
        return self.rng.choice(choices[1:])

    # keyboard
    def key_op(self, name: str, *args) -> None:
        self.log.append(("vk", name, args))
        mode = self.draw(("ok", "before", "after"))
        if mode == "after":
            self.sent += 1
        if mode != "ok":
            raise RuntimeError(f"{name} failed ({mode})")
        self.sent += 1

    def run(self, cmd, **kw):
        extra = {k: v for k, v in kw.items() if k != "env"}
        self.log.append(("run", list(cmd), sorted(extra.items(), key=str)))
        mode = self.draw(("ok", "rc", "timeout", "missing", "oserror", "other"))
        if mode == "timeout":
            raise subprocess.TimeoutExpired(cmd, float(kw["timeout"]))
        if mode == "missing":
            raise FileNotFoundError(2, "No such file or directory")
        if mode == "oserror":
            raise PermissionError(13, "Permission denied")
        if mode == "other":  # not an OSError: rewrite propagates it
            raise ValueError("bad")
        return SimpleNamespace(
            returncode=1 if mode == "rc" else 0, stdout="", stderr="  boom \n"
        )


class Kb:
    def __init__(self, world: World) -> None:
        self.w = world

    @property
    def keys_sent(self) -> int:
        return self.w.sent

    def type_backspaces(self, count, delay_ms=0):
        self.w.key_op("bs", count, delay_ms)

    def type_text(self, text, delay_ms=0):
        self.w.key_op("text", text, delay_ms)

    def press_named(self, keysym, delay_ms=0):
        self.w.key_op("press", keysym)

    def ctrl_tap(self, ch):
        self.w.key_op("ctrl", ch)


class Timer:
    """Records the restore timer instead of starting a thread."""

    log: list

    def __init__(self, delay, fn, args=()) -> None:
        Timer.log.append(("timer", delay, fn.__name__, tuple(args)))
        self.daemon = False

    def start(self) -> None:
        Timer.log.append(("timer-start", self.daemon))


def _device(mod, world: World, use_vkbd: bool):
    dev = mod.WtypeEmitter(delay_ms=3, press_delay_ms=7)
    dev._vkbd = lambda: Kb(world) if use_vkbd else None
    dev._vkbd_failed = lambda e: world.log.append(("vkbd-failed", str(e)))
    dev._focused_window_class = lambda: "Vesktop"

    def read():
        world.log.append(("clip-read",))
        return world.clip

    def write(text):
        world.log.append(("clip-write", text))
        return world.draw(("ok", "fail")) == "ok"

    dev._read_clipboard = read
    dev._write_clipboard = write
    return dev


def _ops(data: dict) -> list:
    ops = [o[:2] for o in data["out"] if o[0] in ("begin", "emit", "sync")]
    return ops + [
        ("sync-bulk", LONG),
        ("merge",),
        ("sync-bulk", LONG.upper()),
        ("press", "Return"),
        ("begin", False),
        ("sync-capped", "x" * 30),
        ("sync-capped", ""),
        ("reset",),
        ("emit", "tail -dash"),
    ]


def _apply(em, op):
    kind = op[0]
    if kind == "begin":
        return em.begin_utterance(op[1])
    if kind == "emit":
        return em.emit(op[1])
    if kind == "sync":
        return em.sync(op[1])
    if kind == "sync-bulk":
        return em.sync(op[1], max_backspaces=10_000, bulk=True)
    if kind == "sync-capped":
        return em.sync(op[1], max_backspaces=4)
    if kind == "merge":
        return em.merge_previous()
    if kind == "press":
        return em.press_key(op[1])
    return em.reset_regions()


def _replay(mod, data, seed, use_vkbd, monkeypatch, capsys) -> list:
    world = World(seed)
    Timer.log = world.log
    monkeypatch.setattr(subprocess, "run", world.run)
    monkeypatch.setattr(threading, "Timer", Timer)
    em = mod.CorrectingEmitter(_device(mod, world, use_vkbd))
    for op in _ops(data):
        try:
            res = _apply(em, op)
        except ValueError as e:
            res = ("raised", str(e))
        world.log.append(
            ("op", op[0], res, em.logical, em.previous_logical, em.previous_len)
        )
    world.log.append(("stderr", capsys.readouterr().err))
    return world.log


@pytest.mark.parametrize("use_vkbd", [True, False], ids=["vkbd", "wtype"])
@pytest.mark.parametrize("seed", (None, *SEEDS), ids=lambda s: f"seed{s}")
@pytest.mark.parametrize("name", FIXTURES)
def test_emitter_matches_reference(name, seed, use_vkbd, monkeypatch, capsys):
    data = rh.load(name)[0]
    want = _replay(ref, data, seed, use_vkbd, monkeypatch, capsys)
    got = _replay(native, data, seed, use_vkbd, monkeypatch, capsys)
    assert got == want
    assert len(got) > (50 if seed is None else 20)
    if seed is None:  # the clean run must exercise paste and plain typing
        kinds = {e[1] if e[0] == "vk" else e[0] for e in got}
        assert {"timer", "clip-write"} <= kinds
        assert ("ctrl" in kinds) == use_vkbd
