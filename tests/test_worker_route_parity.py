"""Parity for worker part 1 (docs/rust-port-harness.md): utterance routing
and the join timeout, Rust vs the Python reference, over random
utterances, emitter kinds, coordinators and injected failures."""

from __future__ import annotations

import random

from tests.py_reference import worker as ref
from wldictate import worker
from wldictate.config import Config
from wldictate.emitter import CorrectingEmitter

_TEXTS = [
    "Scratch that. ",
    "scratch that",
    "New line. ",
    "Press enter. ",
    "Press tab.",
    "Press escape. ",
    "Copy that. ",
    "Literally scratch that. ",
    " Literally send the raw text.",
    "Literally.",
    "Stop dictation. ",
    "stop dictation",
    "Send the report. Stop dictation.",
    "send the report stop",
    "Hello there. ",
    "the new line of products",
    "",
    None,
    "   ",
    "Stop, dictation!",
    "Stopp dictation. ",
]
_PHRASES = ["", "stop dictation", "Stop Dictation.", "over"]
_PREV = ["", " prev. ", "   ", "Line\n"]


class _Boom(RuntimeError):
    pass


def _objects(rng: random.Random, log: list, fail_at: int | None):
    calls = [0]

    def rec(*entry):
        calls[0] += 1
        log.append(entry)
        if fail_at is not None and calls[0] == fail_at:
            raise _Boom(f"fail at {entry[0]}")

    prev = rng.choice(_PREV)

    class Emitter:
        def sync(self, t):
            rec("sync", t)
            return True

        def merge_previous(self):
            rec("merge_previous")

        def press_key(self, k):
            rec("press_key", k)

        def reset_regions(self):
            rec("reset_regions")

        def set_clipboard(self, t):
            rec("set_clipboard", t)

        @property
        def previous_logical(self):
            rec("previous_logical")
            return prev

    class Correcting(CorrectingEmitter):
        def __init__(self):  # noqa: D107 - no device: calls are only logged
            pass

    for name in (
        "sync",
        "merge_previous",
        "press_key",
        "reset_regions",
        "set_clipboard",
    ):
        setattr(Correcting, name, getattr(Emitter, name))
    Correcting.previous_logical = Emitter.previous_logical

    class Wrapped:
        def __init__(self, inner):
            self.wrapped = inner

        def __getattr__(self, n):
            return getattr(self.wrapped, n)

    class Formatter:
        def reseed(self, t):
            rec("reseed", t)

    class Coordinator:
        def submit(self, t, merge_all=False):
            rec("submit", t, merge_all)

    kind = rng.randrange(3)
    emitter = [Emitter(), Correcting(), Wrapped(Correcting())][kind]
    coordinator = Coordinator() if rng.random() < 0.5 else None
    return emitter, Formatter(), coordinator


def _call(mod, seed: int):
    rng = random.Random(seed)
    fail_at = rng.choice([None, None, 1, 2, 3])
    log: list = []
    emitter, formatter, coordinator = _objects(rng, log, fail_at)
    final = rng.choice(_TEXTS)
    op = rng.randrange(3)
    merge_all = rng.random() < 0.3
    phrase = rng.choice(_PHRASES)
    try:
        if op == 0:
            out = mod._handle_final(
                final, emitter, formatter, coordinator, merge_all, phrase
            )
        elif op == 1:
            out = mod._finish_voice_stop(
                final,
                emitter,
                formatter,
                coordinator,
                phrase or "stop dictation",
                merge_all,
            )
        else:
            action = rng.choice(
                ["scratch", "newline", "enter", "tab", "escape", "copy", "zap"]
            )
            out = mod._execute_voice_command(action, emitter, formatter)
    except _Boom as e:
        out = f"raised {e}"
    return out, log


def test_routing_matches_reference():
    for seed in range(3000):
        assert _call(worker, seed) == _call(ref, seed), seed


def test_join_timeout_matches_reference():
    for engine in ("parakeet", "parakeet-batch", "whisper", "cloud"):
        for t in (1.0, 12.5, 60.0):
            cfg = Config.from_dict({"engine": engine, "contextual": {"timeout_s": t}})
            assert worker.session_join_timeout(cfg) == ref.session_join_timeout(cfg)
