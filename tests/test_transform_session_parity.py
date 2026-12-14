"""Parity for transform part 5 (docs/rust-port-harness.md): Transformer
profile checks, system prompt, app hints, screenshot policy, history turns,
error wrapping and the transform / transform_stream / prewarm flow, Rust vs
the Python reference."""

from __future__ import annotations

import random

from tests.py_reference import transform as ref
from wldictate import transform
from wldictate.config import ContextualConfig, ContextualProfile

_WORDS = [
    "",
    " ",
    "me",
    "Ünïcode",
    "ΣΑΣ",
    "İstanbul",
    "kitty",
    "KITTY",
    "Vesk",
    "ß",
    "\n  x \t",
]


class _Fake:
    def __init__(self, mod, rng, is_local, stream):
        self.mod = mod
        self.rng = rng
        self.is_local = is_local
        self.calls: list = []
        if stream:
            self.complete_stream = self._stream

    def _outcome(self):
        k = self.rng.random()
        if k < 0.15:
            return self.rng.choice(
                [RuntimeError("boom"), TimeoutError(), KeyError("k"), ValueError("")]
            )
        if k < 0.2:
            return "truncated"
        return self.rng.choice(["<think>x</think>Out.", "", "  ", '"Hi"', "plain"])

    def _raise(self, mod, out):
        if out == "truncated":
            raise mod.TransformTruncated("cut")
        if isinstance(out, BaseException):
            raise out

    def complete(self, system, messages, *, model, max_tokens):
        self.calls.append(("complete", system, messages, model, max_tokens))
        out = self._outcome()
        self._raise(self.mod, out)
        return out

    def _stream(self, system, messages, *, model, max_tokens):
        self.calls.append(("stream", system, messages, model, max_tokens))
        for _ in range(self.rng.randrange(4)):
            out = self._outcome()
            self._raise(self.mod, out)
            yield out

    def prewarm(self, system, messages, *, model):
        self.calls.append(("prewarm", system, messages, model))
        if self.rng.random() < 0.3:
            raise OSError("down")

    def user_content(self, prefix, transcript, screenshot):
        return [prefix, transcript, screenshot]


def _cfg(rng):
    profiles = {"p": ContextualProfile(model=rng.choice(["m", ""]))}
    hints = {}
    for _ in range(rng.randrange(4)):
        hints[rng.choice(_WORDS)] = rng.choice(["h1", "h2", ""])
    return ContextualConfig(
        profile=rng.choice(["p", "p", "ghost"]),
        profiles=profiles,
        persona=rng.choice(_WORDS),
        vocabulary=rng.sample(["Hyprland", "uv", "é"], rng.randrange(4)),
        app_hints=hints,
        screenshot=rng.choice(["local", "always", "off", "LOCAL"]),
    )


def _drive(mod, seed, monkeypatch):
    rng = random.Random(seed)
    cfg = _cfg(rng)
    is_local, stream, has_uc = (rng.random() < 0.5 for _ in range(3))
    fake = _Fake(mod, random.Random(seed + 1), is_local, stream)
    if not has_uc:
        fake.user_content = None  # type: ignore[assignment]
    ctx = mod.ScreenContext(
        window_class=rng.choice(_WORDS),
        window_title="t",
        selection="s",
        screenshot=b"P",
    )
    history = tuple(
        (rng.choice(_WORDS), rng.choice(_WORDS)) for _ in range(rng.randrange(3))
    )
    captured: list = []
    with monkeypatch.context() as m:
        m.setattr(mod, "make_backend", lambda *a, **k: fake)
        m.setattr(mod, "capture_context", lambda **k: captured.append(k) or ctx)
        try:
            tr = mod.Transformer(cfg)
        except mod.TransformUnavailable as e:
            return ("unavailable", str(e))
        out = [tr._system, tr._include_screenshot]
        tr.prewarm(ctx, history)
        for call in (
            lambda: tr.transform("hello", ctx if rng.random() < 0.5 else None, history),
            lambda: list(tr.transform_stream("hey", None, history)),
            lambda: tr.prefetch_context(),
        ):
            try:
                r = call()
                out.append(("ok", r if not isinstance(r, mod.ScreenContext) else "ctx"))
            except mod.TransformError as e:
                out.append((type(e).__name__, str(e), type(e.__cause__).__name__))
    return out, fake.calls, captured


def test_transformer_matches_reference(monkeypatch):
    errors = 0
    for seed in range(3000):
        got = _drive(transform, seed, monkeypatch)
        assert got == _drive(ref, seed, monkeypatch), seed
        errors += "TransformError" in repr(got)
    assert errors > 200


def test_app_hint_lowercasing_matches_reference(monkeypatch):
    rng = random.Random(9)
    pool = _WORDS + ["ǅ", "Ⅻ", "ﬃ", "ΟΔΟΣ", "Kelvin K", "ĳ"]
    for _ in range(2000):
        hints = {rng.choice(pool): str(i) for i in range(rng.randrange(5))}
        cfg = ContextualConfig(
            profiles={"p": ContextualProfile(model="m")}, profile="p", app_hints=hints
        )
        cls = "".join(rng.choice(pool) for _ in range(rng.randrange(3)))
        got = []
        for mod in (transform, ref):
            with monkeypatch.context() as m:
                m.setattr(mod, "make_backend", lambda *a, **k: object())
                got.append(mod.Transformer(cfg)._app_hint(cls))
        assert got[0] == got[1], (hints, cls)
