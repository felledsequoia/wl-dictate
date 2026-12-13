"""Replay parity for the render thread (docs/rust-port-harness.md, step 3).

The recordings in ``tests/fixtures/replay/`` hold every call the live
session made on its emitter (``begin``, ``publish``, ``sync``, ``emit``)
and what each returned. That stream is driven through ``RenderProxy`` over
the real ``CorrectingEmitter`` and a device that records every keystroke
batch, once with the app's (native) proxy and once with the pre-port
reference. Device ops and return values must be byte-identical, and the
returns must match the recording.
"""

from __future__ import annotations

import pytest

from tests import replay_harness as rh
from tests.py_reference.render import RenderProxy as RefProxy
from wldictate.emitter import CorrectingEmitter, Emitter
from wldictate.render import RenderProxy

FIXTURES = sorted(p.stem for p in rh.FIXTURES.glob("*.json"))


class Device(Emitter):
    """Applies and records every keystroke batch."""

    def __init__(self) -> None:
        self.ops: list[tuple] = []
        self.screen = ""

    def emit(self, text):
        self.ops.append(("emit", text))
        self.screen += text
        return True

    def rewrite(self, backspaces, text):
        self.ops.append(("rewrite", backspaces, text))
        self.screen = self.screen[: len(self.screen) - backspaces] + text
        return text


def _drive(proxy_cls, data: dict, *, settle: bool) -> tuple[list, list, str]:
    correcting = data["meta"]["session"].get("correcting", False)
    device = Device()
    errors: list[str] = []
    proxy = proxy_cls(
        CorrectingEmitter(device) if correcting else device, on_error=errors.append
    )
    returns = []
    try:
        for op in data["out"]:
            kind = op[0]
            if kind == "begin":
                proxy.begin_utterance(op[1])
            elif kind == "publish":
                proxy.publish(op[1])
                if settle:
                    proxy.flush()  # one render per publish: deterministic
            elif kind in ("emit", "sync"):
                returns.append([kind, getattr(proxy, kind)(op[1])])
        proxy.flush()
    finally:
        proxy.close()
    return device.ops + [("errors", errors)], returns, device.screen


@pytest.fixture(scope="module", params=FIXTURES)
def recording(request):
    return rh.load(request.param)[0]


def test_render_matches_reference_and_recording(recording):
    want = [[o[0], o[2]] for o in recording["out"] if o[0] in ("emit", "sync")]
    ref = _drive(RefProxy, recording, settle=True)
    got = _drive(RenderProxy, recording, settle=True)
    assert got == ref
    assert got[1] == want
    assert got[0][:-1], "recording drove no device ops"


def test_render_coalesced_reaches_same_screen(recording):
    """Without a flush per publish, renders coalesce (timing-dependent);
    the final screen and the barrier results must still agree."""
    _, ref_returns, ref_screen = _drive(RefProxy, recording, settle=False)
    _, returns, screen = _drive(RenderProxy, recording, settle=False)
    assert (returns, screen) == (ref_returns, ref_screen)
