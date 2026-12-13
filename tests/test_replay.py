"""Replay parity for the live path (docs/rust-port-harness.md, step 2).

Each fixture in ``tests/fixtures/replay/`` is a real recorded session (see
``utils/record_replay.py``). The app's ``StreamingSession`` and the
pre-port reference must type byte-identical edit streams, and both must
reproduce the recording. ``coverage`` and ``trimcut`` are compared on
every real decode window of the recordings.
"""

from __future__ import annotations

import pytest

from tests import replay_harness as rh
from tests.py_reference import coverage as py_coverage
from tests.py_reference import trimcut as py_trimcut
from wldictate import coverage, trimcut

FIXTURES = sorted(p.stem for p in rh.FIXTURES.glob("*.json"))


def app_session(transcriber, formatter, emitter, pool_factory, timer, **kwargs):
    from wldictate import streaming

    if getattr(streaming, "NATIVE", False):
        return streaming.StreamingSession(
            transcriber, formatter, emitter, _pool=pool_factory, _timer=timer, **kwargs
        )
    streaming.ThreadPoolExecutor = pool_factory
    streaming.time = timer
    return streaming.StreamingSession(transcriber, formatter, emitter, **kwargs)


@pytest.fixture(scope="module", params=FIXTURES)
def recording(request):
    return rh.load(request.param)


def test_fixtures_present():
    assert len(FIXTURES) >= 2


def test_reference_reproduces_recording(recording):
    data, pcm = recording
    assert rh.replay(data, pcm, rh.python_session) == data["out"]


def test_app_matches_reference(recording):
    data, pcm = recording
    ref = rh.replay(data, pcm, rh.python_session)
    assert rh.replay(data, pcm, app_session) == ref


def _check_window(audio, words, bad: list) -> None:
    got = coverage.lost_speech(audio, words), coverage.uncovered_speech_s(audio, words)
    want = (
        py_coverage.lost_speech(audio, words),
        py_coverage.uncovered_speech_s(audio, words),
    )
    if got != want:
        bad.append(("coverage", len(audio), got, want))
    if (coverage.speech_frames(audio) != py_coverage.speech_frames(audio)).any():
        bad.append(("speech_frames", len(audio)))
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else None
        got_cut = trimcut.gap_cut(audio, w, nxt)
        want_cut = py_trimcut.gap_cut(audio, w, nxt)
        if got_cut != want_cut:
            bad.append(("gap_cut", len(audio), i, got_cut, want_cut))


def test_coverage_and_trimcut_on_real_windows(recording):
    data, pcm = recording
    bad: list = []
    windows = [0]

    def on_decode(audio, words):
        windows[0] += 1
        _check_window(audio, words, bad)

    rh.replay(data, pcm, rh.python_session, on_decode=on_decode)
    assert windows[0] > 100
    assert not bad, bad[:5]
