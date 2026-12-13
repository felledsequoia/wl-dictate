"""Record a real streaming session for the replay parity check.

Plays LibriSpeech chapter clips through the app's own live path in real
time: VadGate (Silero) -> StreamingSession -> Parakeet on the GPU, with
the user's streaming/VAD settings and a typing device that types nothing
(NullEmitter behind the real CorrectingEmitter + RenderProxy). Writes
``tests/fixtures/replay/NAME.{json,npz}`` (see tests/replay_harness.py).

    CUDA_VISIBLE_DEVICES=1 HF_HOME=/mnt/SSD2/hf-cache HF_HUB_OFFLINE=1 \\
      uv run python utils/record_replay.py NAME --mode correcting \\
      --clips clean-ch123286 clean-ch2273 --max-utterance-s 20
"""

from __future__ import annotations

import argparse
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests import replay_harness as rh  # noqa: E402
from wldictate import streaming  # noqa: E402
from wldictate.config import Config  # noqa: E402
from wldictate.emitter import CorrectingEmitter, NullEmitter  # noqa: E402
from wldictate.parakeet import ParakeetTranscriber  # noqa: E402
from wldictate.render import RenderProxy  # noqa: E402
from wldictate.textproc import TextFormatter  # noqa: E402
from wldictate.vad import VadGate, make_vad  # noqa: E402

CLIPS = Path("/mnt/SSD2/asrbench/data/long")
GAP_S = 2.0  # silence between clips: a real pause, then a new utterance
FRAME_S = rh.FRAME / 16000


def load_pcm(names: list[str]) -> np.ndarray:
    parts = []
    for name in names:
        with wave.open(str(CLIPS / f"{name}.wav")) as w:
            assert (
                w.getframerate() == 16000
                and w.getnchannels() == 1
                and w.getsampwidth() == 2
            )
            parts.append(np.frombuffer(w.readframes(w.getnframes()), np.int16))
        parts.append(np.zeros(int(GAP_S * 16000), np.int16))
    pcm = np.concatenate(parts)
    return pcm[: len(pcm) // rh.FRAME * rh.FRAME]


def session_kwargs(cfg: Config, mode: str, live: bool) -> dict:
    """The worker's StreamingSession arguments (worker._run_session)."""
    s = cfg.streaming
    return dict(
        infer_interval_s=s.infer_interval_s,
        min_infer_interval_s=s.min_infer_interval_s,
        min_new_audio_s=s.min_new_audio_s,
        max_buffer_s=s.max_buffer_s,
        min_speech_s=cfg.vad.min_speech_s,
        streaming_enabled=s.enabled and live,
        correcting=mode == "correcting",
        tail_confidence_min=s.tail_confidence_min,
        verify_trims=s.verify_trims and live,
        audio_context_s=s.audio_context_s if live else 0.0,
        hold_period_s=s.hold_period_s,
    )


class Logged:
    """Session proxy that logs each call as a replay event."""

    def __init__(self, rec: rh.Recorder, session, ids: dict[int, int], pcm) -> None:
        self._rec, self._s, self._ids, self._pcm = rec, session, ids, pcm

    def feed(self, frames) -> None:
        idx = [self._ids[id(f)] for f in frames]
        for f, i in zip(frames, idx):  # the gate hands back the frames it got
            assert np.array_equal(f, rh.frame_of(self._pcm, i))
        self._rec.events.append({"op": "feed", "frames": idx})
        self._s.feed(frames)

    def start_utterance(self, carry: bool = False) -> None:
        self._rec.events.append({"op": "start_utterance", "carry": carry})
        self._s.start_utterance(carry=carry)

    def finalize(self):
        self._rec.events.append({"op": "finalize"})
        final = self._s.finalize()
        self._rec.output("finalize", final)
        return final

    def __getattr__(self, op: str):
        def call() -> None:
            self._rec.events.append({"op": op})
            getattr(self._s, op)()

        return call


def run(args: argparse.Namespace) -> None:
    cfg = Config.load()
    pcm = load_pcm(args.clips)
    rec = rh.Recorder()
    streaming.ThreadPoolExecutor = rh.recording_pool(rec)
    streaming.time = rh.RecordingTimer(rec)
    transcriber = ParakeetTranscriber(cfg.parakeet_model, device="cuda")
    transcriber.load()
    correcting = args.mode == "correcting"
    device = CorrectingEmitter(NullEmitter()) if correcting else NullEmitter()
    emitter = RenderProxy(device)
    fmt = dict(
        sentence_trailing_space=cfg.typing.sentence_trailing_space,
        capitalize_sentences=cfg.typing.capitalize_sentences,
    )
    kwargs = session_kwargs(cfg, args.mode, transcriber.live_decodes)
    raw = streaming.StreamingSession(
        rh.RecordingTranscriber(rec, transcriber),
        TextFormatter(**fmt),
        rh.RecordingEmitter(rec, emitter, correcting),
        on_commit=lambda text: rec.output("commit", text),
        on_error=lambda msg: rec.output("error", msg),
        clock=rh.RecordingClock(rec),
        **kwargs,
    )
    gate = VadGate(
        make_vad(cfg.vad.backend),
        onset=cfg.vad.onset,
        offset=cfg.vad.offset,
        onset_frames=cfg.vad.onset_frames,
        min_silence_ms=cfg.vad.min_silence_ms,
        pre_roll_ms=cfg.vad.pre_roll_ms,
        max_utterance_s=args.max_utterance_s,
        speculative_silence_ms=cfg.vad.speculative_silence_ms,
    )
    ids: dict[int, int] = {}
    session = Logged(rec, raw, ids, pcm)
    play(pcm, gate, session, ids)
    flush = gate.flush()
    if flush.utterance_ended:
        session.finalize()
    session.stop()
    emitter.close()
    meta = {
        "clips": args.clips,
        "gap_s": GAP_S,
        "mode": args.mode,
        "max_utterance_s": args.max_utterance_s,
        "model": cfg.parakeet_model,
        "session": kwargs,
        "formatter": fmt,
        "publish": True,
        "live_decodes": transcriber.live_decodes,
    }
    rec.save(rh.FIXTURES / args.name, meta, pcm)
    n_out = {k: sum(o[0] == k for o in rec.out) for k in {o[0] for o in rec.out}}
    print(
        f"{args.name}: {len(pcm) / 16000:.1f} s, {len(rec.events)} events, "
        f"{len(rec.decodes)} decodes, out {n_out}"
    )


def play(pcm: np.ndarray, gate: VadGate, session: Logged, ids: dict[int, int]) -> None:
    """The worker loop (worker._run_session), paced at real time."""
    n_frames = len(pcm) // rh.FRAME
    fed = 0
    t0 = time.monotonic()
    while fed < n_frames:
        due = min(n_frames, int((time.monotonic() - t0) / FRAME_S))
        while fed < due:
            frame = rh.frame_of(pcm, fed)
            ids[id(frame)] = fed
            fed += 1
            step(gate.process(frame), session)
        session.tick()
        time.sleep(0.01)


def step(result, session: Logged) -> None:
    if result.utterance_started:
        session.start_utterance()
    if result.speech_frames:
        session.feed(result.speech_frames)
    if result.speculation_cancelled:
        session.cancel_speculation()
    if result.utterance_maybe_ended:
        session.speculate_final()
    if result.utterance_ended:
        session.finalize()
        if result.utterance_restarted:
            session.start_utterance(carry=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("name")
    p.add_argument("--mode", choices=("correcting", "commit"), default="correcting")
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--max-utterance-s", type=float, default=120.0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
