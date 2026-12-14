"""Parity for the hands-free port (docs/rust-port-harness.md).

- BPE: the Rust SentencePiece encoder vs ``sentencepiece`` on the spotter's
  ``bpe.model`` (random letter strings and words built from the model's
  own pieces): identical pieces.
- Keyword lines: identical to the reference for phrase sets.
- Spotting: espeak-ng speaks the wake/stop phrases (several voices and
  speeds) with the replay recordings as near-miss speech around them;
  native and reference spotters (same model, same keywords) are fed the
  same 512-sample frames and must report the same key on the same frame.
- Text helpers: normalize / strip against the reference on the replay
  transcripts' sentence tails.
"""

from __future__ import annotations

import random
import shutil
import string
import subprocess

import numpy as np
import pytest

from tests import replay_harness as rh
from tests.py_reference import handsfree as ref
from wldictate import handsfree as hf

MODEL = hf.model_dir()
pytestmark = pytest.mark.skipif(
    not hf._model_present(MODEL), reason="wake-word model not downloaded"
)
PHRASES = {hf.WAKE_KEY: "hey dictate", hf.STOP_KEY: "stop dictation"}


def _sp():
    import sentencepiece

    return sentencepiece.SentencePieceProcessor(model_file=str(MODEL / "bpe.model"))


def _cases() -> list[str]:
    rng = random.Random(7)
    sp = _sp()
    pieces = [sp.id_to_piece(i).lstrip("\u2581") for i in range(3, sp.get_piece_size())]
    pieces = [p for p in pieces if p and p.isalpha()]
    out = ["HEY DICTATE", "STOP DICTATION", "", " ", "  A  B  "]
    for i in range(20000):
        if i % 2:
            words = [
                "".join(rng.choices(pieces, k=rng.randint(1, 4))) for _ in range(3)
            ]
            out.append(" ".join(words))
        else:
            alphabet = string.ascii_uppercase + "  "
            out.append("".join(rng.choices(alphabet, k=rng.randint(1, 25))))
    return out


def test_bpe_matches_sentencepiece():
    from wldictate_native import spm_encode

    sp, path = _sp(), str(MODEL / "bpe.model")
    bad = [c for c in _cases() if spm_encode(path, c) != sp.encode(c, out_type=str)]
    assert bad == []


@pytest.mark.parametrize(
    "phrases",
    [
        PHRASES,
        {hf.WAKE_KEY: "Hey, Ronin!", hf.STOP_KEY: ""},
        {hf.WAKE_KEY: "okay computer"},
    ],
)
def test_keyword_lines_match(phrases):
    sp = _sp()
    usable = {k: ref.normalize_phrase(v) for k, v in phrases.items() if v}
    usable = {k: v for k, v in usable.items() if ref._RE_PHRASE.match(v)}
    lines = [
        " ".join(sp.encode(v.upper(), out_type=str)) + f" @{k}"
        for k, v in usable.items()
    ]
    want = "\n".join(lines) + "\n"
    assert hf._keywords_text(MODEL, phrases) == (want if usable else None)


def _say(text: str, voice: str, speed: int) -> np.ndarray:
    raw = subprocess.run(
        ["espeak-ng", "-v", voice, "-s", str(speed), "--stdout", text],
        capture_output=True,
        check=True,
    ).stdout
    rate = int.from_bytes(raw[24:28], "little")
    x = np.frombuffer(raw[44:], dtype=np.int16).astype(np.float32) / 32768.0
    t = np.arange(int(len(x) * 16000 / rate)) * (rate / 16000)
    return np.interp(t, np.arange(len(x)), x).astype(np.float32)


def _clip() -> np.ndarray:
    speech = rh.load(sorted(p.stem for p in rh.FIXTURES.glob("*.json"))[0])[1]
    speech = speech.astype(np.float32) / 32768.0
    gap = np.zeros(8000, np.float32)
    parts = [speech[: 16000 * 8], gap]
    for voice in ("en-us", "en-gb", "en-us+f3"):
        for speed in (130, 175):
            for text in (
                "hey dictate",
                "stop dictation",
                "hey dictator",
                "stop the station",
            ):
                parts += [_say(text, voice, speed), gap]
    parts.append(speech[16000 * 8 : 16000 * 16])
    x = np.concatenate(parts)
    return x[: len(x) // 512 * 512]


@pytest.mark.skipif(shutil.which("espeak-ng") is None, reason="espeak-ng missing")
def test_spotting_matches_reference():
    x = _clip().reshape(-1, 512)
    got_s = hf.PhraseSpotter(MODEL, PHRASES, 0.15, 2.0).new_stream()
    want_s = ref.PhraseSpotter(MODEL, PHRASES, 0.15, 2.0).new_stream()
    got = [(i, k) for i, f in enumerate(x) if (k := got_s.feed(f))]
    want = [(i, k) for i, f in enumerate(x) if (k := want_s.feed(f))]
    assert got == want
    assert {k for _, k in want} == {hf.WAKE_KEY, hf.STOP_KEY}


def test_text_helpers_match():
    tails = []
    for name in sorted(p.stem for p in rh.FIXTURES.glob("*.json")):
        decodes = rh.load(name)[0]["decodes"]
        text = "".join(w[0] for d in decodes if d["final"] for w in d["words"])
        words = text.split()
        tails += [" " + " ".join(words[i : i + 6]) for i in range(0, len(words), 3)]
    tails += [
        " Hello. Stop dictation.",
        "Stop dictation.",
        " Dop dictation!",
        "x\tStop\u00a0tactic",
    ]
    for t in tails:
        for phrase in ("stop dictation", "Stop, dictation!", "", "end"):
            assert hf.strip_trailing_phrase(t, phrase) == ref.strip_trailing_phrase(
                t, phrase
            )
        assert hf.normalize_phrase(t) == ref.normalize_phrase(t)
