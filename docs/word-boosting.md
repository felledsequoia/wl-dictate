# Decode-time word boosting for Parakeet — research note

Question: can we make Parakeet get jargon right (Hyprland, ggml, Ollama...)
by nudging the decoder toward a word list, instead of fixing the text
afterwards with `word_fixes`?

**Verdict: don't ship. Keep post-recognition fixes.** Boosting only matches
them when pushed so hard that normal speech starts to break.

## What was built (prototype only, `utils/`; removed with the Python program, recover with `git show python-final:utils/<file>`, see docs/python-removal.md)

- `word_boost.py` — greedy TDT decoder for onnx-asr with a token trie of
  the wanted words. A token that continues (or starts) a wanted word gets
  a bonus on its score before the argmax. Optional "two-stage" mode never
  overrides a blank (the model heard nothing), as in NeMo.
- `word_boost_clips.py` — makes jargon test clips with espeak-ng.
- `word_boost_eval.py` — scores everything.

## Test setup

- 126 espeak-ng clips, 15 jargon terms, 3 voices. Half the sentences are
  "train" (post-fix rules are learned only from voice 0 of these, 14
  rules, from the mistakes observed there); the rest is held out.
- "seen" = the clips the rules were learned from (not a fair test).
  Held-out = new voice and/or new sentence (the mistakes differ, so
  spelling variants appear). **Held-out is the number that matters.**
- LibriSpeech dummy set = regression check on ordinary speech.
- Caveat: espeak is robotic TTS, so absolute numbers won't transfer to a
  real voice; the comparison on identical audio is what counts.

## Numbers (WER %, lower is better; term acc %, higher is better)

| Method | Jargon WER (held-out) | Term acc (held-out) | Jargon WER (seen) | LibriSpeech WER |
|---|---|---|---|---|
| plain | 18.93 | 35.3 | 16.76 | 2.87 |
| **post-fix rules** | **12.58** | **64.7** | 2.89 (term 100) | **2.87** |
| boost w=3 start=0 | 16.82 | 42.3 | 13.87 | 2.87 |
| boost w=4 start=0.5 | 16.26 | 50.6 | 13.29 | 4.00 |
| boost w=6 start=1.0 | 22.94 | 50.0 | 20.81 | 10.87 |
| boost w=2 two-stage | 17.37 | 39.7 | – | 2.87 |
| boost w=4 start=0.5 two-stage | 16.82 | 48.7 | – | 2.87 |
| boost w=8 start=0.5 two-stage | 13.36 | 63.5 | – | 3.48 |
| boost w=8 start=1.0 two-stage | 31.18 | 48.1 | – | 16.00 |

`w` = bonus size, `start` = extra bonus on the first token of a word.
Held-out post-fix breakdown: new voice 13.01 / 61.1, new sentence
10.87 / 70.6, both new 13.04 / 64.7.

Reading it: safe boosts (no LibriSpeech damage) lift term accuracy only
from 35 to ~42–49%. The best boost (w=8 two-stage) roughly ties the fixes
on jargon (13.4 vs 12.6) but costs +0.6 WER on ordinary speech, and one
notch stronger it collapses. The fixes win or tie everywhere with zero
regression. Boosting also does not need the mistakes to be observed first
(a real advantage), but it needs per-word tuning of strengths to stay safe.

## Latency (GPU 1, ms per ~clip, 20 clips, 3 repeats)

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| plain | 65.2 | 60.6 | 59.7 |
| boost w=3 | 63.3 | 63.1 | 63.1 |
| boost w=8 two-stage | 62.3 | 68.7 | 64.5 |

Overhead ≈ 0–8%, within noise: the trie lookup is cheap next to the
network. (An earlier first run showed 1.2–2.3 s per clip; that was the
CPU provider/warmup and not comparable.)

## parakeet.cpp verdict: no hook

`include/parakeet_capi.h` has no hotword/boost/bias API. The closest
thing is `parakeet_capi_transcribe_pcm_logits` (CTC head logits, intended
for an external decoder such as pyctcdecode + hotwords). That is the CTC
head, not the TDT decoder we use, so boosting there means writing our own
decoder against raw logits. Adding a true hook would require patching the
C++ decoder. Not worth it given the result above.

## Recommendation

- Keep using `word_fixes` for known jargon (cheap, deterministic, no
  regression, 64.7% → 100% on seen mistakes).
- Not wired in: no config flag, no `wldictate/parakeet.py` hook.
- Revisit only if mistakes become too varied to list by hand. Then try
  two-stage boosting with small bonus (w≈4) on top of the fixes, and
  evaluate with a real voice, not espeak.

Reproduce (at tag `python-final`): `utils/word_boost_clips.py OUT`, then
`WB_TWO_STAGE=1 utils/word_boost_eval.py OUT <libri_dir> res.json`
(`WB_CPU=1` for CPU).
