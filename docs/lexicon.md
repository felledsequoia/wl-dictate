# Personal lexicon

Parakeet cannot be told your words, so a name like *harvestr* comes out as
"harvester" and *wl-dictate* as "wild dictate". The lexicon fixes that after
recognition: a heard word (or run of two or three) is swapped for an entry
from your list when it **sounds the same and is spelled almost the same**.

Off by default. Turn it on in Settings (*Personal lexicon*)
(`lexicon.enabled`). `lexicon.use_mined` (default on) adds the mined list.

## Where the words come from

1. `lexicon.words`: the **My words** list (Settings > Typing, under the
   switches). Plain words, one per line. Live: a change applies on the next
   sentence, no restart. Needs `lexicon.enabled`.
2. The "wanted" side of your Word fixes.
3. `contextual.vocabulary`.
4. The words file (`lexicon.use_mined`): one word per line, blank lines skipped,
   no comment syntax (a `#` line would be taken as a word). By default
   `$XDG_DATA_HOME/wl-dictate/lexicon.txt`; `lexicon.mined_path` points it at
   another file (`~` allowed; empty = the default). In Settings > Typing the
   **Words file** row shows the path and word count and has **Open** (creates
   the file empty, mode 0600, if missing, then `xdg-open`), **Browse…** (the
   desktop portal's file dialog, filter `*.txt` or all files; picking a file also
   turns `use_mined` on) and **Reset** (back to the default). Live: the
   worker re-reads the file when its modification time or the path changes, so
   an edit applies on the next sentence. A missing or unreadable file is
   logged as a warning in the worker log and skipped; dictation carries on. A
   file that is not valid UTF-8 is logged and the word fixes and lexicon stay
   off until it is fixed (as before).
   The standard file is written by `utils/mine_lexicon.py` from your own text:
   Hermes chat messages, Obsidian vaults and git
   commit subjects. Run `python3 utils/mine_lexicon.py`. It writes
   `~/.local/share/wl-dictate/lexicon.txt` (mode 0600), prints counts only, and
   never writes into the repo. Ordinary English, emails, URLs, paths, hashes and
   one-off typos are dropped; a word needs 3+ uses in 2+ documents. Reads the
   newest 6000 chat messages so it finishes in about 3 minutes.

## When it changes a word

All of these must hold, otherwise the text is left alone:

- the word is not among the 25,000 most common English words;
- one word needs 5+ letters; a run of words needs 7+ letters and at least one
  word outside the 8,000 most common (so "rate limit" and "the only" are safe);
- the sound keys (`rust/wldictate-core/src/phonetic.rs`) match, or differ by one edit (4+ letters,
  same first letter);
- spelling similarity is at least 0.75 (one word) or 0.8 (a run);
- two different entries are not equally good.

Deterministic, no model. Roughly 0.2 to 0.5 ms for a whole dictated clip, so
the 0.3 s live re-render is unaffected.

## Measured (Parakeet on GPU1, Dec 2026)

| Test | Without | With lexicon |
|---|---|---|
| LibriSpeech, 73 clips, 1150 words, 3025 entries: words changed | 0 | 0 |
| LibriSpeech WER | 2.61% | 2.61% |
| Jargon (espeak-ng, 40 sentences, 365 words), 25 neutral terms only: WER | 7.95% | 5.21% |
| same: term accuracy (46 terms) | 60.9% | 87.0% |
| Jargon, terms + 3000 mined entries: WER | 7.95% | 6.03% |
| same: term accuracy | 60.9% | 82.6% |

Time per call: 0.16 to 0.23 ms per clip (about 15 words).

Tuning story: the first version changed 5 words on LibriSpeech (WER 2.61 → 3.04%),
all from two-to-three-word runs of ordinary words ("the only", "rate limit"). The
8,000-word rule above removed them. Cost: jargon WER with the 25 terms went from
4.38% to 4.93%, and with terms + mined from 5.48% to 5.75%, because a few true
two-word jargon fixes now need a rarer word. Zero false changes was chosen over that.

Plurals: a heard "s"/"es" ending is kept. The plural of a lexicon word is
left alone, and a misheard plural is fixed to the plural ("harvesters" ->
"harvestrs"). Before this, plurals were turned into the singular. Cost on the
jargon clips: one clip where the recognizer added an "s" the speaker did not
say now keeps it (WER 4.93% -> 5.21% terms only, 5.75% -> 6.03% with mined).

## Caveats

- espeak-ng speech is a proxy for your voice. A sibling run of other espeak
  clips found plain Parakeet at 18.6% WER, 35.5% term accuracy; this set is
  easier (7.95%, 60.9%), so compare only the with/without delta.
- The 25 terms were listed in `utils/eval_lexicon.py` (removed with the Python program; `git show python-final:utils/eval_lexicon.py`, see docs/python-removal.md), so that run is
  optimistic; the mined-only gain (no hand-made list) is the realistic floor.
- Mined entries can compete: adding 3000 words cost ~0.9 point of jargon WER
  against terms alone (equal-score entries cancel each other out).
- 73 LibriSpeech clips is a small sample; zero false changes is not a proof of
  zero.
- A sound-alike swap can only pick a word already in your lexicon.
- `rust/wl-dictate/assets/common_words.txt` (50k words, 409 KB, from `wordfreq`) is the
  filter for mining and protection. Protection uses the top 25k; mining needs
  the full 50k so rarer ordinary words are not mined as "yours". Eval:
  `utils/eval_lexicon.py` (transcribe, then score) (removed with the Python program; `git show python-final:utils/eval_lexicon.py`, see docs/python-removal.md).
