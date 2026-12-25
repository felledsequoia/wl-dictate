# Rewriting wl-dictate in Rust

This is a plan, not a promise. It lists every Python module, what it does,
and how it would be written in Rust. Done so far: the toggle
client (`rust/wl-dictate-toggle`) and notifications (`rust/wldictate-io`,
the first module loaded through PyO3).

## Why, and what it will not fix

What Rust would give, measured or estimated against v1.8.0:

| | Python now | Rust (estimate) | Rust (measured, 2026-12-14) |
|---|---|---|---|
| Release binary | 99 MiB (measured: 93.5 MiB dist) | 20–35 MB | 40.4 MiB (42.4 MB); over the estimate |
| Binary start | 1.4–1.9 s (unpacks itself every run; measured `--help` 1.48 s, `--check-models --json` 2.46 s) | under 0.1 s | `--help` 2 ms, `--check-models --json` 53 ms |
| Key press to tray (`--toggle`) | 55 ms from source, 1.4 s from the binary | 1 ms (measured, done) | not verified: tray not ported |
| Tray memory | 88 MB | 10–20 MB | not verified: tray not ported |
| Decode time | 28–40 ms on an idle RTX 3090 | about the same | 2 s window p50 28.3 ms (onnx-asr 32.2); 20 s window 123 ms (184) |
| Worker memory | 1.5 GB | about the same | 1352 MiB at ready (Python 1430 MiB) |

Measured column: `utils/measure_port.py`, raw numbers in
`rust-port-measure.json`, method and caveats in `rust-port-log.md` (45).

Decode time and worker memory are ONNX Runtime and the model. They do not
change with the language. A half-precision model would help them; a rewrite
would not.

Size today, by part (compressed, v1.8 binary after the unused-library cut):
Qt 28 MB, ONNX Runtime 14 MB, sherpa-onnx 11 MB, Python bytecode 14 MB,
libpython 8 MB, numpy 12 MB. Rust removes Python, numpy, Qt and the bytecode.
ONNX Runtime stays unless the CUDA path also moves to parakeet.cpp.

## How to do it: one module at a time, not all at once

A big-bang rewrite would throw away many rounds of tuning in the live typing
path. Instead:

1. **Pure logic first, behind PyO3.** Build a Rust crate (`wldictate-core`)
   and load it from Python with [PyO3](https://pyo3.rs) + maturin. Replace
   one Python module with a thin wrapper over the Rust function. The existing
   pytest suite then tests the Rust code with no new test harness.
2. **Then the parts that touch the system** (typing, Hyprland, audio), still
   called from Python.
3. **Then the engines**, then the tray and the settings window.
4. When nothing Python is left, drop PyO3 and ship one Rust program.

At every step the app keeps working and the tests keep passing.

Parity check for the live path: record a session's worker events (audio
frames in, typed edits out) and replay the same recording through the
Python and Rust versions. The typed output must match exactly.

## Workspace layout

```
rust/
  wl-dictate-toggle/   done: the --toggle client
  wldictate-core/      pure logic (text, lexicon, streaming state)
  wldictate-io/        started: notifications (PyO3); next typing, Hyprland, audio
  wldictate-engines/   Parakeet (ort), parakeet.cpp, Whisper, cloud, VAD, wake word
  wl-dictate/          tray, settings window, worker, CLI
```

## Crates to use

| need | crate | note |
|---|---|---|
| ONNX models (Parakeet, Silero VAD) | `ort` | ONNX Runtime bindings, CUDA provider supported |
| parakeet.cpp (Vulkan) | `bindgen` + `cc` on its C API | or keep running it as a library through FFI exactly as now |
| Whisper | `whisper-rs` (whisper.cpp) | replaces faster-whisper/CTranslate2; check accuracy against today's numbers |
| wake word | `sherpa-rs` (sherpa-onnx bindings) | keyword spotting support not yet checked |
| SentencePiece | `sentencepiece` | used by the wake word phrase encoder |
| audio capture | `cpal` | PipeWire/ALSA; resample with `rubato` |
| Wayland virtual keyboard | `wayland-client` + `wayland-protocols-misc` | `zwp_virtual_keyboard_v1`; keymap with `xkbcommon` |
| tray icon | `ksni` | StatusNotifierItem over D-Bus, pure Rust |
| settings window | `egui`/`eframe` or `slint` | egui is simpler to drive from the existing schema |
| notifications | `notify-rust` | D-Bus, no `notify-send` process |
| HTTP (cloud, LLM, downloads) | `ureq` | small, blocking; JSON with `serde_json` |
| model downloads | `hf-hub` | Hugging Face cache layout, same as now |
| config | `serde` + `serde_json` | validation by hand, as now |
| regex | `regex` | no look-behind; see word fixes below |
| GPU memory | `nvml-wrapper` | for `--check-models` |
| file lock | `rustix` (`flock`) | single instance |

## Module by module

Sizes are lines of code without blank lines and comments.

### Entry point and process plumbing

| module | lines | does | in Rust |
|---|---|---|---|
| `wl_dictate.py` | 81 | CLI: tray, `--worker`, `--toggle`, `--devices`, `--check-models` | **In progress** (fe33bbb): `rust/wl-dictate` binary (2.7 MB). `--help`, unknown option, `--toggle*`/`--hold-*`, `--devices`, `--check-models` (report, `--json`, `--pick-model`, argparse errors) done with identical output and exit codes; `--help` 1.0 ms vs 1357 ms for the one-file binary. `--worker` and the tray print "not ported" (exit 2) until done. |
| `toggle.py` | 45 | sends a verb to the tray socket | **Done:** `rust/wl-dictate-toggle`, 337 KB, std only, 1 ms. |
| `single_instance.py` | 27 | one tray per session (file lock) | **Done** (77a0239): `wldictate-io::single_instance`, `flock` via `rustix` on the same lock file; OS errors raise the same OSError subclasses with errno. |
| `ipc.py` | 132 | JSON-lines protocol tray <-> worker | **Done** (bc18365): `wldictate-core::ipc` on `wldictate-core::pyjson`, a JSON reader/writer with Python `json` semantics (NaN/Infinity, big ints, last duplicate key wins, 4300-digit int limit, deep nesting raises RecursionError, `ensure_ascii` output). |
| `notify.py` | 18 | desktop notifications | **Done**: `rust/wldictate-io`, `notify-rust` over pure-Rust D-Bus (zbus). 0.05 ms per call instead of 0.9 ms for `notify-send`; +0.46 MB binary. `notify.py` is a wrapper with a `notify-send` fallback and flushes pending toasts at exit (≤1 s). |
| `config.py` | 532 | config.json load, validate, migrate, XDG paths | **Done** (4b8d4e0): `from_dict` (type checks, merge, ranges) in `wldictate-core::config` on a JSON-shaped value enum, not serde structs: the Python dataclasses stay the holder until step 7 and serde's typing differs from the "bad value: warn and keep the default" rule. Paths, load, save, migration still Python. from_dict 123 → 93 µs. Paths, `load` (legacy migration) and `save` (`json.dump(indent=2)` + atomic rename) **done** (43e18c8) in `wldictate-io::config_file`; the dataclasses stay Python until the worker is Rust. |

### Text processing (pure logic, port first)

| module | lines | does | in Rust |
|---|---|---|---|
| `textproc.py` | 220 | spacing, capitals, punctuation cleanup per delta | **Done** (2bb80f5): `wldictate-core::textproc`, regexes via `fancy-regex` 0.21. 42.9 → 22.4 µs per 12-delta utterance. |
| `commands.py` | 40 | "scratch that", "new line", ... | **Done**: `wldictate-core::commands`. |
| `wordfix.py` | 101 | user find-and-replace with whole-word edges and plural endings | **Done** (1c63177): hand-written matcher (no regex crate), Python `re` IGNORECASE incl. `_casefix`. apply 17.8 → 9.9 µs. Config reload (`current`) still Python. |
| `wordfix_recent.py` | 46 | last 20 dictated words for the dialog | **Done** (a200b0f): `wldictate-core::wordfix_recent`; word regex as a hand matcher with Python `\w`, case-insensitive dedupe, rule lookup/merge by normalized key. |
| `phonetic.py` | 108 | Metaphone-style keys, edit distance | **Done** (75bb96f): key 3.88 → 0.28 µs, similarity 11.15 → 0.43 µs. |
| `lexicon.py` | 173 | sound-alike correction against your words | **Done** (66a842d): apply 371 → 151 µs per 300-char text. `common_words.txt` still read by Python and passed in (`include_str!` once Python is gone). |
| `lexicon_live.py` | 76 | reloads word lists when files change | **Done** (4876b04): entries and the fixer/corrector decision in `wldictate-core::lexicon_live`; mined file, common words, config reload (pyjson + `config::normalize`) and the mtime cache in `wldictate-io::lexicon_live`. |

### Live dictation path

| module | lines | does | in Rust |
|---|---|---|---|
| `streaming.py` | 486 | LocalAgreement-2: repeated decodes, stable prefix, commit rules | **Done** (6ac9f2e): `wldictate-core::streaming`, generic over a host (formatter, emitter, clock) and executor; decode jobs on a native thread. Replay parity byte-identical on both recordings. NFKC via `unicode-normalization`, casefold table generated from Python. Later fixes leave Python parity on purpose: commit points follow the committed words' letters, not their count (a decode that splits, joins or revises a committed word typed one twice or skipped the next), and punctuation that a later decode adds after a committed word is typed (it was lost; the replay fixtures hold the new output). |
| `trimcut.py` | 77 | safe cut points when trimming old audio | **Done** (96cb408): gap_cut 10.9 → 4.6 µs per 10 s window. |
| `coverage.py` | 55 | detects decodes that dropped speech | **Done** (96cb408): numpy-exact energy/percentile (`npcompat.rs`); lost_speech 178 → 156 µs. |
| `render.py` | 210 | typing thread, latest-wins coalescing | **Done** (8656751): `wldictate-io::render`, `Mutex<Queue>` + `Condvar` (pending publish slot + ordered jobs). |
| `worker.py` | 657 | the worker loop: commands in, events out, engine and VAD wiring | **Done** (3456759): `wldictate-core::worker::{route,capture,session,engine,run}` (flows behind host traits; Python keeps objects, threads and process exit). |
| `batch.py` | 118 | record, then decode once | **Done** (aab789c): `wldictate-core::batch` (session flow behind a host trait; Python supplies capture, VAD, model, typing until the worker moves). |
| `model_holder.py` | 75 | load on demand, unload when idle | **Done** (3fdab3f): `wldictate-engines::model_holder` (state machine + lock in Rust; Python transcriber still held as a PyObject until the worker moves). |

### Audio, speech detection, wake word

| module | lines | does | in Rust |
|---|---|---|---|
| `audio.py` | 239 | capture at device rate, resample to 16 kHz mono, keep mic open | **Done** (e651f9e): DSP in `wldictate-core::audio`, PortAudio capture (dlopen, sounddevice-compatible devices) in `wldictate-io::audio`; resampler output identical to Python; not cpal/rubato (keeps device indices and samples). |
| `vad.py` | 227 | Silero VAD v6 (ONNX), 320 ms pre-roll | **Done** (4fbe008): gate + energy in `wldictate-core::vad`, Silero on `ort` (load-dynamic, the wheel's libonnxruntime) in `wldictate-io::vad`. Probabilities identical to Python; 96.9 → 87.8 µs/frame; bundle +13.1 MB for the shipped libonnxruntime until step 7. |
| `handsfree.py` | 323 | wake and stop phrases with sherpa-onnx | **Done** (03228ab): phrase text + SentencePiece in `wldictate-core`, sherpa-onnx C API (dlopen) in `wldictate-io::kws`; hits identical to Python; listener/controller threads move with the worker. Later fix leaves Python parity on purpose: the spotter fires 0.3-0.6 s after the wake phrase, so the listener hands the audio it read past the phrase back to the capture (phrase end from the hit's decode step and last-token time); words said with no pause after the phrase were lost. |

### Speech engines

| module | lines | does | in Rust |
|---|---|---|---|
| `parakeet.py` | 201 | Parakeet TDT via onnx-asr + ONNX Runtime | **Done** (8f1d0b8): `wldictate-engines::parakeet` on `ort`; text and timestamped words identical to onnx-asr on 194 clips (CUDA and CPU). onnx-asr kept for model download only. |
| `parakeet_cpp.py` | 171 | Parakeet on parakeet.cpp + Vulkan | **Done** (aa6796c): `wldictate-engines::parakeet_cpp`; same words as ctypes on 194 clips, same WER on 320. |
| `transcriber.py` | 141 | faster-whisper backend | `whisper-rs`. Different engine (whisper.cpp vs CTranslate2): re-run the README accuracy table before switching. |
| `cloud.py` | 113 | OpenAI-compatible `/audio/transcriptions` | **Done** (a8a4b85): `wldictate-engines::{cloud,http}`, `ureq` on rustls/ring + system CAs (+718 KB); requests and errors identical to urllib on a local server. |
| `addons.py` | 254 | pinned downloads with sha256 | **Done** (9345440): `wldictate-engines::addons`, ureq + ring sha256 + zip/tar; resumes with Range; trees identical to Python. |
| `addon_setup.py` | 136 | picks CUDA / Vulkan / CPU, installs add-ons | **Done** (2394cb3): probes, backend choice and progress lines in `wldictate-engines::addon_setup`. The frozen-binary install/import plumbing (`ensure_*`, sys.path, provider symlink) stays Python and goes with it (ort loads providers directly). |
| `gpus.py` | 76 | lists GPUs from sysfs, pins the worker to one | **Done** (7636f91): `wldictate-engines::gpus`, std fs only; identical to Python on real and fake sysfs. |
| `hardware.py` | 399 | VRAM/RAM checks and model choice | **Done** (698c1a7): `wldictate-engines::hardware`; probes, parsers, tiers and selection in Rust; report output byte-identical. |

### Typing into windows

| module | lines | does | in Rust |
|---|---|---|---|
| `vkbd.py` | 416 | Wayland virtual keyboard over a raw socket | **Done** (e903712): `wldictate-io::vkbd`, same hand-written wire protocol on `rustix` (memfd + SCM_RIGHTS); no xkbcommon needed. Wire bytes identical to Python; rewrite 1.99 → 0.70 ms. |
| `emitter.py` | 477 | backspace/retype diffs, wtype fallback, clipboard paste for Electron | **Done** (b213a67): diff in `wldictate-core::regions`, device logic in `wldictate-io::wtype` behind a host trait; `wl-copy`/`wl-paste`/`wtype` stay external commands. Side effects identical to Python under fault injection. Later fix leaves Python parity on purpose: the bulk paste no longer copies over a clipboard it cannot put back (image, files, password-manager entry: `wl-paste --list-types`; the text is keystroked instead), a paste during a pending restore keeps the user's clipboard instead of re-saving our own text, and `wl-copy` waits for its exit only (its forked server holds stderr: each copy took the full 1 s timeout, now 3 ms). |
| `hypr.py` | 158 | focused window from Hyprland's event socket | **Done** (17a8f2e): `wldictate-io::hypr`, `UnixStream` reader thread, `serde_json` for the socket1 reply. |

### Contextual mode

| module | lines | does | in Rust |
|---|---|---|---|
| `transform.py` | 915 | LLM rewrite: prompt, context capture, OpenAI and Anthropic calls, cancel on new speech | **Done** (6 parts, see rust-port-log.md): prompt + cleaning in `wldictate-core::transform::prompt`, context capture in `wldictate-io::context`, JSON + SSE transport on `ureq` in `wldictate-engines::{http,sse}`, both API clients in `transform::backend`, Transformer decisions in `transform::transformer`, the coordinator state machine in `transform::coordinator`. Thread pool, futures and event queue stay Python until step 7. No live LLM call run (contextual mode off, no local server, no key read). |

### Tray and settings window

| module | lines | does | in Rust |
|---|---|---|---|
| `tray.py` | 963 | tray icon, worker lifecycle, toggle socket, Hyprland binds | `ksni` for the icon and menu. The socket listener is a `UnixListener` thread. Split worker lifecycle and Hyprland binds into their own files. |
| `tray_menu.py` | 121 | right-click menu | `ksni` menu items. |
| `osd.py` | 164 | the "dictating" pill and its Hyprland rules | Small `egui` or layer-shell window (`smithay-client-toolkit`). |
| `settings_schema.py` | 793 | every setting: label, type, limits, live or restart | Keep it declarative: a static table of `Setting` structs, or generate it from the Python file once. |
| `settings_ui.py` | 307 | settings window built from the schema | `egui` or `slint`, driven by the same table. |
| `settings_widgets.py` | 267 | switch, field editors, theme | Built-in widgets of the chosen toolkit. |
| `settings_extras.py` | 181 | cards that are not one config value | Port per card. |
| `wordfix_dialog.py` | 81 | "Add word fix…" dialog | Small window in the same toolkit. |

## Order and rough effort

| step | modules | effort |
|---|---|---|
| 0 | `toggle.py` | done |
| 1 | config, textproc, commands, wordfix, phonetic, lexicon (+ PyO3 wrappers) | 1 week |
| 2 | trimcut, coverage, streaming (with replay parity check) | done |
| 3 | vkbd, emitter, hypr, render | done |
| 4 | audio, vad, handsfree | 1 week |
| 5 | parakeet (ort), parakeet_cpp, cloud, addons, gpus, hardware, model_holder, batch, worker | 2–3 weeks |
| 6 | transform (contextual) | done |
| 7 | tray, menu, osd, settings window, dialog; drop PyO3 and Python | 2–3 weeks |
| 8 | Whisper via whisper-rs, re-measure accuracy | 1 week |

About 10–14 weeks of focused work. The test suite (4,700 lines of Python)
is ported or kept working through PyO3 at each step.

## Risks

- **Live typing behaviour.** `streaming.py`, `emitter.py` and `render.py`
  hold many fixes for real bugs. The replay parity check must pass before
  each of them is switched.
- **Whisper accuracy** may differ between CTranslate2 and whisper.cpp.
- **Wake word** depends on sherpa-onnx keyword spotting being reachable from
  Rust.
- **Settings window look.** egui does not look native; slint is closer but
  heavier to learn.
- **No AMD test card** yet for the Vulkan path, in either language.

## Cheaper wins to take first

These give most of the start-time and size gain without a rewrite (kanban
cards on the wl-dictate board):

1. Ship as an AppImage or a folder instead of one self-unpacking file.
2. Wake word engine as an on-demand download: done, −13.5 MB.
3. Plain HTTP instead of the openai and anthropic SDKs: done, −3.0 MB
   (httpx stays; huggingface_hub needs it).
4. Half-precision Parakeet model: measured in [fp16.md](fp16.md). Same
   accuracy, −1 GB GPU memory, half the download, no decode speed-up.
