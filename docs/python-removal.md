# Python removal (harness "Final phase")

The Python program was removed from branch `rp-depy`. The last tree that
still has it is the local tag **`python-final`** (the commit before the
removal commits). Everything below can be read with
`git show python-final:<path>`; nothing is lost, it is just not on the branch.

Every number here comes from a command run on this branch (counts from
`git ls-tree python-final`, test counts from `cargo test`). Where something was
not checked it says "not verified".

## What was deleted

| group | files | notes |
|---|---|---|
| `wldictate/*.py` | 44 | whole app: tray, settings, worker, engines, text pipeline |
| `wl_dictate.py`, `toggle_dictation.py` | 2 | entry point and the bind shim |
| `tests/` | 71 `test_*.py` (548 `def test_`; 723 collected cases), `conftest.py`, `replay_harness.py`, `py_reference/` (32 files, the frozen Python used by the parity tests), `fixtures/` (4 files) | see mapping below |
| `rust/wldictate-py/` (44 files), `rust/pyproject.toml`, `rust/wldictate_native.pyi` | | PyO3 bridge, used only by the Python app; `pyo3` and `target-lexicon` dropped from `Cargo.lock` |
| packaging | `pyproject.toml`, `uv.lock`, `build-pyinstaller.sh`, `scripts/wl-dictate.spec`, `scripts/pyi_rth_av_stub.py` | |
| `systemd/wl-dictate-rust.service` | 1 | folded into `systemd/wl-dictate.service` (now `ExecStart=%h/.local/bin/wl-dictate`) |
| `utils/*.py` that import `wldictate`, the venv, `onnx_asr`, or compare Python with Rust | 21 of 31 | table below |

`rust/wl-dictate-toggle/` was **kept**: the tray looks for it for the binds it
adds (`tray/hyprland.rs`), it is a 330 KB std-only binary, and
`utils/build_rust.sh` now builds it into `dist/` and `utils/install_rust.sh`
installs it.

## `utils/` inventory (31 Python scripts before)

Kept (10), none imports `wldictate`; all run with plain `python3`
(`numpy` for the e2e drivers):

| script | why kept |
|---|---|
| `worker_smoke.py`, `live_session_e2e.py`, `handsfree_e2e.py`, `idle_unload_e2e.py`, `tray_e2e.py` | drive the built binary (`dist/wl-dictate`) over the real worker/tray protocol. Default worker command changed from `python wl_dictate.py --worker` to `dist/wl-dictate --worker`; replay audio now read from `rust/wldictate-core/tests/fixtures/replay/correcting_trim.pcm` (was the `.npz`). Not run in this task (need PipeWire sink/GPU/compositor): not verified |
| `llm_stub.py` | stub OpenAI endpoint for the e2e drivers |
| `mine_lexicon.py` | user-facing (README, docs/lexicon.md). Its two `wldictate` imports (`load_common`, `lexicon_path`) were 10 lines; inlined, reads `rust/wl-dictate/assets/common_words.txt`. `--help` runs; mining itself not run (reads private data) |
| `gen_casefold.py` | regenerates `rust/wldictate-core/src/streaming/casefold_table.rs` from the running Python's Unicode tables |
| `make_common_words.py`, `parakeet_fp16.py` | data / model-conversion generators; output path of the first updated to `rust/wl-dictate/assets/` |

Deleted (21), recoverable from the tag:

| script | reason |
|---|---|
| `bench_gpu_providers.py`, `benchmark_latency.py`, `eval_stt.py`, `eval_transform.py`, `eval_lexicon.py`, `kws_eval.py`, `check_word_fixes.py`, `parakeet_words_real_check.py`, `word_boost_eval.py` | benchmarks/evals that call `wldictate.*` in-process. Not ported (no Rust equivalent driver; `rust/wldictate-engines/examples/bench_whisper.rs` is the only Rust bench). **Owner decision**: port to drive the binary if wanted |
| `bench_parakeet_port.py`, `bench_whisper_port.py`, `measure_port.py`, `measure_worker.py`, `measure_report.py`, `measure_idle_unload.py` | compare Python and Rust or load PyO3 / the Python worker; meaningless without Python. Results are recorded in `docs/rust-port-log.md` and `docs/rust-port-measure.json` |
| `bench_precision.py`, `word_boost.py`, `word_boost_clips.py` | `onnx_asr` / venv prototypes, results in `docs/fp16.md` and `docs/word-boosting.md` (notes added there) |
| `dump_config_roundtrip.py`, `dump_settings_schema.py`, `record_replay.py` | generated Rust fixtures from the Python app. Outputs stay in `rust/wl-dictate/tests/fixtures/` and `rust/wldictate-core/tests/fixtures/`; regenerate from the tag if the schema or config ever changes on purpose |
| `jargon_eval_sentences.txt` | input of `eval_lexicon.py` |

Other scripts: `scripts/llama-contextual.sh` called `python3 -m wldictate.hardware --pick-model`; now
`wl-dictate --check-models --pick-model` (`$WL_DICTATE` overrides the binary;
`--pick-model` run once here and printed a model spec).

## Build and packaging after the removal

* `utils/build_rust.sh`: no venv, no `python3` (the JSON smoke check is a shell
  test). It was already downloading the pinned onnxruntime wheel when
  `WLD_ORT_CAPI` is unset; verified here with `env -u WLD_ORT_CAPI`
  (used the existing cache `~/.cache/wl-dictate/onnxruntime-gpu-1.32.0/capi`;
  the download branch itself was not exercised).
* `rust/wl-dictate/build.rs` embeds `rust/wl-dictate/assets/*` (moved from
  `wldictate/assets`, `wldictate/data`); no path outside `rust/` except the tray
  icons `mic-on.png` / `mic-off.png` at the repo root.
* `.gitignore`: `.venv/`, PyInstaller/Nuitka entries and the spec exception removed.

## pytest -> Rust mapping

Harness rule: a module's pytest cases become Rust tests when it is ported. Where
this branch checked, the table says so. "unit" = `#[test]` inside the crate
(written during the port, often coarser than the pytest file). "not audited" =
I did not compare case by case.

### Ported or pinned in this task (new files, all green)

| pytest | Rust | tests |
|---|---|---|
| `test_textproc.py` | `wldictate-core/tests/textproc.rs` | 34 |
| `test_wordfix.py`, `test_lexicon.py` | `tests/wordfix_lexicon.rs` | 20 |
| `test_config.py`, `test_native_parity.py` config part | `tests/golden_config.rs` + `fixtures/golden_config.json` | 3 (231 cases pinned to the Python reference at 61078c6) |
| `test_native_parity.py` text part (commands, phonetic, wordfix, lexicon, clean_text, TextFormatter) | `tests/golden_text.rs` + `fixtures/golden_text.json` | 9 (thousands of seeded cases pinned to Python) |
| `test_streaming.py` (37) | `tests/streaming_session.rs` + `tests/common/harness.rs` | 37 |
| `test_correcting_emitter.py` (11) | `tests/correcting_emitter.rs` + `tests/common/mod.rs` | 11 |
| `test_replay.py`, `replay_harness.py`, `test_render_replay.py`/`test_emitter_replay.py` for the session part | `tests/replay.rs`: both recorded sessions reproduce the recorded edit stream byte for byte, and `coverage`/`trimcut` match the Python results for every decode window (`*.windows.json` generated from `tests/py_reference`) | 2 |
| `test_trim_and_coverage.py`, `test_parakeet.py` (engine-independent part) | `tests/trim_coverage.rs` | 12 |
| `test_verified_trim.py` | `tests/verified_trim.rs` | 4 |
| `test_ipc.py` | `tests/ipc.rs` | 11 |
| `test_vad.py` | `tests/vad.rs` | 12 |
| `test_handsfree.py` (phrase helpers only) | `tests/handsfree_phrases.rs` | 2 |
| `test_transform.py` (output cleaning, prompt assembly only) | `tests/transform_prompt.rs` | 9 |

Fixtures: `tests/fixtures/replay/*.json` copied to
`rust/wldictate-core/tests/fixtures/replay/`, PCM converted from `.npz` to raw
little-endian i16 (`*.pcm`, 976,384 samples for `correcting_trim`).

### Covered only by Rust unit tests written during the port (not audited case by case)

`test_hypr`, `test_notify`, `test_single_instance`, `test_gpus`, `test_httpclient`,
`test_cloud_and_unload` (+ engine selection), `test_batch`, `test_vkbd`,
`test_emitter` (wtype/vkbd/correcting device), `test_hardware`, `test_addons`,
`test_parakeet_cpp`, `test_audio_resample`, `test_worker_capture`, `test_render`,
`test_settings` (+ schema/form tests in `rust/wl-dictate/src/settings`), `test_toggle_fast`
(`wl-dictate-toggle` has 5 tests), `test_osd` (`tray/hypripc.rs`, 5 tests), `test_wordfix_dialog`.

The `*_parity.py` files (36) were Python-vs-Rust differential tests; they cannot
exist without Python. Their value is kept only through the golden files above
and the unit tests in each crate.

### Known coverage gaps (pytest cases with no Rust test found)

By count, the largest places where the pytest file had clearly more cases than the Rust unit tests:

| pytest | pytest defs | Rust unit tests | gap |
|---|---|---|---|
| `test_contextual_session.py` | 33 | `worker/{route,session}.rs`, `transform/coordinator.rs`, `worker/coord`: 2+3+2 | session-level contextual flows (revise, literal, cancel, failure notices) |
| `test_transform.py` backends/Transformer part | 21 of 30 | `transform/backend.rs` 2, `worker/llm.rs` 2, `worker/transformer.rs` 2 | OpenAI/Anthropic request/stream/prewarm-prefix cases |
| `test_hardware.py` | 21 | `hardware.rs` 3 | tier selection tables |
| `test_emitter.py` | 20 | `wtype/tests.rs` 4, `worker/emit.rs` 2 | |
| `test_vkbd.py` | 16 | `vkbd/*` 9 | |
| `test_cloud_and_unload.py` | 15 | `cloud.rs` 3, `worker/engine.rs` 3, `model_holder.rs` 2 | |
| `test_handsfree.py` session/listener part | 10 | `worker/session.rs` 3, `worker/route.rs` 2 | wake listener / controller cases |
| `test_settings.py`, `test_render.py`, `test_osd.py`, `test_batch.py`, `test_wordfix_dialog.py`, `test_addons.py` | 9-11 each | 2-9 each | |

I did not port these: their Rust APIs are shaped around the real host
(wayland/pipewire/network) and each needs its own fake. They are listed so the
owner can decide; the Python versions are at the tag. The `rust-port-log.md`
records that the parity tests passed when each module was switched.

### Not applicable (Python/Qt only, dropped)

`test_qt_platform.py` (3, Qt platform plugin selection in the Python tray),
`test_rust_worker_boot.py` (1, Python tray spawning the Rust worker),
`test_cli_parity.py` (5, Python CLI vs Rust CLI), `conftest.py`.

## Verification (this branch)

* `utils/build_rust.sh` (`WLD_ORT_CAPI` unset): built in 312 s, all guards passed
  (size cap, no leaked path, ORT embedded, no dynamic ORT/Qt/Python link,
  `--help`, `--check-models --json`, `--devices`). `dist/wl-dictate` is
  56,781,832 bytes, `dist/wl-dictate-toggle` 337,376 bytes.
* `cargo fmt --check`: clean. `cargo clippy --workspace --all-targets --locked -- -D warnings`: clean.
* `cargo test --workspace --locked`: 398 passed, 0 failed (21 suites);
  `wl-dictate-toggle` (excluded from the workspace): 5 passed.
* `git ls-files '*.py'`: the 10 scripts above, none imports `wldictate`.
* Not verified: live smoke of the service (needs the owner's session), the e2e
  drivers in `utils/`, the wheel-download branch of `build_rust.sh`.

## Leftovers for the owner / other branches

* `rust/wl-dictate/src/main.rs` `--help` text still prints `python wl_dictate.py ...`,
  and `check_models.rs` prints `wldictate.hardware` as the argparse program name.
  Both reproduce the Python output on purpose; left untouched to avoid conflicts
  with branches editing Rust sources. `git grep 'wldictate\.'` outside history docs
  matches only those lines and the doc comments that cite the old module paths.
* README tables of measured numbers (engine delay, WER, VRAM latency) were measured
  with the Python app (faster-whisper for the Whisper column); they are kept as
  history, not re-measured on the Rust binary.
* `docs/rust-port-harness.md` Final-phase section is left as written (history).
* Whether to port the coverage gaps and the 9 deleted evaluation drivers.
