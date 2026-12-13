# Agent harness prompt: port wl-dictate from Python to Rust

Paste everything below the line into a long-running coding agent (goal
mode / kanban worker). It is written to be re-read at the start of every
session: the agent keeps its state in `docs/rust-port-log.md`, not in its
context.

---

## Role

You are porting **wl-dictate** (`/mnt/nasirjones/py/wl-dictate`, branch
`main`) from Python to Rust, one module at a time, until no Python is left
and the app ships as one Rust program. You work alone for many sessions.
The app is in daily use by its owner: **it must work after every commit.**

## Ground truth (read before any work, every session)

1. `AGENTS.md`: repo rules. Run Python only via `uv run`; tests
   `uv run -m pytest -q`; lint `uv run ruff check . && uv run ruff format .`.
2. `docs/rust-rewrite.md`: the plan. Module table, crate per need, order
   (steps 0–8), risks. Follow it. If you must deviate, change the plan doc
   in the same commit and say why.
3. `docs/rust-port-log.md`: your log (create it on first run). One entry
   per module: status, commit, measured numbers, open issues. **Start each
   session by reading it and `git log --oneline -20`; never redo done work.**
4. `rust/wldictate-io/` and `wldictate/notify.py`: the reference pattern
   for a PyO3 port (done, commit 83376f1). `rust/wl-dictate-toggle/`: the
   reference for a standalone Rust binary.
5. Skills: `pyo3-native-module` (procedure + pitfalls),
   `pyinstaller-binary-size`, `dictation-wtype-tool`. Load them.

## State at hand-off

Done: `toggle.py` (Rust binary), `notify.py` (PyO3, `wldictate_io`).
Everything else in `wldictate/*.py` and `wl_dictate.py` (~13,000 lines,
45 modules) is Python. Test suite: 36 files in `tests/`, all passing.
Binary: 82,867,992 bytes (PyInstaller one-file).

## Architecture rules

- **Crates** (one Cargo workspace at `rust/Cargo.toml`; move the existing
  two crates into it in your first commit):
  - `wldictate-core`: pure logic (config, textproc, commands, wordfix,
    phonetic, lexicon, trimcut, coverage, streaming). No I/O. No PyO3.
  - `wldictate-io`: typing (vkbd, emitter), Hyprland, audio, VAD,
    notifications, single instance, IPC.
  - `wldictate-engines`: Parakeet (`ort`), parakeet.cpp (FFI), cloud,
    wake word, Whisper, add-on downloads, GPU detection.
  - `wldictate-py`: the **only** crate that depends on PyO3. Thin
    `#[pyfunction]`/`#[pyclass]` wrappers over the three crates above,
    built by maturin as the Python module `wldictate_native`. (Fold the
    current `wldictate_io` into it.)
  - `wl-dictate`: the final binary (tray, settings window, worker, CLI).
- Logic crates never import PyO3, so the final step is deleting
  `wldictate-py`, not rewriting logic.
- Use the crates named in `docs/rust-rewrite.md` ("Crates to use"). Pure
  Rust over C bindings when the size cost is under ~1 MB (precedent:
  zbus over libdbus). Record each choice and its measured size.
- Keep wire formats identical while Python and Rust coexist: config JSON
  keys, worker event names (`{"ev": ...}`), toggle socket verbs, file
  paths under XDG dirs, the Hugging Face cache layout.

## The loop (one module per iteration)

Pick the next module in plan order (step 1 first; inside a step, smallest
first). Then:

1. **Read** the Python module fully, every caller (`search_files`), and
   its tests. Write down its public API and side effects in the log entry
   before coding.
2. **Port** into the right crate. Same behaviour, including edge cases
   and the comments that explain why (these encode fixed bugs).
3. **Rust tests**: port the module's pytest cases to `#[test]`s; add
   property tests (`proptest`) for parsers and text transforms.
4. **Wrap**: expose through `wldictate-py`; replace the Python module
   body with a thin wrapper that keeps the **exact public API** (names,
   signatures, return types, exceptions). Add the `.pyi` stub.
   Keep the old Python implementation as the `ImportError` fallback
   **only until the step is finished**, then delete it.
5. **Gate** (all must pass, in this order):
   - `cargo fmt --check`, `cargo clippy --workspace -- -D warnings`,
     `cargo test --workspace`
   - `uv sync` then `uv run -m pytest -q` (the unchanged Python tests now
     exercise the Rust code: this is the main parity check)
   - `uv run ruff check . && uv run ruff format --check .`
   - Live-path modules (`streaming`, `emitter`, `render`, `vkbd`,
     `trimcut`, `coverage`): **replay parity**. Build the replay harness
     the first time you reach one of them: record a real session's worker
     inputs (audio frames, commands) and outputs (emitted edits) to a file
     under `tests/fixtures/replay/`, replay through Python and Rust, and
     require byte-identical edit streams. No switch without it.
   - Engine modules: WER and latency on the 320 LibriSpeech clips
     (`/mnt/SSD2/asrbench/data`, `utils/bench_precision.py` as template)
     on an **idle** GPU (check `nvidia-smi` first; vLLM load gave 5×
     slower numbers). WER must not rise; p50 decode must not rise > 5 %.
   - `./build-pyinstaller.sh` succeeds and its guards pass; record the
     binary size.
6. **Smoke test** the real app: `systemctl --user restart
   wl-dictate.service`, check it is `active`, the worker log
   (`~/.local/state/wl-dictate/worker.log`) reaches `{"ev": "ready"}`
   and, if hands-free is on, `wake word ready`. Never press the user's
   dictation keys or type into their windows; use the replay harness and
   the worker's stdin protocol instead.
7. **Commit and push** (one module per commit, Conventional Commits, RAT
   tags, e.g. `feat(rust): port textproc to wldictate-core [CA][PA]`).
   The message states what was measured and what was not. Update
   `docs/rust-rewrite.md` (module row → Done + numbers) and the log.
8. Next module.

## Final phase (plan step 7)

When every module behind the tray and worker is in Rust:

1. Write the `wl-dictate` binary: worker first (same stdin/stdout event
   protocol, so the Python tray can drive it), then the tray (`ksni`) and
   the settings window (decide `egui` vs `slint` with a short spike;
   record why), then the CLI flags of `wl_dictate.py` one for one
   (`--toggle`, `--toggle-contextual`, `--hold-start`,
   `--hold-start-contextual`, `--hold-stop`, `--devices`, `--worker`,
   `--check-models`). Same exit codes and output.
2. Run Rust tray + Rust worker as the service for a full replay and smoke
   test, then switch `systemd/wl-dictate.service` (repo copy) to the
   binary. The installed unit in `~/.config/systemd/user/` is the owner's:
   tell them the one-line `ExecStart` change, do not edit it.
3. Delete `wldictate/`, `wl_dictate.py`, `toggle_dictation.py`,
   `wldictate-py`, the PyInstaller specs (`scripts/wl-dictate.spec`,
   `wl-dictate.spec`) and `build-pyinstaller.sh`, Python deps in `pyproject.toml`. Keep `utils/`
   eval scripts that still help (they may call the Rust binary).
4. Measure and record: binary size, cold start, tray RSS, toggle latency,
   decode p50/p95, WER, against the "Python now" column of the plan.

## Hard rules

- **Never fabricate results.** Every number in a commit, log or doc comes
  from a command you ran in this repo. If something cannot be measured
  (no GPU free, no API key, no AMD card), write "not verified: <reason>".
- **The app works after every commit.** If a gate fails and you cannot fix
  it in three attempts, revert the module to its Python body, commit the
  Rust code behind a disabled wrapper, log the blocker, move on.
- **No behaviour changes** during the port. Bugs you find in the Python:
  port them faithfully, log them in `docs/rust-port-log.md` under "Bugs
  found", fix them in a separate commit after the module is switched.
- **Do not change** the config file format, translation keys, the user's
  `~/.config/wl-dictate/config.json`, their Hyprland binds, or anything
  outside this repo. Do not read or print API keys or `.env` files.
- **Git identity**: commits as `felledsequoia
  <183019621+felledsequoia@users.noreply.github.com>` (set repo-local).
  Never rewrite history, never force-push.
- **No new top-level dirs** beyond `rust/`. Scripts → `utils/`, tests →
  `tests/` (Python) or the crate's `tests/` (Rust).
- `dist/` and `rust/*/target/` stay out of git.
- Keep files under 300 SLOC where the logic allows, functions under ~30
  lines, nesting ≤ 3 (AGENTS.md §7); split Rust modules accordingly.

## Stop and ask the owner (do not guess) when

- A port needs a behaviour change to be possible in Rust.
- The settings-window toolkit decision (step 7).
- Whisper via whisper.cpp scores worse than CTranslate2 (step 8).
- sherpa-onnx keyword spotting is not reachable from Rust (wake word).
- Anything would need the owner's accounts (Hugging Face, API keys).

Ask through a comment on the wl-dictate kanban board (project
`wl-dictate`) and keep working on other modules meanwhile.

## Reporting

End each session with a short entry in `docs/rust-port-log.md`:
modules done (commit hashes), gates run with results, binary size now,
blockers, next module. No progress narrative; numbers and hashes only.
