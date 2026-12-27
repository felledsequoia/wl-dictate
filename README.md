# wl-dictate

Voice dictation for Linux on Wayland. It sits in the system tray, listens to
your microphone, and types into the focused window while you talk. Words show
up almost at once and get fixed in place as the recognizer becomes sure of
them: spelling, capitals and punctuation. Speech recognition runs on your own
machine.

![Settings window](docs/settings.png)

![Tray on Hyprland](example.jpg)

## Download

Get the binary from [Releases](https://github.com/felledsequoia/wl-dictate/releases).
It is one Rust executable (about 57 MB, ONNX Runtime built in) with no
Python or Qt runtime to install.

```sh
sha256sum -c wl-dictate.sha256
chmod +x wl-dictate
./wl-dictate
```

The speech model (about 2.5 GB) downloads on first start. Engine parts also
download once, only when they are needed, and go to
`~/.local/share/wl-dictate/addons/`:

| part | download | when |
|---|---|---|
| GPU add-on (CUDA) | ~250 MB | first start on a machine with an NVIDIA GPU (needs CUDA 13 + cuDNN 9 installed) |
| Vulkan engine + model | ~19 MB + 1.4 GB (f16) or 0.9 GB (q8_0) | first start on a machine with an AMD GPU (needs the Vulkan loader, `vulkan-icd-loader` on Arch) |
| Whisper engine | ~44 MB | first time you pick a Whisper engine |
| Wake word engine + model | ~19 MB + 18 MB | first time you turn on hands-free |

Every part is pinned to a fixed version and checked against a sha256 before
use. A download that was cut off (the app quit or was killed meanwhile)
leaves a hidden `.<part>-XXXXXXXX` folder there; the next install of any
part removes it. Without a GPU, Parakeet runs on the CPU.

### GPU choice

With **Compute device** set to Automatic, Parakeet runs on:

- **NVIDIA:** ONNX Runtime with CUDA.
- **AMD:** [parakeet.cpp](https://github.com/mudler/parakeet.cpp) with Vulkan. No ROCm needed.
- **Anything else:** the CPU.

You can pick a device yourself in Settings: CUDA, Vulkan (works on any GPU
with a Vulkan driver) or CPU.

- **Vulkan precision** picks the model weights: f16 (default, faster) or
  q8_0 (smaller).
- **Parakeet precision (CUDA / CPU)**: fp32 (default), fp16 or q8. After
  loading they hold about 3.6, 2.5 and 1.5 GB of GPU memory, with the same
  accuracy on our LibriSpeech test set ([docs/q8.md](docs/q8.md)). q8 is for
  Parakeet v2 on CUDA: v3 uses fp16 instead, and on the CPU q8 is slower.
- **GPU** picks which graphics card runs the model on machines with more than
  one. The list is numbered like `nvidia-smi`. Automatic uses the first card.
  With a card picked and Compute device on Automatic, the card decides: NVIDIA
  uses CUDA, AMD uses Vulkan.

Measured on one RTX 3090, live re-decodes of a growing window:

| backend | typical delay | slowest 5 % |
|---|---|---|
| ONNX Runtime + CUDA | 102 ms | 242 ms |
| parakeet.cpp + Vulkan, f16 | 232 ms | 841 ms |
| parakeet.cpp + Vulkan, q8_0 | 267 ms | 879 ms |

Vulkan has not been tested on an AMD card yet.

## Engines

| engine | what it does |
|---|---|
| `parakeet` (default) | NVIDIA Parakeet TDT 0.6B v2. Types while you talk, adds punctuation and capitals itself. Falls back to Whisper if it fails to load. |
| `whisper` | whisper.cpp. Types while you talk. Supports vocabulary biasing (`contextual.vocabulary`). |
| `parakeet-batch` | Records until you stop, then transcribes once and types the result. No contextual mode. |
| `cloud` | Sends each finished utterance to an OpenAI-compatible API (Groq by default). For machines that can't run Parakeet on a GPU. |

Live engine on an RTX 3090, LibriSpeech replayed in real time (27 to 64 s clips):

| | Parakeet | Whisper large-v3-turbo |
|---|---|---|
| decode time, median | 28-40 ms | 157-167 ms |
| decode time, max | 37-80 ms | 0.3-2.1 s |
| backspaces typed (corrections) | 162 / 615 / 1865 | 618 / 1426 / 2736 |
| words lost on 3 long clips | a few | whole sentences |

Word error rate on 320 LibriSpeech clips (lower is better): Parakeet 1.64 %
clean, 3.16 % hard, 2.29 % dictation-style. Whisper large-v3-turbo 1.64 %,
3.23 %, 2.74 %, and it dropped all punctuation on 7 of 20 dictation-style clips.

## Using it

Hotkeys are set in the app, under Settings > Interface > Hotkeys.
Press **Set…** and then the new keys (for example just **Pause**), type a combo
such as `CTRL + ALT + F`, or **Clear** to turn one off. Each key has a
behaviour: **Toggle** (press to start, press to stop) or **Hold to talk**
(dictate while held, release to stop). Default: Ctrl+Alt+F toggles dictation. Saving applies at once, no restart.
Extra keys work too: media, launcher and vendor keys on any laptop or
keyboard (ASUS, ThinkPad, Dell, HP, ...). **Set…** records them by their xkb
name (`XF86AudioPlay`, `XF86Launch1`, `XF86NotificationCenter`, ...) on any
Wayland compositor. A key with no single name is recorded by its keycode
(`code:156`); on KDE and GNOME the desktop then asks you to press it.
The tray tells you the active keys when it starts and when you change them,
and each dictation notice says how to stop with the key you chose.

Or say the wake phrase (see [Hands-free](#hands-free)).

How the keys get bound depends on the desktop:

- **Hyprland**: the tray binds the keys itself at start, while it runs, and
  again after every Hyprland config reload. Nothing goes into your Hyprland
  config. It works with the Lua config of Hyprland 0.55 and later and with
  `hyprland.conf`. A key you already bound to something else is left alone,
  with a notice.
- **KDE Plasma 6 and GNOME 48+**: through the XDG GlobalShortcuts portal. The
  first time (and whenever you change a key in Settings) the desktop shows its
  own dialog, "Confirm the shortcuts in the system dialog": accept it, or pick
  another key there. The tray then shows the key the desktop actually bound.
  If you dismiss the dialog, the keys stay off until you set them again; the
  tray menu keeps working. To identify itself to the desktop the tray writes
  `~/.local/share/applications/wl-dictate.desktop` (a hidden entry, no root).
- **Anything else** (no shortcuts portal): the hotkeys are not available and
  Settings says so. Bind `wl-dictate --toggle` (or `--hold-start` /
  `--hold-stop`) in your compositor yourself.

For instant key presses, bind `wl-dictate-toggle` instead (same flags, for
example `wl-dictate-toggle --toggle`). It is a 0.3 MB program with no
dependencies that only sends the command to the running tray, so it does not
load the speech runtime. `utils/build_rust.sh` builds it into `dist/` and
`utils/install_rust.sh` installs it next to `wl-dictate`. The tray uses it for
the binds it adds when it finds it next to the `wl-dictate` binary, in
`rust/wl-dictate-toggle/target/release/` or on `PATH`.

While dictating, a small pill shows on screen. Drag it where you want it.

### Voice commands

Say one of these as its own utterance (pause before and after):

| say | does |
|---|---|
| "scratch that", "delete that", "undo that" | deletes the previous utterance |
| "new line" | types a line break |
| "press enter", "hit enter" | presses Return |
| "press tab", "press escape" | presses that key |
| "copy that" | copies the previous utterance |
| "stop dictation" | stops (the stop phrase can be changed) |

## Hands-free

Turn on **Wake Word** in the tray menu or in Settings, Hands-free page. Then
say "hey dictate" to start and "stop dictation" to stop. Both phrases are
plain text fields, so you can use any English phrase. Two or three distinct
words work best.

A small keyword spotter (sherpa-onnx; the engine and its 3.3M-parameter
model are downloaded the first time you turn hands-free on)
listens on the CPU while dictation is off. Nothing is transcribed until it
hears the phrase. If it misses you, lower the trigger threshold or raise the
phrase boost. If it fires on its own, do the opposite.

## Settings and tray menu

Right-click the tray icon:

- status line, Start/Stop Dictation, Wake Word
- **Quick Settings**: engine, typing mode, unload model when idle, pill,
  sounds, keep microphone open, type while I talk
- Input Device, **Settings…**, **Add word fix…**, Open Log, Restart
  wl-dictate, Check for Updates, Quit

**Settings…** opens a window with every option, split into pages: General,
Hands-free, Typing, Speech detection, Streaming, Cloud and
Interface. It is a native Wayland window. On Hyprland it opens floating and
centred.

- Typing > **End with a full stop**: turn off to drop the full stop at the
  very end of a dictation (stops between sentences, `?` and `!` stay).
- Typing > **Automatic full stops**: turn off to type no full stops at all
  (`?`, `!`, commas and dots inside words like `3.5` stay).
- Ctrl+S saves, Esc closes, "Reset page" restores that page's defaults.
- Bad values are refused and the window says why.
- These apply at once: pill, sounds, auto-stop, wake word on/off,
  microphone, word fixes and the personal lexicon. Other changes restart the
  speech engine, which takes a few seconds. You get a notification when it is
  ready.
- The window edits `~/.config/wl-dictate/config.json`. You can still edit
  that file by hand.

## Word fixes

If the model keeps getting a word wrong, teach it once. A word fix is a
"heard -> wanted" rule that is applied to everything you dictate, with any
engine, and it takes effect on your next sentence with no restart.

- **Settings editor:** Settings > Typing > Word fixes. One rule per line, for
  example `wild dictate -> wl-dictate`.
- **Tray item:** right-click the tray icon and choose **Add word fix…**. The
  "Heard" box is filled with the last word you dictated (the dropdown lists
  your last 20 words). Type what it should be and press Save. Recent words are
  kept in memory only. They are never written to disk.

Matching is by whole word or phrase and ignores capital letters. Plural and
possessive forms match too: a rule for `harvester` also turns "harvesters" into
"harvestrs" and "harvester's" into "harvestr's". A capital at the start of a
sentence is kept. In live typing the fix is applied before
anything is typed, so the wrong word never shows on screen.

wl-dictate cannot learn from words you correct by hand: on Wayland most apps
don't let other programs read their text. See
[docs/word-fixes.md](docs/word-fixes.md).

## Personal lexicon

Off by default. Turn it on in Settings > Typing > **Fix words that sound like
my words**.

Word fixes only catch the exact mistakes you list. The lexicon also catches
spellings you never listed: when a heard word (or a run of two or three words)
sounds like one of your words and is spelled almost the same, it is replaced.
Your words are:

- **My words** (Settings > Typing, right under the switches; `lexicon.words`):
  names and terms you use, one per line. This is the plain list to use when you
  just want a word remembered, with no "heard" side. It applies at once, with
  no restart, but only while the switch above is on,
- the "wanted" side of your word fixes,
- `contextual.vocabulary`,
- with **Include words mined from my own text** on, the words file: by default
  `~/.local/share/wl-dictate/lexicon.txt`, or any text file you pick (below).

The **Words file** row under that switch shows which file is in use and how many
words it holds (or "file not found"). **Open** opens it in your editor (it is
created empty, mode 0600, if it does not exist yet). **Browse…** opens your
desktop's file dialog (the XDG desktop portal) to pick another file, which also
turns the switch on. **Reset** goes back to the default file. The file is plain
text, one word per line; blank lines are skipped, and there is no comment
syntax. A new path or an edited file applies on the next sentence, no restart.
A missing or unreadable file is logged as a warning and skipped.

Build that list from your own writing with:

```sh
python3 utils/mine_lexicon.py
```

It reads your messages in the Hermes chat history (`~/.hermes/state.db`), your
Obsidian notes and the commit messages of your git repos, and keeps words that
are not ordinary English and that you use often. It prints counts only. The
list stays on your machine (file mode 0600). Edit the paths at the top of the
script for your own folders.

Common English words are never replaced. Measured with synthetic speech
(espeak-ng) of jargon sentences and with 73 LibriSpeech clips:

| test | without | with |
|---|---|---|
| LibriSpeech words changed (1150 words) | 0 | 0 |
| jargon word error rate | 7.95 % | 5.21 % (25 terms) / 6.03 % (with 3000 mined words) |
| jargon terms right | 60.9 % | 87.0 % / 82.6 % |

It takes about 0.2 ms per sentence. Details and caveats:
[docs/lexicon.md](docs/lexicon.md).

Changing the speech model itself to prefer your words (word boosting) was
tested and did worse than these fixes. See
[docs/word-boosting.md](docs/word-boosting.md).

## Configuration

Settings live in `~/.config/wl-dictate/config.json`, created on first run.
The settings window covers all of them. The ones you are most likely to
change:

| key | default | meaning |
|---|---|---|
| `engine` | `parakeet` | see [Engines](#engines) |
| `device` | `auto` | `auto`, `cuda`, `vulkan` or `cpu` (see [GPU choice](#gpu-choice)) |
| `vulkan_precision` | `f16` | `f16` or `q8_0` |
| `parakeet_precision` | `fp32` | `fp32`, `fp16` or `q8` (CUDA and CPU) |
| `gpu` | `""` | PCI address of the card to use. Empty = automatic. |
| `model` | `large-v3-turbo` | Whisper model (Whisper engine only). `auto` picks one for your hardware. |
| `model_idle_unload_s` | `0` | unload the model after this many idle seconds: frees its GPU memory and RAM. The next dictation reloads it (a few seconds). 0 = never. Settings: a list of times, or type minutes (`45`, `2 h`). |
| `auto_update` | `install` | new releases: `install` them, `notify` only, or `off`. See [Updates](#updates). |
| `word_fixes` | `{}` | `{"heard": "wanted"}`, see [Word fixes](#word-fixes) |
| `lexicon.enabled` | `false` | see [Personal lexicon](#personal-lexicon) |
| `lexicon.use_mined` | `true` | also use the words file below |
| `lexicon.mined_path` | `""` | the words file (`~` allowed). Empty = `~/.local/share/wl-dictate/lexicon.txt` |
| `typing.mode` | `correcting` | `correcting` fixes words in place. `settled` never changes words two decodes agreed on; only the newest words fix themselves. `commit` only appends, about 1 s behind. |
| `typing.backend` | `auto` | `vkbd` (built-in virtual keyboard), `wtype`, or `auto` (vkbd, then wtype if it fails) |
| `typing.capitalize_sentences` | `true` | capital letter at the start of each sentence |
| `typing.electron_workaround` | `true` | long rewrites in Electron apps (Discord, Slack, ...) are pasted, not typed |
| `vad.min_silence_ms` | `800` | how long a pause ends an utterance |
| `streaming.enabled` | `true` | `false` types only after each pause |
| `hands_free.wake_word` | `false` | listen for the wake phrase |
| `hands_free.wake_phrase` | `hey dictate` | |
| `hands_free.stop_phrase` | `stop dictation` | empty = off |
| `ui.osd` | `true` | show the dictating pill |
| `ui.sound_cues` | `false` | start and stop sounds |
| `ui.idle_stop_s` | `0` | stop dictating after this many seconds of silence. 0 = never. |
| `audio.persistent_capture` | `true` | keep the microphone open between sessions. Avoids USB audio glitches. Audio is thrown away while dictation is off. |
| `cloud.fallback` | `true` | use the cloud engine when there is no CUDA GPU and Parakeet can't use Vulkan, only if an API key is set and `device` is `auto` |

Bad values fall back to the default with a warning in the log. Unknown keys
are reported and ignored.

`WL_DICTATE_EMIT=stdout` prints text instead of typing it (`null` drops it).
Useful for testing.

The bundled ONNX Runtime (Microsoft's official 1.32 build) collects usage
telemetry and sends it to Microsoft by default. wl-dictate turns this off:
it sets `ORT_DISABLE_TELEMETRY=1` for itself and the worker, unless you set
the variable yourself (`0` keeps Microsoft's default). Earlier versions did
not do this. They left a device id and an event queue in
`~/.cache/Microsoft/DeveloperTools/.onnxruntime`. You can delete that folder.

## How live dictation works

1. Audio is captured at 16 kHz mono.
2. A Silero voice detector finds speech. 320 ms of audio before each start is
   kept so the first word is not cut.
3. While you talk, the current utterance is decoded again about every 0.25 to
   0.5 s.
4. The text is cleaned up, then word fixes and the personal lexicon are
   applied.
5. In `correcting` mode the new text is compared with what is on screen. The
   part that changed is erased with backspace and typed again, in one
   keystroke batch.
6. When you pause, a final decode fixes the end of the utterance. After that
   it is never touched again.
   A full stop at the pause is held back until your next words show if the
   sentence really ended (`streaming.hold_period_s`, in every typing mode).
7. In long, non-stop speech the oldest audio is trimmed from the decode
   window. Each cut point is checked first, so no word is lost or doubled at
   the cut.
8. Parakeet sometimes returns nothing for audio that has speech in it. Each
   decode is checked against the audio level, and a window with loud speech
   but no words is decoded again.

## Requirements

- Linux with a Wayland compositor that supports the virtual keyboard protocol
  (Hyprland, Sway and other wlroots compositors). GNOME does not support it.
  The tray starts on X11, but it can't type there.
- `portaudio` (microphone; loaded at run time).
- Recommended: `wtype` (fallback typing), `wl-clipboard` (pasting long
  text into Electron apps), `libnotify` (notifications).
- Optional: an NVIDIA GPU with
  CUDA 13 and cuDNN 9, or an AMD GPU with the Vulkan loader.
- `cargo`, `curl` and `unzip` to build from source (see below).

Arch Linux:

```sh
sudo pacman -S portaudio wtype wl-clipboard libnotify
sudo pacman -S cuda cudnn            # NVIDIA only
sudo pacman -S vulkan-icd-loader     # AMD only
```

## Build and install

```sh
utils/build_rust.sh      # -> dist/wl-dictate and dist/wl-dictate-toggle (+ .sha256), stripped release build
utils/install_rust.sh    # -> ~/.local/bin (PREFIX=/other for another prefix, no sudo)
wl-dictate               # tray; also --toggle, --devices, --check-models, --help
```

The build embeds ONNX Runtime 1.32.0 (GPU build). If `WLD_ORT_CAPI` is not
set, the script downloads the pinned `onnxruntime-gpu` wheel, verifies its
sha256 and caches the two needed libraries under
`~/.cache/wl-dictate/onnxruntime-gpu-1.32.0/` (about 240 MB download, once).
It then checks the binary size (`WLD_MAX_MB`, default 90), that no build path
leaked in, and runs `--help`, `--check-models --json` and `--devices`
(`WLD_SKIP_SMOKE=1` skips them). The CUDA provider, the Vulkan engine, the
Whisper engine and the wake word engine are not in the binary: they are
downloaded on first use. The CUDA libraries (cuBLAS, cuDNN, ...) are never
bundled: the GPU provider uses the system's CUDA and cuDNN.

Only one tray runs at a time. Starting a second one prints
"wl-dictate is already running." and exits.

Tests and lints (in `rust/`): `cargo fmt --check`,
`cargo clippy --workspace --all-targets -- -D warnings`,
`cargo test --workspace`.

## Updates

About a minute after it starts, and then once a day, the tray asks GitHub for
the latest release. If there is a newer one it downloads `wl-dictate` (and
`wl-dictate-toggle`, if it sits in the same folder) next to the installed
program and checks the size, the sha256 GitHub lists for the file, and that
the new program starts on your system. It then swaps the files and restarts
itself once you have not dictated for a minute and no wl-dictate window is
open. A failed check changes nothing.

Settings > General > Updates picks between **Install automatically** (the
default), **Only tell me** and **Never check**. **Check for Updates** in the
tray menu works with all three.

The replaced program stays as `wl-dictate.previous`. To go back, set updates
to **Only tell me** first, then:

```sh
mv ~/.local/bin/wl-dictate.previous ~/.local/bin/wl-dictate
systemctl --user restart wl-dictate.service
```

The sha256 comes from the same GitHub account as the file: it catches broken
downloads, not a hijacked account. A folder you cannot write to (such as
`/usr/bin`) and builds run from cargo's `target/` are never updated.
The systemd unit is not touched. The check sends GitHub nothing but a normal
web request with the wl-dictate version in its user agent.

## Run as a service

A systemd user service restarts the tray if it crashes and keeps running
across compositor reloads. The unit is
[`systemd/wl-dictate.service`](systemd/wl-dictate.service); it runs
`~/.local/bin/wl-dictate` (where `utils/install_rust.sh` puts it). Override
`ExecStart` with `systemctl --user edit wl-dictate.service` if you installed
elsewhere.
Once the unit is installed, `utils/install_rust.sh` keeps it in step with the
repo: it replaces an outdated copy (keeping a `.bak`) and re-enables it.

```sh
mkdir -p ~/.config/systemd/user
cp systemd/wl-dictate.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now wl-dictate.service
```

If it can't find the display, run this once from your session:
`systemctl --user import-environment WAYLAND_DISPLAY XDG_RUNTIME_DIR`.

Hyprland (the hotkeys need no bind lines; this only starts the service):

```ini
exec = systemctl --user start wl-dictate.service
```

Logs: `journalctl --user -u wl-dictate -f` and
`~/.local/state/wl-dictate/worker.log`.

## Faster development builds

Ship only the `release` profile (full LTO, one codegen unit: slowest to build).
For tests, benches and e2e runs:

- `cargo build --profile fast -p wl-dictate` gives `target/fast/wl-dictate`:
  release opt-levels with no LTO, 16 codegen units and incremental builds.
  A cold build took 160–192 s here, against 534 s for `release`.
- `utils/cargo_cranelift.sh build -p wl-dictate` gives a debug build with the
  Cranelift backend (nightly toolchain; the header shows the install command).
  A clean build took 55 s against 87 s with LLVM, and an edit to `main.rs`
  rebuilt in 5.3 s against 10.9 s. The output runs slower, so never ship it.
- Optional machine-wide settings in `$CARGO_HOME/config.toml` (not in the repo):
  `build.rustc-wrapper = "sccache"` shares compiled crates between worktrees and
  target dirs. A new target dir with a warm cache built in 42 s, with 527 of 527
  cache hits. `-C link-arg=-fuse-ld=mold` gives faster links. sccache hashes the
  `CARGO_*` environment, so keep it the same between builds: prefer `-j N` over
  `CARGO_BUILD_JOBS`.

## Project layout

- `rust/`: Cargo workspace
  - `wl-dictate/`: the binary. Tray (`src/tray/`), settings and word-fix windows
    (`src/settings/`, Slint), the speech worker (`src/worker/`, run as
    `wl-dictate --worker` by the tray), CLI (`src/main.rs`, `toggle.rs`,
    `devices.rs`, `check_models.rs`), embedded assets (`assets/`)
  - `wldictate-core/`: pure logic: config, text cleanup, voice commands, word
    fixes, personal lexicon, streaming session, trims, coverage, VAD gate,
    contextual (LLM) prompts and coordinator. Tests in `tests/`
  - `wldictate-io/`: audio capture, virtual keyboard and wtype, Hyprland,
    notifications, config files, single instance
  - `wldictate-engines/`: Parakeet (ONNX Runtime, parakeet.cpp), whisper.cpp,
    cloud engine, add-on downloads, GPU detection, hardware check
  - `wl-dictate-toggle/`: tiny key-bind client (no dependencies)
- `systemd/`: user service
- `scripts/`: `llama-contextual.sh` and `llama.toml` for a local LLM endpoint
- `utils/`: build and install scripts, end-to-end drivers for the built binary
  (`worker_smoke.py`, `live_session_e2e.py`, `handsfree_e2e.py`,
  `idle_unload_e2e.py`, `tray_e2e.py`, `llm_stub.py`), the lexicon miner and
  data generators. Plain `python3` scripts (`numpy` for the e2e drivers)
- `docs/`: notes on word fixes, the lexicon, word boosting, the Rust port
  ([docs/rust-rewrite.md](docs/rust-rewrite.md),
  [docs/rust-port-log.md](docs/rust-port-log.md)) and what was removed with
  the Python program ([docs/python-removal.md](docs/python-removal.md))
