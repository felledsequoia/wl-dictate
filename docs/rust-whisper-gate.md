# Whisper engine gate: whisper.cpp (Rust) vs CTranslate2 (Python)

Status: gate failed for `small.en`; the owner accepted whisper.cpp anyway and
made `large-v3-turbo` the default model (docs/rust-port-log.md, Behaviour
changes). The `WLD_WHISPER_CPP` opt-in is gone. Add-on build:
`utils/build_whisper_addon.sh`; install from a local archive with
`WLD_WHISPER_ADDON_ARCHIVE` (no hosted asset yet).

## What was built

- `rust/wldictate-engines/whisper-shim/`: `wl_whisper.c` (C ABI v1 over
  whisper.cpp: load, free, transcribe to token lines) + `CMakeLists.txt`
  (whisper.cpp at c331e9c, CUDA, sm_86). Builds `libwlwhisper.so`.
- `rust/wldictate-engines/src/whisper_cpp.rs`: `dlopen` of that library
  (`libloading`, like `parakeet_cpp.rs`), token lines to words (a token with a
  leading space opens a word; word probability = mean token probability, as
  faster-whisper), hallucination guard (`no_speech_prob > 0.85` and
  `avg_logprob < -1.2`), glossary prompt, beam rule (greedy for interim, 5 on
  CUDA / 2 on CPU for final), ggml model names to Hub files
  (`ggerganov/whisper.cpp`, `distil-whisper/*`) through `hf.rs`.
- Worker: `Model::Whisper` (`model.rs`), `load_whisper` (`load.rs`). The library
  is found at `$WLD_WHISPER_LIB` or `addons/whisper-cpp-*/libwlwhisper.so`.
- Bench: `utils/bench_whisper_port.py` (Python side + `score`) and
  `rust/wldictate-engines/examples/bench_whisper.rs` (Rust side).

## Static link vs add-on library

Chosen: add-on `libwlwhisper.so` loaded with `dlopen`. whisper-rs would link
whisper.cpp **and** the ggml CUDA kernels into the main binary. The CUDA
backend alone is the bulk of `libwlwhisper.so`: 90,246,464 bytes (79,786,888
stripped, sm_86 only; more architectures grow it), vs the main binary at
42,414,472 bytes. Static linking is therefore at least +80 MB in the one
binary that also runs on machines with no NVIDIA GPU. Measured main-binary
cost of the add-on approach: 42,414,472 (bdb219e) -> 42,439,872 bytes
(**+25,400 B**). The static whisper-rs build was *not* built or measured; the
figure above is the size of the same object code.
`libwlwhisper.so` links `libcudart.so.13`, `libcublas.so.13`,
`libcublasLt.so.13`, `libcuda.so.1` dynamically (CUDA 13.5 toolkit on this
machine); the existing CUDA add-on (ONNX Runtime provider) does not ship those.

## Results (320 LibriSpeech clips, final decode, same model, GPU 1 idle)

GPU 1 (RTX 3090) was at 22 MiB and 0-7 % before every run (GPU 0 was in use by
other jobs; host load average 10-45 from other work, so absolute latencies are
noisy, the two sides ran back to back). WER: Whisper English normalizer.
Per-clip decode ms = wall time of one final decode of a whole clip.

| model | impl | WER % | per-clip p50 / p95 ms |
|---|---|---|---|
| small.en | CTranslate2 fp16 | 4.549 | 178.2 / 677.1 |
| small.en | whisper.cpp | **4.780** | 150.7 / 644.8 |
| large-v3-turbo | CTranslate2 fp16 | 2.662 | 174.9 / 470.5 |
| large-v3-turbo | whisper.cpp | 2.512 | 139.3 / 462.6 |
| large-v3 | CTranslate2 fp16 | 4.794 | 327.0 / 1087.2 |
| large-v3 | whisper.cpp | 2.309 | 257.2 / 846.7 |

Gate: WER must not rise, p50 must not rise more than 5 %.
- small.en: WER **+0.231 points (FAIL)**, p50 -15 %.
- large-v3-turbo: WER -0.150, p50 -20 % (pass).
- large-v3: WER -2.485, p50 -21 % (pass). The Python number is dominated by
  trailing hallucinations ("we will be right back", "thank you for watching
  this podcast") on ~30 clips that the Python guard does not catch; whisper.cpp
  did not produce them.

Live-shape latency (prefixes of one long clip, p50 ms at 2/5/10/20 s):

| model | impl | interim (greedy) | final (beam 5) |
|---|---|---|---|
| small.en | CT2 | 116.0/142.5/216.6/328.3 | 126.9/180.7/240.8/408.7 |
| small.en | cpp | 36.5/60.0/110.9/207.0 | 58.1/117.8/190.5/385.2 |
| large-v3-turbo | CT2 | 107.1/122.9/141.4/259.7 | 130.3/146.7/189.8/357.3 |
| large-v3-turbo | cpp | 68.6/94.1/139.5/188.7 | 79.7/129.8/186.8/280.9 |
| large-v3 | CT2 | 175.0/236.5/482.7/647.6 | 227.8/319.1/560.2/1010.1 |
| large-v3 | cpp | 109.8/185.7/294.5/443.4 | 149.4/235.7/368.4/561.2 |

The small.en difference is 58 clips differing by a few words in both
directions (names, numbers, "cornerstones" vs "corner stones"); one variant
tried, `suppress_nst = true` (faster-whisper's `suppress_tokens=[-1]`), gave
4.875 % and was dropped. Beam/temperature-fallback details differ between the
two engines; not tuned further.

## End to end (`utils/live_session_e2e.py --engine whisper`, small.en, GPU 1)

Not identical to the Python worker (different engine, so different words), and
the Rust path shows repeated words in the full 61 s commit run
("Hamburg Museum Hamburg Museum", "His his watch watch") and in the 20 s run
("side side"); Python shows its own hallucinations ("Thank you for watching.
See you next week."). Cause of the Rust repeats not investigated (suspect:
whisper.cpp's heuristic token timestamps vs the streaming engine's use of word
times). Both workers exit 0 with no errors; warmup 0.22-0.30 s (Rust) vs
0.67 s (Python).

## Not verified / open

- No hosted add-on archive or pin for `libwlwhisper.so` (install is manual or
  `WLD_WHISPER_LIB`); no CPU-only build (the CUDA build needs libcuda at load).
- Only sm_86, only CUDA 13.5; no AMD/Vulkan, no CPU run, no `distil-*` model.
- Bench was not run on a fully quiet host.
- Word-timestamp quality vs the streaming engine (see above).

## Re-run with DTW word times (large-v3-turbo, GPU 1 idle, host load 10-26)

Same 320 clips, CT2 fp16 vs whisper.cpp (sm_86 build of the ABI 2 shim,
DTW on). Host was loaded by other builds (load average 10-26, worker ran
under `nice -n 19`), so absolute numbers are noisy.

| impl | WER % | per-clip p50 / p95 ms | final 2/5/10/20 s p50 ms |
|---|---|---|---|
| CT2 | 2.648 | 170.5 / 441.9 | 131.9 / 149.9 / 175.3 / 330.5 |
| cpp, DTW | **2.471** | **316.0** / 828.6 | 228.7 / 301.9 / 362.7 / 501.5 |
| cpp, `WLW_DTW=0` (live-shape only) | not scored | not run | 119.5 / 161.6 / 259.7 / 315.2 |

WER still passes (-0.18 points). **The p50 rule (<= +5 %) fails with DTW**:
DTW needs flash attention off and adds a CPU alignment pass (about +100 ms
per decode in the 2 s interim case). Without DTW the live-shape numbers are
at CT2's level, but the streaming engine then re-types/drops words at trim
points (e2e below), so DTW stays on. Open: cut the DTW cost (threads for the
alignment graph, fewer heads), or decide to accept the latency. Owner call.

## End to end, large-v3-turbo, 61 s fixture, clean sink

- whisper.cpp heuristic times (main f59045e): "length length.",
  "eighteenth 18th." and 5 dropped words.
- punctuation fix only (`WLW_DTW=0`): "side to side to side", more drops.
- DTW (shipped): no repeats or drops; text matches Python except
  "Liedenbrock"/"Lidenbrock", one comma, and a lower-case "i" (prompt style).
