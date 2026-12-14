# Rust port log

State for the port in [rust-port-harness.md](rust-port-harness.md). Read
this and `git log --oneline -20` at the start of every session.

## Layout

- `rust/Cargo.toml`: workspace (`wldictate-core`, `wldictate-io`,
  `wldictate-py`). `rust/pyproject.toml` builds `wldictate-py` with maturin
  into the Python module `wldictate_native` (uv dependency group `native`).
- `rust/wl-dictate-toggle`: standalone, **excluded** from the workspace on
  purpose: the owner's Hyprland bind runs
  `rust/wl-dictate-toggle/target/release/wl-dictate-toggle`; a workspace
  would move its build output to `rust/target/`.

## Modules

| module | crate | status | commit | numbers / notes |
|---|---|---|---|---|
| toggle.py | wl-dictate-toggle (binary) | done | 1e76adc | 1.0 ms vs 55 ms per key press |
| notify.py | wldictate-io::notify | done | 83376f1 | 0.05 ms vs 0.9 ms per call; +0.46 MB binary |
| commands.py | wldictate-core::commands | done | 74230f3 | parity: 20,007 inputs vs tests/py_reference |
| phonetic.py | wldictate-core::phonetic | done | 75bb96f | parity: 20k keys + 20k distance/similarity pairs; key 3.88→0.28 µs, similarity 11.15→0.43 µs per call |
| wordfix.py (WordFixer, parse/format_rules) | wldictate-core::wordfix + pycompat | done (`_Live`/`current` config reload stays Python) | 1c63177 | parity: 15,000 texts × 3,000 rule sets (723 changed), 5,000 rule texts; apply 17.8→9.9 µs on a 300-char text (Python's regex is C, so the gain is small) |
| lexicon.py (LexiconMatcher, letters) | wldictate-core::lexicon | done (load_common file read stays Python) | 66a842d | parity: 300 lexicons × 20 texts (591 changed); apply 371→151 µs on a 300-char text; build 0.1→9.1 ms (25k+8k common words copied into Rust per build; builds happen only on config change) |
| textproc.py (TextFormatter, clean_text) | wldictate-core::textproc (fancy-regex 0.21) | done | 2bb80f5 | parity: 20,000 clean_text inputs, 3,000 random op sequences (format_delta/peek/end_utterance/terminal/set_lead/reseed, with and without fixes); 42.9→22.4 µs per 12-delta utterance |
| config.py (from_dict: type checks, merge, validation) | wldictate-core::config | done (dataclasses, paths, load/save stay Python until step 7) | 4b8d4e0 | parity: 20,000 generated raw configs (17,406 with warnings, 181 warning kinds) + real config.json: dict, value types and warnings identical; from_dict 123→93 µs |
| trimcut.py, coverage.py | wldictate-core::{trimcut,coverage,npcompat} | done | 96cb408 | parity: 2 replay recordings (305 real decode windows: every coverage value, mask and gap_cut identical) + 1,500 generated windows × coverage, 2,000 × gap_cut, 3,000 candidate_indices, 1,000 verify_cut; lost_speech 178→156 µs, gap_cut 10.9→4.6 µs on a 10 s window (zero-copy buffer, core at opt-level 3) |
| streaming.py (StreamingSession) | wldictate-core::streaming | done | 6ac9f2e | replay parity: both recordings byte-identical to the reference (208 + 163 output events); full pytest unchanged and passing; 46 Rust tests; replay wall time 0.097 vs 0.103 s (commit_rollover), 0.084 vs 0.067 s (correcting_trim; Python callbacks dominate, not measured further). Decode thread is native (GIL released while waiting); formatter, emitter, transcriber still Python |
| hypr.py | wldictate-io::hypr | done | 17a8f2e | test_hypr unchanged and passing against the native tracker over real Unix sockets (seed from socket1, events, disconnect); 5 Rust tests; serde_json added (binary +26 KB: 83,685,128 → 83,711,248); reader thread native, no GIL |
| render.py (RenderProxy) | wldictate-io::render | done | 8656751 | replay parity (tests/test_render_replay.py): both recordings' emitter-op streams through native vs reference RenderProxy over the real CorrectingEmitter: device ops (100 each) and returns byte-identical and equal to the recording; coalesced (unflushed) runs reach the same screen; stable over 3 runs. test_render unchanged and passing. Binary 83,718,320 bytes (+7 KB) |
| vkbd.py | wldictate-io::vkbd | done | e903712 | wire replay parity (tests/test_vkbd_replay.py): both recordings' device ops + exotic-unicode LRU traffic through native vs reference against a fake compositor: 1,810 / 2,538 requests (36,284 / 50,884 bytes, key timestamps masked) and 27 keymap uploads each, byte-identical. test_vkbd + emitter tests unchanged and passing. Real Hyprland handshake (bind, keymap upload, roundtrip) ok, no keys sent. Rewrite of 20 backspaces + 920 chars to a fake compositor: 1.993 → 0.703 ms median. Hand-written wire protocol on `rustix` (already in the tree via zbus), no wayland-client/xkbcommon: the compositor compiles the keymap text. Binary 83,752,152 bytes (+34 KB) |
| emitter.py | wldictate-core::regions + wldictate-io::wtype | done | b213a67 | replay parity (tests/test_emitter_replay.py): both recordings' begin/emit/sync ops + bulk paste, merge, capped sync, Return, reset through native vs reference CorrectingEmitter(WtypeEmitter), vkbd and wtype backends, clean + 4 seeded fault schedules (keyboard failure before/after keys land, wtype rc/timeout/missing/launch error/non-OSError): every vk call, subprocess argv+kwargs, clipboard op, restore timer, stderr line and region state identical (20 cases). test_emitter + test_correcting_emitter + test_vkbd unchanged and passing. Sync path, both recordings on a null device: 1.369 → 0.207 ms median. Binary 83,766,064 bytes (+14 KB) |
| vad.py | wldictate-core::vad + wldictate-io::vad | done | 4fbe008 | parity (tests/test_vad_parity.py): Silero and energy probabilities on all 1,875 frames of both recordings + 400 synthetic frames: identical (exact float equality); gate on each with production-like settings and on 40 seeded probability streams under swept settings (incl. float and half-frame values for half-to-even rounding): identical outputs and frame identity. test_vad unchanged and passing. Silero 96.9 → 87.8 µs/frame; RSS grows 43 MB on load (reference 60 MB). `ort` 2.0.0-rc.15 with `load-dynamic` on the onnxruntime wheel's own libonnxruntime.so.1.32.0 (same version as the Python binding, which links ORT statically). That .so was dropped from the bundle; it now ships: binary 96,904,288 bytes (+13.1 MB until step 7 removes Python's ORT). Not verified: Silero load inside the bundled binary (needs a dictation session); the build guard checks the .so is at the path the shim computes |
| audio.py | wldictate-core::audio + wldictate-io::audio | done | e651f9e | parity (tests/test_audio_parity.py): both recordings (20 s each) at 48/32 kHz (FIR) and 44.1/22.05 kHz (linear), fixed 512 and random chunking: native and reference resampler outputs identical sample for sample (16 cases); taps identical (4); queue sizing identical; input-device list and name resolution identical to sounddevice on this machine. test_audio_resample + test_worker_capture unchanged and passing. Live: 1 s capture from the default input gave 31 frames at 16 kHz, 0 dropped. Per 512-sample chunk: 48 kHz 19.1 → 17.9 µs, 44.1 kHz 11.2 → 2.4 µs. Binary 96,921,904 bytes (+17 KB). Service: persistent capture pre-opened through Rust (worker has no sounddevice/cffi loaded), PortAudio node running in pw-top, wake word ready |
| handsfree.py | wldictate-core::{handsfree,spm,difflib} + wldictate-io::kws | done | 03228ab | parity (tests/test_handsfree_parity.py): Rust SentencePiece encoder vs sentencepiece on bpe.model, 20,005 strings (random letters + words from the model's pieces): identical; keyword lines identical (3 phrase sets); spotting: 62.8 s clip (replay speech + espeak-ng "hey dictate" / "stop dictation" / near misses, 3 voices x 2 speeds) gives the same 5 hits on the same frames as the Python spotter; strip/normalize identical on the replay transcripts. test_handsfree unchanged and passing. CPU 724 us/frame both (model-bound); load 0.78 -> 0.73 s. Binary 96,950,280 bytes. Service: wake word ready, worker maps libsherpa-onnx-c-api.so, not the _sherpa_onnx extension nor sentencepiece. Spoken mic test not run (owner's desk). |
| gpus.py | wldictate-engines::gpus | done | 7636f91 | parity (tests/test_gpus_parity.py): this machine's sysfs (2 x RTX 3090) and a fake tree with upper-case address/vendor, missing vendor, broken link, non-PCI device, connector/render nodes, empty Model line, CRLF info, empty product_name: identical lists, labels and CUDA_VISIBLE_DEVICES. test_gpus unchanged and passing. Binary 96,959,776 bytes. Service: "using GPU 0: NVIDIA GeForce RTX 3090 (09:00.0)", ready, wake word ready. New crate wldictate-engines (no new deps). |
| cloud.py (+ httpclient.post_multipart) | wldictate-engines::{cloud,http} | done | a8a4b85 | parity (tests/test_cloud_parity.py, local HTTP server): request bodies (boundary normalized) and headers identical; replies and errors identical (status, message, retryable) for 200 / 401 / 429 / 500 HTML / non-object JSON; timeouts and unreachable hosts both HttpError(status None, retryable) with "timed out" / "cannot reach host:" prefixes; WAV bytes identical (speech, clipping, NaN-free noise, float64 input); text_to_words identical; CloudTranscriber transcribe+recognize with a 503-then-200 server identical, 8 requests each. Live TLS: Groq and OpenAI with an invalid key give the same HTTP 401 text as Python; self-signed and expired certs rejected. test_httpclient + test_cloud_and_unload unchanged and passing. Native .so 3,655,696 -> 5,031,936 bytes; binary 96,959,776 -> 97,678,032 (+718 KB). |
| addons.py | wldictate-engines::addons | done | 9345440 | parity (tests/test_addons_parity.py): native and reference installs give identical trees (paths, bytes, modes, INSTALLED marker, no leftovers) for site wheels (deflate, dir entries, exec/no-mode members), member-from-wheel, member-from-.tar.gz (duplicate name: last wins), plain file with %-escaped URL; identical failures (wheel sha mismatch, member sha mismatch, ../ traversal, missing file after 3 tries, HTTP 404); pins + gguf_model (incl. errors) identical; root() identical. Live: real PyPI wheel (sentencepiece) and the GitHub release tarball (redirect) give identical trees. Dropped connection mid-body: the reference accepts urllib's short read and fails the sha check every time; native retries and resumes with Range from the last whole MiB (restarts on servers without Range). test_addons + test_parakeet_cpp unchanged and passing. Binary 97,798,848 bytes (+121 KB). |
| hardware.py | wldictate-engines::hardware | done | 698c1a7 | parity (tests/test_hardware_parity.py): nvidia-smi / rocm-smi / meminfo parsers identical on fixed edge cases + 1,100 random inputs; tier tables, Whisper auto-pick and recommend_local_model identical over a 13x13 VRAM/RAM grid; size-floor estimate identical on 2,014 model ids; is_cloud / profile_floor / profile_fits / select_profile identical on 2,400 random profile sets; real probe identical. `--check-models` report, `--pick-model`, `--json` byte-identical to the reference. test_hardware unchanged (plus the new report test) and passing. Binary 97,852,600 bytes. Also fixed (7f75ee7): `--check-models` crashed since the GPU picker (read device/gpu off ContextualConfig). |
| parakeet.py (ort) | wldictate-engines::parakeet | done | 8f1d0b8 | parity: 194 clips (73 LibriSpeech, 119 TTS wake-word clips, the 2 replay recordings) on CUDA: text identical 194/194, timestamped words identical 194/194 (start/end exactly equal), word prob max diff 3.1e-6. Same on CPU: 194/194 and 194/194, prob max diff 8.2e-5 (CPU features come from onnx-asr's STFT graph, not its NumPy code). tests/test_parakeet_parity.py (CPU, replay windows + silence/0/1-sample inputs) passes. Load 1.4-1.7 s vs 1.5 s, warm-up 2.2 s vs 2.2 s, GPU memory 3560 vs 3646 MiB; CPU decode 65 s vs 70 s on the 194 clips. test_parakeet, test_trim_and_coverage, test_parakeet_cpp unchanged and passing. Binary 97,876,216 bytes. |
| parakeet_cpp.py | wldictate-engines::parakeet_cpp | done | aa6796c | C API (dlopen via libloading) + doc_to_words in Rust. Vulkan q8_0, 194 clips: text 194/194, words 194/194 identical. 320 LibriSpeech: WER 2.322 % both, 2 fresh runs each; p50 ms native vs ctypes (avg of 2): 2 s 24.2/24.7, 5 s 50.2/51.3, 10 s 73.0/72.0, 20 s 108.4/110.6 (ctypes itself varied 104-117 at 20 s). doc_to_words: 2000 random docs identical (needed serde_json float_roundtrip; default parse was 1 ulp off). device_for_pci matches on both 3090s. Binary 97,900,392 bytes. |
| model_holder.py | wldictate-engines::model_holder | done | 3fdab3f | API: ManagedTranscriber(loader, *, idle_unload_s, live_decodes, log); loaded, device, _last_used, adopt, ensure, touch, maybe_unload(now), warmup, transcribe, recognize. Side effects: calls loader, log lines, gc.collect on unload. Rust owns the state machine + lock (lock_py_attached, so a GIL-releasing loader cannot deadlock). Parity: 200 random 40-op sequences (load failures, adopt, unload at random idle) identical results, device, load counts and log lines; 8 threads on first use load once. Live CUDA: unload frees 3560 -> 274 MiB (Python: 3646 -> 292), reload 1.32 s both. Binary 97,903,592 bytes. |
| batch.py | wldictate-core::batch | done | aab789c | API kept: run_batch_session(cfg, transcriber, captures, device, device_name, stop_event, emit), format_transcript, split_long/BATCH_DECODE_BUDGET_S/ParakeetTranscriber re-exports. Side effects: capture acquire/release/invalidate, VAD, one decode, typing, events listening/error/log/commit/stopped. Rust owns the flow (recording counts, overrun throttle, decode decision, messages, except/finally order); frames stay host-side (a first version copied them through Rust and cost 1.8 ms per 30 s at stop: page faults on fresh buffers). Parity: 400 random scenarios (13 failure points incl. emit/typing/release/invalidate) identical call logs and raised errors; 90 rounding cases of the {:.1}/{:.2} messages equal Python. Live: real VAD + CUDA Parakeet, 146 LibriSpeech sessions, events identical 146/146. Flow overhead (instant fake model, p50 of 60): stop->commit 30 s audio 0.23-0.26 vs 0.22 ms, 5 s 0.09 vs 0.08 ms. With the GPU decode: p50 39.95 vs 40.26 ms (earlier runs ±2 ms noise). Also: streaming_host::np_array now copies once. Binary 97,908,392 bytes. |
| worker.py part 1 (routing) | wldictate-core::worker::route | done | ceaaed7 | Ported: _handle_final, _finish_voice_stop, _execute_voice_command, session_join_timeout; BATCH_DECODE_BUDGET_S now defined in Rust (parakeet.py re-exports). Python keeps the signatures (correcting = _is_correcting(emitter) evaluated in Python, as before). Parity: 3000 random calls (21 utterances incl. commands/literal/stop phrases, plain/correcting/wrapped emitters, with/without coordinator, merge_all, failures injected at calls 1-3) give identical call logs, results and raised errors: 38 stops, 880 raised, every emitter op exercised. Join timeout identical on 12 configs. Existing routing tests (CorrectingEmitter on a screen device) pass. Binary 97,910,152 bytes. |
| worker.py part 2 (capture + session loop) | wldictate-core::worker::{capture,session} | done | c1c9cc6 | Ported: _CaptureManager (now a Python subclass of native CaptureManagerCore; AudioCapture still looked up at call time) and the _run_session loop: spotter/gate/session dispatch, rollover chunk merge, voice stop (kws/command), stop flush, drain/release, except Exception (BaseException passes) and finally order. Object construction (emitter, formatter, gate, streaming session, coordinator) stays in Python until those move. Parity: 1500 random sessions (scripted gate results/finals, spotter, contextual, 16/48 kHz, overruns, failure at any of the first 59 calls, 10% BaseException) give identical call logs and raised errors (647 session failures, 617 invalidates, 281 kws + 53 command voice stops, 72 BaseExceptions); 300 random capture-manager runs (name/index identity, dead streams, failing stop) identical. Live: real VAD + CUDA Parakeet streaming, 40 LibriSpeech sessions, events identical 40/40 (42 commits). Loop overhead (energy VAD, real StreamingSession, 3000 frames, median of 5): 2.6 vs 2.2-2.6 us/frame (32 ms frames) after interning method names (first version 3.5 vs 2.6). Binary 97,921,832 bytes. |
| worker.py part 3 (engine selection/loading) | wldictate-core::worker::engine | done | c73720e | Ported: _pick_engine, _load_engine (cloud->local, parakeet->whisper fallbacks, ready line), _load_named, _load_parakeet (vulkan->cpu fallback + notify, ensure_cuda), _load_cloud (missing-key RuntimeError), _resolve_by_name (ValueError only, repr of name), _pin_gpu and _load_whisper messages/device; CLOUD_ENGINE/BATCH_ENGINE/PARAKEET_ENGINES defined in Rust. Python passes the probes/loaders as callables looked up at call time (tests still replace _load_parakeet etc.). Fixed the worker reference copy: indented relative imports pointed at tests/py_reference siblings (cloud), now wldictate.*. Parity: 2000 random machines (engine x device x fallback x cuda x backend x key, failures in vulkan/onnx/whisper/cloud/ensure_cuda/warmup, 5% BaseException) give identical results, raised errors and event/log/notify sequences for _load_engine and _load_named (all 4 engines + both exception kinds reached); resolve_by_name 48 cases, pin_gpu 3 cases identical. Binary 97,936,320 bytes. |
| worker.py part 4 (run: startup + command loop) | wldictate-core::worker::run | done | 3456759 | Ported: run()'s startup order (config warnings, GPU pin, contextual autoselect notes, engine load / exit 1, engine fallback recorded, idle-unload off for cloud, ready, mic by name, persistent pre-open + failure log) and the command loop (idle upkeep between sessions, quit/EOF, stop with join timeout and stuck-thread error, wake on/off, start: already-active, contextual disabled / batch engine / TransformUnavailable + notify, device re-resolve, wake pause, reap, batch vs live launch, shutdown order). Python keeps the objects (_Run: stdin reader thread, queue, session threads) and exit_worker (process exit: os._exit after parakeet.cpp). worker.py is fully ported. Parity: 120 random configs x command scripts (load failure, pre-open failure, transform/notify failures, wait/voice-stop/stuck sessions) give identical call/event logs and exit codes; EOF exit. End-to-end: built binary `--worker` over stdin: ready, listening, start ignored while active, stopped, contextual refused (disabled in config), worker exiting, exit 0. Binary 97,946,416 bytes. |
| transform.py part 1 (prompt + output cleaning) | wldictate-core::transform::prompt | done | 71d1931 | Step 6 starts. Public API kept: SYSTEM_PROMPT, REVISE_MARKER, _truncate, _user_prefix, build_user_message, _clean_partial, _clean_output (callers: Transformer, TransformCoordinator, tests). The four regexes (_RE_THINK, _RE_LEADING_ORPHAN_THINK, _RE_FENCE, _RE_PREAMBLE IGNORECASE) are hand matchers with re semantics (pycompat is_space / ignorecase_eq; the preamble always ends at the first colon, so each alternative is a length check); SYSTEM_PROMPT is include_str! of a file generated from the Python string. Parity: 60,000 random strings from the pieces the cleaners look for (think tags, fences, marker, both colons, Unicode spaces incl. 0x1c-0x1f, keyword case variants incl. ſ/K, CJK keywords, long runs at the {0,N} bounds) identical for _clean_output and _clean_partial; every keyword x offset 0-33 x suffix 0-51 identical; _truncate incl. negative caps; 500 random prompts identical. clean_output 1.90 -> 0.84 us, clean_partial 1.88 -> 0.94 us. Live contextual transform not run: contextual.enabled is off in the owner's config and the LLM call path is still Python. Binary 97,951,008 bytes. |
| transform.py part 2 (context capture) | wldictate-io::context | done | 0b076a6 | Ported: _wl_paste (argv, 0.5 s, errors=replace, rc/NUL checks), capture_screenshot (hyprctl -j activewindow 1 s, JSON at/size unpacking incl. Python str() of ints/floats/bools/None and 2-char strings, area check, 1120 px long-edge scale with %.3f, grim argv, 2 s, empty output), capture_context order and truncation (title 300). Commands still run via subprocess.run (looked up at call time; existing tests patch it) through a host trait; except Exception degrades, BaseException propagates. Known untested divergence: non-standard JSON from hyprctl (NaN, ints > u64, dict-valued at) is a failure in Rust; hyprctl never emits these. Parity: 4000 random scripts (wl-paste/hyprctl/grim return codes, outputs, NUL, exceptions incl. 6% BaseException, malformed JSON, odd at/size types, float/bool sizes, caps 0-4000) identical results, raised errors and subprocess argv+kwargs. Live on the owner's Hyprland session: window class/title, selection, clipboard identical to Python; both return a PNG of the focused window (~600 KB). Binary 97,958,112 bytes. |
| transform.py part 3 (httpclient JSON + SSE) | wldictate-engines::{http,sse} | done | c4b17e7 | httpclient.post_json and stream_sse (used only by the transform backends) now run in Rust; bodies still serialized by json.dumps in Python so request bytes are unchanged; replies go through serde_json -> json.loads as for post_multipart. SSE: same framing rules as _sse_events (CRLF, comments, event:, multi-line data, final unterminated event, [DONE], non-JSON skipped, invalid UTF-8 replaced); per-read timeout (ureq timeout_per_read, as urllib's socket timeout) instead of a total body timeout; closing the generator closes the connection. Known differences: ureq adds `Accept: */*` to post_json; 'reply is not JSON' wording comes from serde_json; a connection reset mid-stream is an HttpError ('connection lost reading the stream') where urllib raised the raw OSError; header names keep their case (urllib capitalized them). Parity on a local server: 400 random requests (JSON and SSE replies split at random points, 6 error statuses with 5 body shapes, non-JSON/non-object replies) give identical results, errors (statuses, messages) and received path/body/headers; a 1.8 s stream with 0.3 s gaps passes a 1 s timeout and a 1.5 s gap times out, both sides; closing after the first event closes the server's connection. Live HTTPS: Anthropic and OpenRouter 401 messages identical to urllib. A live LLM completion not run: no local OpenAI-compatible server is running and no key is read. Binary 97,965,168 bytes. |
| transform.py part 4 (backends) | wldictate-core::transform::backend | done | 578ca95 | Ported: OpenAI-compatible endpoint rules (openrouter / local prefixes, URL join, Bearer only with a key), Anthropic headers, both request bodies (system message, reasoning exclude, cache_control system block, stream flag last), both user_content shapes (own base64), complete() reply parsing, both streaming parsers (error events, finish/stop reason, deltas), resolve_api_key (file wins, OSError falls through, strip) and make_backend's choice and messages. Replies stay Python objects read through a host trait with Python operations (.get, [0], truthiness, ==, str, ''.join), so malformed replies raise the same exception types and messages. Transport stays httpclient (part 3). Parity: 6000 random backend runs (both APIs, streamed or not, malformed replies, wrong types at every level, error events, truncation) give identical output, exception type+message, request bodies sent and prewarm behaviour; 1000 user_content cases incl. empty/odd screenshots; 600 random profiles (missing/blank/good/directory key files, env set/blank/unset, 3 backends, local/remote URLs) identical keys, backend class, headers and error messages. Live LLM call not run (no local server, no key read). Binary 97,981,512 bytes. |
| transform.py part 5 (Transformer) | wldictate-core::transform::transformer | done | 9364aca | Ported: profile checks and messages, per-session system prompt (persona strip, vocabulary join), app hints (key lowercasing with dict duplicate-key semantics, first substring match), screenshot policy, history turns, error wrapping ('Type: msg') and the empty-output message. The call flow (generator, TransformError passthrough, cause chaining, capture_context fallback, optional prewarm/user_content/complete_stream) stays in Python: it is host control flow over host objects. Parity: 3000 random Transformer runs (profiles incl. unknown/no-model, persona/vocabulary/hint mixes incl. Unicode case pairs, 4 screenshot policies, local/remote, stream/no-stream, with/without user_content, backend errors incl. truncation, prewarm failures) identical system prompt, screenshot flag, outputs, errors + causes, backend calls and capture calls; 2000 hint/class cases with case-mapping edge characters (final sigma, dotted I, ligatures, titlecase digraphs, Kelvin sign) identical. Binary 97,985,256 bytes. |
| transform.py part 6 (TransformCoordinator) | wldictate-core::transform::coordinator | done | 99804b0 | Ported: the stream state (raw, prefix, merged, merge_all, typed, restore) and generation, submit notice, cancel with restore-on-partial, stale-generation drop, stream progress (clean_partial, merge on rollover/revise, separator prefix, publish vs sync), stream error/done/timeout, stream finish (revise marker, no-op detection, history), non-stream apply (rollover merge, revise guard, no-op), finish_apply (reseed, trailer, bulk sync), restore_original (publish vs blocking sync), fail with the once-per-session notice. Python keeps the thread pool, futures, the event queue, history deque (tests append to it) and the poll/drain loops; emitter/formatter/history/notify/on_error are reached through a host trait calling the Python coordinator. _stream is now the event queue (None when no stream), _generation a read-only property. Parity: 4000 random scripts (streamed and not, publish or sync-only emitters, stepwise deltas from a gated fake LLM incl. revise marker, think tags, preambles, quotes, empty output, LLM errors, rollover merges, random merge_previous/logical/sync/end_utterance results, polls, cancels mid-stream, drains that time out, history inserts) give identical emitter, formatter, notify and error call sequences with arguments, and identical stream/pending/history state after every step. Binary 97,992,480 bytes. Step 6 done. |
| wordfix_recent.py | wldictate-core::wordfix_recent | done | a200b0f | RecentWords is the Rust class itself (same constructor, add_text, words, last; a negative limit still raises IndexError 'pop from an empty deque'); the [\w'’]+(?:-[\w'’]+)* regex is a hand matcher on pycompat::is_word; existing_rule/merge_rule normalize keys in Rust and keep values as the original objects. Parity: 5000 random add_text sequences (limits 20/3/1/0/-1, None/empty text, apostrophes, hyphen runs, Unicode letters/digits/case pairs, odd spaces) identical words/last/errors; 8000 random rule maps x heard/wanted identical lookups, merged dicts (order included) and ValueErrors. Tray started with it (service active, no traceback). Binary 97,999,400 bytes. |
| single_instance.py | wldictate-io::single_instance | done | 77a0239 | already_running: os.path.dirname semantics (trailing slash, root, empty -> ENOENT like makedirs('')), create_dir_all, open O_RDWR|O_CREAT|O_CLOEXEC 0600, flock LOCK_EX|LOCK_NB; EWOULDBLOCK closes the fd and returns True; held fds stay open for the process (as Python's leaked fd). Errors are OSError(errno, strerror, path) so Python picks the same subclass. lock_path stays Python (config paths). Parity: Rust holder vs Python checker and the reverse across processes (lock seen, freed on exit, mode 0600); 8 odd paths (relative, parent is a file, path is a directory, trailing slash, read-only dir and below it, doubled slash, plain) identical outcome and errno. Live: with the service tray running, a second dist/wl-dictate prints 'wl-dictate is already running.' Binary 98,000,728 bytes. |
| ipc.py | wldictate-core::ipc + pyjson | done | bc18365 | parse_command/parse_event/format_command/format_event in Rust; Command/Event dataclasses stay Python. New pyjson module: json.loads semantics (strict control chars, \uXXXX surrogate pairs, NaN/Infinity/-Infinity, ints as text of any size up to the 4300-digit limit, duplicate keys keep first position with last value, nesting > 900 raises RecursionError as Python does) and json.dumps defaults (', '/': ' separators, ensure_ascii \uXXXX with UTF-16 pairs). device keeps Python's isinstance(int) rule (bools pass). format_* write str/int/bool in Rust and hand other values to Python json.dumps. Known deviation: a lone surrogate inside a line read is replaced by U+FFFD (Rust strings cannot hold one; the worker never emits them). Parity: 100,000 random lines x both parsers (json.dumps of random objects with ensure_ascii on/off, indent, odd padding, 30% byte-mangled, plus 44 hand cases incl. BOM, ideographic space, 1., .5, -0, 01, duplicate keys, 4300/4301-digit ints, 100k-deep nesting) identical repr or RecursionError; 40,000 random format calls identical output and round-trip. Service ready event flowed through the Rust writer and parser live. Binary 98,011,560 bytes. |
| lexicon_live.py | wldictate-core::lexicon_live + wldictate-io::lexicon_live | done | 4876b04 | read_mined (splitlines, non-blank, cap 5000; unreadable -> [], invalid UTF-8 -> ValueError as Python's UnicodeDecodeError), entries_for (word-fix values, vocabulary, mined only with use_mined), build (WordFixer, or Corrector when enabled and the matcher is non-empty), common_words (split('\n', limit)[:limit], cached per limit). Live reload: stamp (path, config mtime, mined mtime), mtime 0 keeps the last build, config read via pyjson + config::normalize; unreadable/broken JSON keeps the last build. The lock is not held during a build (it may run Python under the GIL); racing threads may both build, last stored wins. Corrector is now a native class (fixer, matcher getters). Python keeps config_path, COMMON_WORDS_FILE and Config.to_dict for build/entries_for. Parity: 900 random configs x mined files (CRLF/CR/U+2028/FF/FS/NEL breaks, blank lines, BOM, 5003 lines, missing, directory, invalid UTF-8) identical read_mined/entries_for/build kind and apply output on 5 probe texts; 40 random reload scripts x 25 steps (config rewrites, broken JSON, deletion, mined changes, mtime bumps or not) identical kind/apply each step (WordFixer and Corrector both hit, reloads and kept builds both hit). Live: fixes() on the real config gives a Corrector, same output as the reference. Binary 98,024,576 bytes. |
| addon_setup.py | wldictate-engines::addon_setup | done | 2394cb3 | nvidia_gpu_present (dir has any entry), amd_gpu_present (card[0-9]* in readdir order, device/vendor stripped == 0x1002, unreadable skipped, non-UTF-8 raises ValueError like UnicodeDecodeError), vulkan_loader_present (dlopen libvulkan.so.1), parakeet_backend (probes are the module's Python functions, called lazily in the same order, truthiness as Python; exceptions propagate), progress lines (10 % marks per name, end line, {:.0} MB). ensure_cuda/whisper/handsfree/vulkan, _install, _link, _ensure_site stay Python: they patch Python's import path and ORT's provider dir, which go away with Python. Parity: 600 random DRM trees (card/non-card names, files for dirs, missing device, vendor as dir/dangling symlink/invalid UTF-8/odd whitespace incl. U+3000/NUL/case) identical True/False/ValueError (all three hit); nvidia probe on empty/full/file/missing/real dirs and the Vulkan probe identical; 5000 random backend cases (device, vendor, probe values of any truthiness, raising probes) identical result and probe call order; 1200 random progress sequences (sizes 0 to 2^60) identical log lines. Live: real probes (nvidia True, amd False, vulkan True) and auto -> cuda match the reference. Binary 98,029,568 bytes. |
| config.py (paths, load, save) | wldictate-io::config_file + wldictate-core::config::dump | done | 43e18c8 | config_dir/config_path/state_dir (XDG var unless empty, else expanduser: $HOME even empty, trailing slashes dropped), runtime_dir ($XDG_RUNTIME_DIR if a dir, else /tmp/wl-dictate-<uid>), socket_path; load (config.json if it exists, else first existing legacy path, migrated only when it parses to an object; unreadable/non-UTF-8/BOM/non-object -> defaults; migration save failure -> 'could not write migrated config: [Errno N] msg: path' warning); save (Path.mkdir(parents) failing on the same path as Python, write config.json.tmp, rename; OSError subclass with errno/filename(s)); json.dump(indent=2) writer with Python float repr, NaN/Infinity, ensure_ascii. Python keeps _legacy_config_paths (sys.executable, __file__) and passes them in. Parity: 600 random load trees (config/legacy present, missing, dir, dangling symlink, 9 broken/odd contents incl. BOM, NaN, dup keys, big int; read-only XDG dir so migration fails) identical to_dict, warnings and resulting files (77 migrations, 9 failed writes); 300 random saves identical files and errors (ok, NotADirectoryError, IsADirectoryError, PermissionError); 8 env cases identical paths. utils/worker_smoke.py added: drives a worker over stdin (service is disabled by the owner). Smoke: dist worker ready on cuda in 10.65 s, capture pre-opened, wake word ready, quit -> exit 0. Binary 98,037,112 bytes. |
| wl_dictate.py (CLI) | rust/wl-dictate (bin) | partial | fe33bbb | New workspace crate. main.rs: --help (the Python docstring), unknown option (repr, exit 2), dispatch; toggle.rs: socket_path then <exe dir>/.dictation.sock, 1 s write timeout, notify 'Dictation toggle failed: [Errno N] msg' / 'Tray app is not running' + 1 s flush; devices.rs; check_models.rs: argparse emulation (unique long-option prefixes, -h anywhere first wins, mutually exclusive message order, '--' and the rest unrecognized, --opt=value 'ignored explicit argument'), help text at 80 columns, report composed from wldictate-engines (probe, gpus, addon_setup, hardware) and the config_file loader; cuda_available = NVIDIA driver present (the binary has no CTranslate2, as the one-file binary without the Whisper add-on). Not ported yet: --worker, tray (exit 2 with a message). Parity (tests/test_cli_parity.py, Python source vs Rust binary, stdout+stderr+exit code): 22 argv cases, --check-models report under 8 configs (device vulkan/cpu, gpu found/unknown/uppercase, custom profiles incl. non-ASCII and long names), --devices, all 5 toggle verbs received identically by a socket server, no-tray failure. Not verified: argparse help at terminal widths other than 80 (Python wraps to the tty). Size 2,697,984 bytes; --help 1.0 ms, --check-models --json 52.1 ms (nvidia-smi probe) vs 1357/1411 ms for dist/wl-dictate. |
| parakeet.py (_model_files) | wldictate-engines::{hf, parakeet_models} | done | 33abfad | onnx-asr resolve_model + huggingface_hub snapshot_download for the Parakeet TDT exports: HF_HUB_CACHE/HUGGINGFACE_HUB_CACHE/HF_HOME/XDG_CACHE_HOME cache dir, HF_ENDPOINT, HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE; cached refs/main snapshot first (.ort twin fallback, config optional), else repo_info siblings filtered by onnx-asr's patterns (fnmatch), HEAD without redirects for X-Linked-Etag/ETag + Location, blob to blobs/<etag>.incomplete then rename, relative snapshot symlink, refs/main. Hub IDs must have model_type nemo-conformer-tdt; './dir' local. No token read or sent (public repos). Not written: trees/<commit>.json, .locks, CACHEDIR.TAG (huggingface_hub extras; it works without them). Narrowing: onnx-asr CTC/RNNT/AED names are refused by name (the Rust decoder is TDT only, as NativeParakeet already was). Parity (tests/test_parakeet_models_parity.py, fake Hub with LFS 302s): named and Hub-ID downloads build identical refs/snapshot links/blobs and identical returned paths; each side resolves the other's cache offline; CTC model, missing repo and offline-missing all error on both; real cache offline identical paths. Smoke: dist worker ready on cuda in 6.96 s, exit 0. Binary 98,050,136 bytes. |
| parakeet.py (transcribe logic) | wldictate-core::parakeet_words | done | b9dce0a | Retry variants (bucket pad, +1 bucket tail, 0.16/0.32 s leads) scored by (lost speech, -words) with early stop at MAX_UNCOVERED_S, tokens_to_words (CPython Neumaier sum for mean logprob, numpy pairwise mean for split energy), drop_trailing_stop, split_long cut points; constants exported from Rust. Decode stays a callback (`self._words`), so parakeet_cpp's override still applies. Parity (tests/test_parakeet_words_parity.py vs tests/py_reference/parakeet.py): 300 seeds tokens_to_words, 300 drop_trailing_stop, 150 transcribe with fake decoders (identical decode call sequence: 43 one-call, 22 two, 1 three, 84 four), 40 split cases (36 with cuts). Real model (utils/parakeet_words_real_check.py, CUDA, 40 LibriSpeech clips, 509 live-style windows): 509/509 identical words. Timing is call-order dominated (whichever side decodes a window first pays new shapes: 78.8 s first vs 44.7 s second, and 75.8 vs 44.6 swapped), so no speed claim. Smoke: dist worker ready on cuda in 10.25 s, exit 0. Binary 98,058,904 bytes. |
| worker.py (boot + command loop) | rust/wl-dictate src/worker, assets.rs, build.rs | partial | bc35343 | `wl-dictate --worker` in Rust: config load + warnings, GPU pin (CUDA_DEVICE_ORDER/CUDA_VISIBLE_DEVICES), contextual profile auto-select, engine pick/load/fallback through wldictate-core::worker::engine (ONNX Parakeet CUDA/CPU, parakeet.cpp + Vulkan with add-on install, cloud with key file/env), bucket warmup, ready, mic name resolve, persistent pre-open, stdin reader, core::command_loop, shutdown; `_exit` after Vulkan like exit_worker. ONNX Runtime 1.32.0 (onnxruntime-gpu capi, WLD_ORT_CAPI at build) and onnx-asr's MIT NeMo preprocessor graphs (rust/wl-dictate/assets/onnx-asr, sha256 identical to the wheel) are embedded and written once to $XDG_DATA_HOME/wl-dictate/runtime/<hash>/; the CUDA add-on provider is linked there. Not yet: dictation sessions (a start reports an error), hands-free wake word, idle unload, Whisper. Parity (tests/test_rust_worker_boot.py, integration): identical event lines vs the Python worker for CPU, missing pinned GPU and cloud-without-key configs (timings masked). Real config smoke: ready on cuda 3.41-3.58 s warm (first run 6.60 s: runtime extraction) vs Python dist 5.17-5.60 s. Binary 39,943,056 bytes. |
| worker.py (live session) + emitter.py + render.py | rust/wl-dictate src/worker/{live,emit,render,proc}.rs | partial | 6fb7714 | Live (streaming) sessions in standard mode: capture via the shared CaptureManager, Silero VAD (energy fallback) + VadGate, streaming::Session on the ThreadExecutor with the loaded model, TextFormatter + live lexicon fixes, render thread (latest-wins publish), correcting/commit emitters over vkbd/wtype/wl-copy (stdout/null via WL_DICTATE_EMIT), session thread with stop/join. Silero model and common_words.txt now embedded too. E2E (utils/live_session_e2e.py: fixture into a PipeWire null sink, worker reads its monitor): Rust commits and final screen identical to the Python worker in correcting (20 s) and commit (full 61 s, 86 commits) modes. Not yet: parakeet-batch engine, contextual transforms, hands-free wake word / stop phrase, idle unload, Whisper. |
| batch.py (parakeet-batch session) | rust/wl-dictate src/worker/batch.rs, model.rs recognize | done | a8066ec | wldictate-core::batch flow with the shared capture manager, VAD, Model::recognize (ONNX tokens / parakeet.cpp doc text through parakeet_words::recognize split_long; cloud in CLOUD_CHUNK_S requests), fresh TextFormatter + lexicon fixes, one commit-mode emitter per session. E2E (utils/live_session_e2e.py --engine parakeet-batch, full 61 s clip): commit and screen text identical to the Python worker; decode 0.30 s vs 0.31 s. |
| handsfree.py (wake word + stop phrase) | rust/wldictate-engines/src/kws_model.rs, rust/wl-dictate src/worker/handsfree.rs | done | 0fec842 | HandsFree controller: background spotter build (sherpa-onnx add-on install, KWS model download + sha256 + .tar.bz2 extract via the pure-Rust bzip2 crate), wake listener thread on the shared capture (emits wake, keeps queued audio), pause/WAKE_KEEP_AUDIO_S, wake_on/off, in-session stop-phrase stream. E2E (utils/handsfree_e2e.py: espeak-ng phrases + clip through a PipeWire null sink, script acts as tray): events, commits and screen identical to the Python worker. |
| worker.py contextual + model_holder.py (idle unload) | rust/wl-dictate src/worker/{transformer,llm,coord,managed}.rs | done | (this commit) | Contextual mode in the Rust worker: Transformer (profile checks, key resolution, backend pick, screen-context capture, prewarm, history turns) over wldictate-core::transform::{backend,transformer,prompt}; llm.rs is the HTTP/SSE transport (wldictate-engines http/sse) with Python's reply-parse error names; coord.rs is the TransformCoordinator thread/channel shell over core::transform::coordinator (submit, stream, poll, drain, cancel_pending, timeout, notify, history of 4). Idle unload: managed.rs wraps the model in wldictate-engines::model_holder (lock per decode, reload via load_named, touch at session end, maybe_unload between sessions). E2E vs the Python worker, same stub server (utils/llm_stub.py): contextual commits/screen/errors identical (streaming and --no-stream), stub request bodies identical (18 requests, clipboard masked); dead-server run gives the same `transform failed (keeping dictated text): HttpError: ...` errors and plain screen. Idle unload (utils/idle_unload_e2e.py, 3 s): identical log lines. nvidia-smi: after unload the Rust worker drops 3560 -> 274 MiB. Not yet: Whisper (other agent), tray, settings window. |
| transcriber.py (Whisper) | rust/wldictate-engines src/whisper_cpp.rs + whisper-shim/, rust/wl-dictate worker/{model,load}.rs | **gate failed, disabled** | (this branch) | Whisper on whisper.cpp as a `dlopen` add-on (`libwlwhisper.so`, C shim + CUDA build, 90 MB, not in the main binary: main +25,400 B) instead of whisper-rs static linking (>= +80 MB). Gate on the 320 clips, same model, idle GPU 1 (details docs/rust-whisper-gate.md): small.en (default) WER 4.549 CT2 vs 4.780 cpp (+0.231, FAIL), p50 178.2 vs 150.7 ms; large-v3-turbo 2.662 vs 2.512, p50 174.9 vs 139.3; large-v3 4.794 (CT2 hallucinates trailing phrases) vs 2.309, p50 327.0 vs 257.2. E2E (live_session_e2e --engine whisper): runs, but words differ from Python and show repeats. Gate decision: owner accepted (see Behaviour changes). Not done: add-on pin/hosting, CPU build. |
| tray.py + tray_menu.py + osd.py | rust/wl-dictate src/tray/ | partial | (this commit) | `wl-dictate` with no arguments is the tray: ksni StatusNotifierItem + dbusmenu (status, start/contextual, wake word, Quick Settings, devices, settings, word fix, log, restart, quit), slint recording pill placed through Hyprland IPC, toggle socket (SO_PEERCRED), worker supervised as `wl-dictate --worker` with exponential backoff and worker.log rotation, config apply via needs_worker_restart. `--settings` / `--wordfix-dialog WORD [RECENT...]` are spawned as own-executable children (still 'not ported' here); config is reloaded when they exit. Not yet the service entry point. E2E (utils/tray_e2e.py, temp XDG dirs, WL_DICTATE_EMIT=stdout): item registered on the watcher, GetLayout labels, start/stop/hold verbs, killed worker restarted, pill screenshot. Binary 53,765,304 bytes; tray RSS 43 MB idle (+worker 57 MB tray after sessions); `--toggle` CLI round trip 7-28 ms. |
| settings_ui.py + settings_widgets.py + settings_extras.py + settings_schema.py + wordfix_dialog.py | rust/wl-dictate src/settings/, ui/*.slint | done | (rp-settings) | `wl-dictate --settings` and `wl-dictate --wordfix-dialog [WORD...]` in slint (winit Wayland + femtovg, software fonts via fontique). Schema table generated from settings_schema.py (utils/dump_settings_schema.py, fixture tests/fixtures/settings_schema.json); all 8 pages + About, every widget kind (switch, int/float spin with limits/suffix, choice, device/GPU/profile pickers, combo, multi-line list/map/fixes editors), LLM-endpoint editor (add/edit), API key store (mode 600), reset page, live dirty/restart status line, Esc closes, Ctrl+S saves. Save merges the changed paths into a fresh read of config.json and writes via wldictate-io save_to; load-then-save is byte-identical to Python Config.save (utils/dump_config_roundtrip.py fixtures). Real runs under a temp XDG_CONFIG_HOME on the live Hyprland session: every page screenshotted, switch click + Save wrote only the changed key (stdout `{"event":"saved",...}`), word-fix dialog replaced/added a rule. Binary 54,466,720 B vs 42,414,472 B without the UI (+12.05 MB, slint+winit+femtovg+wayland); first frame ~460-650 ms from launch (devices scan ~140-230 ms of it), RSS ~194 MB. |

## Deviations from the harness

- `rust/wldictate-core/src/pycompat.rs` reproduces Python `str`/`re`
  character classes (\s, \w, isupper, splitlines, IGNORECASE incl. CPython's
  `_casefix` table). Hand-written matchers replace regexes with lookaround,
  so no regex engine dependency yet.
- textproc keeps the Python regexes via fancy-regex (lookaround), with
  Python's classes spelled out: `\s` → `[\s\x1c-\x1f]`, `\w` →
  `[\p{L}\p{N}_]`, `$` → `(?=\n?\z)`.

- Parity for pure logic: the pre-port Python is kept in
  `tests/py_reference/` and `tests/test_native_parity.py` compares it with
  the Rust version on fixed + generated inputs (seeded, no Hypothesis dep).

- `wl-dictate-toggle` not in the workspace (see Layout).
- `ruff format --check` gates only the files a commit touches: 51 files
  were never ruff-formatted, and mass reformatting would hide the port's
  real diffs. `ruff check .` gates the whole repo.

- Energy math matches numpy bit for bit (`npcompat.rs`): `np.mean`'s
  pairwise sum (8 accumulators, halves on multiples of 8) in the array's
  dtype, and `np.percentile`'s linear `_lerp`. A plain sequential sum
  differs in the last bits and can move `gap_cut`'s argmin.
- Audio crosses into Rust by the buffer protocol, read in place when
  C-contiguous (no numpy crate). `verify_cut` hands `decode` slices of the
  caller's own array, so slicing stays numpy's.
- `wldictate-core` builds at opt-level 3 (workspace default "s"): the
  energy loops run on every decode window.
- Replay harness (`tests/replay_harness.py`, `utils/record_replay.py`,
  `tests/fixtures/replay/`): recordings of the real live path (Silero
  VadGate, StreamingSession, Parakeet on GPU 1, user config, NullEmitter
  behind CorrectingEmitter + RenderProxy) played in real time. Replay is
  deterministic: decodes run when the recording says they finished, the
  pool's `done()`/`result()` answers and the decode timer are replayed.

- streaming: `_normalize` uses `unicode-normalization` NFKC plus a
  casefold table generated from Python (`utils/gen_casefold.py`, Unicode
  16, 1,557 entries); regenerate when Python's Unicode version changes.
  The session is generic over `Host`/`Executor`; the PyO3 wrapper accepts
  `_pool`/`_timer` (replay) or honours a patched module
  `ThreadPoolExecutor`/`time` (recorder). Private attributes the unchanged
  tests reach into (`_inflight`, `_speculative`, `_buffer`, `_trimmed_raw`,
  `_transcriber`, `_emitter`, `_on_error`, `_split_context`) are exposed.

- render: queue, coalescing and the thread are Rust; `RenderProxy` stays
  a Python `Emitter` subclass forwarding to `wldictate_native.RenderThread`
  (it must subclass the ABC while Python callers type-check it). A
  `BaseException` (not `Exception`) raised by the wrapped `sync` during a
  publish killed the Python render thread (later barriers then hung); the
  Rust thread reports it as "render failed: ..." and keeps running. Not a
  reachable path in the app (no code raises SystemExit/KeyboardInterrupt
  from an emitter); logged as the one deliberate difference.

- vkbd: kept the hand-written wire protocol instead of the plan's
  `wayland-client` + `xkbcommon`: byte-identical requests are then
  checkable, and nothing is gained from xkbcommon (the compositor compiles
  the uploaded text). The pure helpers test_vkbd calls on a bare
  instance (`_char_plan`, `keymap_text`, `_handle_event`, `_sym_code`)
  delegate to native functions; a connected instance keeps all keymap
  state in Rust.

- parakeet: the decode (log-mel graph, encoder, TDT greedy loop with
  onnx-asr's 10-token cap and duration-index step) runs in Rust on the
  process's libonnxruntime with ort's `cuda` feature (registration only;
  load-dynamic links nothing). onnx-asr stays for model resolution and
  download (huggingface_hub) and ships the preprocessor graphs. On the
  CPU the features come from `nemo128.onnx` instead of onnx-asr's NumPy
  code: same words on every clip, probs within 1e-4. CUDA provider
  registration failure falls back to the CPU per session, as the
  provider list did; `device` reports the encoder's. split_long,
  bucketing, retry variants and tokens_to_words stay in Python (they
  are shared with parakeet.cpp). Not measured: a decode from the frozen
  binary (the service runs from the venv; it decoded the 12 warm-up
  buckets on CUDA through the native path).

- hardware: Rust runs the probes (spawn + 4 s kill timeout, stdout read
  on a thread), parses, and owns tiers and selection; Python keeps the
  dataclasses, process cache, CUDA check (imports ctranslate2), cfg
  mutation and the report/CLI. Differences, none reachable from the real
  tools: digits are ASCII-only (Python's \d and float() take any Unicode
  digit); rocm totals past i64 MB saturate instead of growing a big int;
  "inf" VRAM is skipped where Python raised OverflowError; non-UTF-8
  probe output is decoded lossily where Python raised.

- addons: sha256 via ring (already linked for rustls) instead of the
  plan's `sha2`; zip (deflate via flate2/miniz_oxide) and tar for
  unpacking. Resumable download as planned: urllib's read() returns a
  short body silently when a connection drops, so the old code could
  never finish a dropped download (it failed the sha check, no retry).
  A member missing from an archive is AddOnError("not a file in ...")
  instead of a bare KeyError; tar symlink members are refused (tarfile
  would follow them). The pin table lives in Rust; Python builds its
  dataclasses from it. The frozen first-run download path is not run in
  the smoke test (the CUDA add-on is already installed).

- cloud/http: `ureq` on rustls + ring with the system CA store
  (`platform-verifier`). native-tls was tried first: it needs
  libssl/libcrypto.so.4 (7.2 MB; Python's ssl is statically linked, so
  they would be new in the bundle) and pins an OpenSSL soname. ring over
  aws-lc-rs: no cmake, smaller; rustls marks ring deprecated only for the
  missing post-quantum key exchange. Differences from urllib, all on
  failure paths: the OS error text after "cannot reach host:" (ureq's
  wording), "reply is not JSON: ..." detail (serde_json's wording), and
  timeouts are per phase (connect, send, response head, body) rather than
  per socket read. JSON reply key order is sorted (serde_json without
  preserve_order; enabling it would reorder config output). post_json and
  stream_sse stay Python until transform (step 6).

- handsfree: sherpa-onnx through its C API (dlopen of
  libsherpa-onnx-c-api.so from the installed wheel / add-on, found with
  find_spec without importing) instead of sherpa-rs: same library build
  as the Python path, no new download. bpe.model is tokenized by a small
  unigram SentencePiece port (f32 scores; summation order decides exact
  ties, as in the C++). Keywords go in keywords_buf, not a temp file.
  The C API maps threshold/score 0 to its defaults (0.25 / 1.0); the
  settings UI floors are 0.01 / 0.5, so reachable values are unaffected.
  Model download, WakeListener and HandsFreeController stay Python until
  the worker moves (step 5).

- audio: PortAudio (dlopen of libportaudio.so.2, as sounddevice does)
  instead of `cpal` + `rubato`, deviating from the plan table: device
  indices and names must stay the ones the tray (still sounddevice) and
  saved configs use, and rubato would change the samples the VAD sees.
  The DSP replicates the numpy code; np.convolve's OpenBLAS ddot sums in
  a kernel-specific order, so float64 intermediates may differ in the
  last bit; the float32 outputs were identical on every sample tested.
  The callback copies into a Mutex/Condvar queue and never runs Python.

- vad: `ort` loads libonnxruntime at run time (`load-dynamic`) instead of
  linking it: one ONNX Runtime version for the whole process, no second
  copy in the Rust module, and the step-5 engines (Parakeet on `ort`)
  reuse it. The gate keeps frames as opaque objects (Python arrays), so
  `speech_frames` returns the very arrays that went in.

- emitter: side effects (`subprocess.run`, clipboard, focused window,
  virtual keyboard, `threading.Timer`, stderr) stay Python calls made from
  Rust through a `Host` trait, looked up per call: the tests patch them
  and the GIL is needed for them anyway. Decision logic, argv building
  and the region diff are Rust. `_MAX_BACKSPACES` stays a module global
  read per sync (test_correcting_emitter patches it).

- config: Python ints beyond i128 travel as decimal text (`Raw::BigInt`).
  An int above ~1.8e308 in a float field made Python's `float()` raise
  OverflowError (load crashed); Rust parses it to inf, which the range
  check resets with a warning or, for unchecked fields, stores as inf.
  Not reachable from a hand-written config.

## Behaviour changes (owner-approved)

- Whisper: whisper.cpp accepted as the Whisper engine (owner decision after
  the gate, docs/rust-whisper-gate.md). `WLD_WHISPER_CPP` is gone: engine
  `whisper` loads by default in the Rust worker. The default `model` is now
  `large-v3-turbo` (was `small.en`) in the Rust config defaults and the
  Python reference (`wldictate/config.py`, `tests/py_reference/config.py`),
  the README table and the tests that pinned it. The `auto` picker tables are
  unchanged.
- Whisper streaming repeated/lost words ("Hamburg Museum Hamburg Museum",
  "His his watch watch"): whisper.cpp's heuristic token times are up to a
  second off and it stamps "." at the next segment's start. The streaming
  engine cuts audio at word ends, so a word ending past the cut was heard and
  typed again, and a word before it could be dropped. Fixed: the shim enables
  DTW on the model's alignment heads (ABI 2, `t_dtw`), `whisper_align.rs`
  turns them into faster-whisper-style word times, punctuation no longer
  stretches a word. Unknown/distil models fall back to the heuristic times.
  Cost: DTW needs flash attention off in whisper.cpp (see bench).
- `hf.rs` falls back to moving/copying the blob when symlinks are refused
  (exFAT), as huggingface_hub does.

## Bugs found

All three were ported as is, then fixed in Rust after step 1 (one commit
each). The parity oracle carries the same fix, so parity still covers
every generated input.

- wordfix.WordFixer._replace looked the replacement up by the lowercased
  matched text, not by the rule that matched. Under IGNORECASE these
  differ for "İ", "ſ", the Kelvin sign: another rule's replacement, or
  KeyError (28 of 15,000 generated texts) inside the formatter. Fixed
  eb67c82: the matched rule's replacement (oracle: `_FixedPyWordFixer`
  in the parity test).
- phonetic.phonetic_key: at i == 0, `word[i - 1]` was the LAST letter, so
  a word whose first and last letters match lost its first letter ("bob"
  → "B", "kayak" → "YK"). Fixed 479d8ae: "BB", "KYK". Lexicon eval unchanged
  (jargon WER 6.85→4.93, terms 66.3→85.9 %; libri 0 words changed).
- commands.strip_literal: "Literallyfoo" returned "foo" (no separator
  needed after the guard word). Fixed: the guard word must end at a
  space, "," or "." or the end of the text.
- vkbd._socket_path / emitter._guess_wayland_env (step 3): with
  WAYLAND_DISPLAY unset, discovery takes the first `wayland-*` entry that
  is not a `.lock`, which can be another program's socket: here
  `wayland-1-awww-daemon.sock` (wallpaper daemon), so the handshake
  failed with "Connection reset by peer" (reproduced with the Python
  reference and the port). Only reachable when the worker's environment
  lacks WAYLAND_DISPLAY. Ported as is; fixed in both places: only
  `wayland-<N>` names, lowest first (Rust test + test_vkbd case).
- Parity audit gaps (rp-gaps), Rust worker/CLI vs Python:
  - **Wake word crash/"keyword spotter failed to load" around boot.**
    Root cause (gdb, `thread apply all bt` on a SIGSEGV): `quit` (or EOF)
    arriving while the `kws-prepare` thread is inside
    `SherpaOnnxCreateKeywordSpotter`. `main()` returned, Rust called
    `exit()`, and sherpa's own `libonnxruntime.so` ran its global
    destructors (the `onnx::TypeProto` type-string hashtable) under the
    still-running build: SIGSEGV in `onnx::Utils::DataTypeUtils::ToType`,
    or bogus ORT errors ("Invalid tensor data type 1", "GetElementType is
    not implemented", "This is an invalid model") and sometimes SIGFPE or a
    hang. Not the two ORT copies: the worker's 1.32 and the add-on's 1.28
    have different sonames and versioned symbols and coexisted in 13/13
    boots that were not quit during the build. Fix: the worker always ends
    with `_exit` after flushing (it already did so for Vulkan). The audit's
    runs quit within 0-1.5 s of `ready`, inside the ~1 s build window.
    Python daemon threads die with the interpreter, so it never ran into
    this.
  - `--toggle`: connect had no timeout (Python `settimeout(1.0)`); now a
    non-blocking connect with a 1 s poll. A full backlog fails at once with
    EAGAIN, as in Python.
  - Non-UTF-8 environment entries panicked `std::env::vars()` in the audio
    session thread (wtype emitter, transformer context, hypr IPC). Now
    `vars_os`; non-UTF-8 entries are passed to child processes unchanged.
  - `device` / `device_name` numeric strings: Python's `int()` strips
    whitespace and accepts `+`/`_`; Rust used `i32::parse` and silently fell
    back to the default input for ` 5 ` or out-of-range values. Now parsed
    like Python (saturating i64) and an out-of-`i32` device fails the
    session with PyO3's "number too large/small to fit in target type".
    Not covered: non-ASCII Unicode digits that `int()` accepts.
  - SIGINT/SIGTERM exit codes 130/143: not a Rust gap. Those codes come
    from the `uv run` wrapper. The Python worker run directly dies with
    -2/-15 (SIGINT also prints a KeyboardInterrupt traceback), the same
    status as the Rust worker. The tray handles both signals in both ports.

## Sessions

- 2026-12-13: workspace + `wldictate-py` (notify moved from the
  `wldictate_io` module to `wldictate_native`).
- 2026-12-13 (2): wordfix 1c63177, lexicon 66a842d, textproc 2bb80f5.
  Gates each: cargo fmt/clippy -D warnings/test (22 Rust tests), full
  pytest, ruff check. `./build-pyinstaller.sh` ok, guards pass, binary
  83,509,992 bytes (hand-off 82,867,992). Smoke: service active, worker
  `{"ev": "ready"}`, `wake word ready`, `wldictate_native` mapped in both
  processes. proptest not added (seeded generated-input parity tests
  instead, see Deviations). Not done in step 1: config.py (mutable
  dataclasses used by every module and the settings UI; plan: Rust
  validates/normalizes the JSON, Python dataclasses stay the holder until
  step 7), then delete the Python fallbacks. Next: config.py.
- 2026-12-13 (3): config 4b8d4e0; Python fallbacks of all step-1 modules
  deleted (see git log): `wldictate_native` is now required. Gates:
  cargo fmt/clippy/test (31 Rust tests), full pytest, ruff check,
  `./build-pyinstaller.sh` ok, binary 83,524,552 bytes. Smoke: service
  active, `{"ev": "ready"}`, `wake word ready`, native mapped in both
  processes. Step 1 complete. Next: the three logged bug fixes (separate
  commits), then step 2.
- 2026-12-13 (4): trimcut/coverage (see table), streaming. Gates:
  cargo fmt --check, clippy -D warnings, cargo test (46 Rust tests), full
  pytest, ruff check (ruff format --check: 49 files pre-existing at HEAD,
  new files formatted), replay parity on both recordings,
  `./build-pyinstaller.sh` ok, guards pass, binary 83,685,128 bytes.
  Smoke: service active, `{"ev": "ready"}`, `wake word ready`,
  `wldictate_native` mapped in tray and worker. Next: emitter/render.
- 2026-12-13 (5): step 2 closed (streaming 6ac9f2e); step 3: hypr
  17a8f2e, render 8656751. Gates each: cargo fmt --check, clippy -D
  warnings, cargo test (55 Rust tests), full pytest, ruff check, replay
  parity (streaming: session output; render: device ops), build ok,
  guards pass, binary 83,718,320 bytes. Smoke: service active,
  `{"ev": "ready"}`, `wake word ready`, native mapped in tray + worker.
  Next: vkbd (wayland-client + xkbcommon; parity = wire bytes for the
  recorded device-op streams), then emitter.
- 2026-12-13 (6): vkbd e903712, discovery fix 1de9a8f. Gates: cargo fmt
  --check, clippy -D warnings, cargo test (15 wldictate-io tests), full
  pytest, ruff check, wire replay parity (vkbd), build ok, guards pass,
  binary 83,752,152 bytes. Smoke: service active, `{"ev": "ready"}`,
  `wake word ready`, native mapped in tray + worker; real Hyprland
  handshake ok with no keys sent. Next: emitter (last of step 3). Plan:
  CorrectingEmitter diff/sync core to Rust; tests monkeypatch
  `emitter.subprocess.run`, `_focused_window_class`, `_read_clipboard`
  and `vkbd.get_virtual_keyboard`, so those call sites must stay
  reachable from Python (decide per call site; no test changes).
- 2026-12-13 (7): emitter b213a67. Step 3 complete
  (vkbd, emitter, hypr, render). Gates: cargo fmt --check, clippy -D
  warnings, cargo test (64), full pytest, ruff check, emitter replay
  parity (20 cases with fault injection), build ok, binary 83,766,064
  bytes. Smoke: service active, ready, wake word ready, native mapped in
  tray + worker. Next: step 4 (audio, vad, handsfree), smallest first.
- 2026-12-13 (8): vad 4fbe008; repo-wide ruff format 8962d55 (formatting
  only, ASTs identical; the format gate had been skipped before). Gates:
  cargo fmt --check, clippy -D warnings, cargo test (68), full pytest,
  ruff check + format --check, VAD parity (44 cases), build ok, binary
  96,904,288 bytes. Smoke: service active, ready, wake word ready.
  Pending owner decision (asked, no answer): move wl-dictate from GPU1 to
  GPU0 (`gpu` in config.json) for HyperQwen; GPU0 was 23.5/24 GB used by
  vLLM calibration, so left unchanged. Next: audio (step 4), then
  handsfree (check sherpa keyword spotting from Rust first).
- 2026-12-13 (9): audio e651f9e. Gates: cargo fmt --check, clippy -D
  warnings, cargo test (77), full pytest, ruff check + format --check,
  audio parity (22 cases), build ok (new libportaudio guard), binary
  96,921,904 bytes. Smoke: service active, ready, persistent capture
  pre-opened via Rust, wake word ready. GPU: the worker log now says
  GPU 0 (09:00.0); the move was made outside this loop.
  handsfree pre-check: feasible. The sherpa-onnx 2.0.4 wheel ships
  libsherpa-onnx-c-api.so exporting the keyword-spotter C API
  (SherpaOnnxCreateKeywordSpotter, ...DecodeKeywordStream,
  ...GetKeywordResult, ...ResetKeywordStream); crates sherpa-onnx /
  sherpa-onnx-sys 2.0.4 match the wheel version. Next: handsfree (last
  module of step 4).
- 2026-12-13 (10): handsfree 03228ab. Gates: cargo fmt --check, clippy -D
  warnings, cargo test (82), full pytest, ruff check + format --check,
  handsfree parity, build ok, binary 96,950,280 bytes. Smoke: service
  active, ready, wake word ready via the C API. Step 4 done. Also restored
  the dropped first docstring line of tests/py_reference/audio.py.
  Next: step 5 (parakeet first).
- 2026-12-13 (11): gpus 7636f91; new crate wldictate-engines. Gates: cargo
  fmt --check, clippy -D warnings, cargo test (84), full pytest, ruff
  check + format --check, gpus parity, build ok, binary 96,959,776 bytes.
  Smoke: service active, ready, GPU 0 pinned, wake word ready.
  Step 5 order deviates from "smallest first": model_holder and batch wrap
  Python transcriber objects, so they move with the worker after the
  engines (gpus, cloud, addons, hardware, parakeet, parakeet_cpp).
  Next: cloud.
- 2026-12-13 (12): cloud a8a4b85. Gates: cargo fmt --check, clippy -D
  warnings, cargo test (91), full pytest, ruff check + format --check,
  cloud parity (9 cases), live TLS check, build ok, binary 97,678,032
  bytes. Smoke: service active, ready, wake word ready. Cloud upload
  from the frozen binary not exercised (no cloud key configured; the
  owner's keys are not read). Next: addons.
- 2026-12-13 (13): addons 9345440. Gates: cargo fmt --check, clippy -D
  warnings, cargo test (94), full pytest, ruff check + format --check,
  addons parity (9 cases), live PyPI + GitHub downloads identical, build
  ok, binary 97,798,848 bytes. Smoke: service active, ready, wake word
  ready. Next: hardware.
- 2026-12-14 (14): hardware 698c1a7 (after fix 7f75ee7). Gates: cargo fmt
  --check, clippy -D warnings, cargo test (97), full pytest, ruff check +
  format --check, hardware parity (9 cases), CLI output identical, build
  ok, binary 97,852,600 bytes. Smoke: frozen `--check-models` and
  `--pick-model` work; service active, ready, wake word ready.
  Next: parakeet (ort).
- 2026-12-14 (15): parakeet 8f1d0b8. Gates: cargo fmt --check, clippy -D
  warnings, cargo test (98), full pytest, ruff check + format --check,
  parakeet parity (CPU, in suite) + 194-clip CUDA/CPU comparison, build
  ok, binary 97,876,216 bytes. Smoke: service loads on cuda (load 6.0 s
  under start-up contention, earlier runs 2.0-7.2 s), warm-up 2.4 s,
  ready, wake word ready. Next: transcriber.py (whisper-rs) per the plan.
- 2026-12-14 (16): parakeet engine gate (missed in session 15), GPU 1
  idle, utils/bench_parakeet_port.py, 2 fresh-process runs each: 320
  LibriSpeech clips WER 2.363 % native = 2.363 % onnx-asr (hyps identical
  320/320). Live-shape p50 ms native vs ref, run 1 / run 2: 2 s 14.6/15.4
  vs 15.8/15.5; 5 s 22.9/21.8 vs 24.7/22.3; 10 s 30.7/30.0 vs 32.2/30.5;
  20 s 55.3/54.9 vs 57.7/58.3. Gate passes (WER equal, p50 not higher).
- 2026-12-14 (17): parakeet_cpp aa6796c. Gates: fmt, clippy, cargo test (100),
  full pytest incl. tests/test_parakeet_cpp_parity.py (live Vulkan in a
  child process), ruff, build ok. Smoke: service ready on cuda, wake word
  ready (the service uses the CUDA engine; Vulkan path exercised by the
  parity test and bench, not by the service).
- 2026-12-14 (18): model_holder 3fdab3f. Gates: fmt, clippy, cargo test (102),
  full pytest, ruff, build ok. Smoke: service ready on cuda, wake word
  ready (the service runs with model_idle_unload_s = 0, so the unload path
  was checked in the CUDA script above, not in the service). Next: batch.
- 2026-12-14 (19): batch aab789c. Gates: fmt, clippy, cargo test (106), full
  pytest, ruff, build ok. Smoke: service ready on cuda, wake word ready
  (the service runs engine "parakeet", so the batch flow was exercised by
  the live script, not the service). Next: worker.
- 2026-12-14 (20): worker part 1 ceaaed7. Gates: fmt, clippy, cargo test
  (109), full pytest, ruff, build ok. Smoke: service ready on cuda, wake
  word ready; no spoken dictation through the service (routing runs on
  every finalized utterance; covered by the parity and screen tests).
  Next: worker part 2 (capture manager + session loop), then engine
  selection/loading, then the command loop.
- 2026-12-14 (21): worker part 2 c1c9cc6. Gates: fmt, clippy, cargo test
  (114), full pytest, ruff, build ok. Smoke: service ready on cuda,
  persistent capture pre-opened (native capture manager on the real mic),
  wake word ready. Next: worker part 3 (engine selection/loading).
- 2026-12-14 (22): worker part 3 c73720e. Gates: fmt, clippy, cargo test
  (117), full pytest, ruff, build ok. Smoke: service log shows the
  Rust-made "using GPU 0: ...", "loading parakeet model ..." and ready
  lines; persistent capture pre-opened; wake word ready. Next: worker
  part 4 (command loop, run(), exit_worker).
- 2026-12-14 (23): worker part 4 3456759. worker.py done; step 5 complete.
  Gates: fmt, clippy, cargo test (119), full pytest, ruff, build ok.
  Smoke: binary worker driven over stdin (above); service ready on cuda,
  capture pre-opened, wake word ready. Next: step 6 (transform.py) per
  the harness order.
- 2026-12-14 (24): transform part 1 71d1931. Gates: fmt, clippy, cargo test
  (123), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready. Next: transform part 2 (context
  capture: wl-paste, grim screenshot, capture_context).
- 2026-12-14 (25): transform part 2 0b076a6. Gates: fmt, clippy, cargo test
  (126), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready. Next: transform part 3 (backends:
  OpenAI-compatible and Anthropic request bodies, streaming, key
  resolution, make_backend).
- 2026-12-14 (26): transform part 3 c4b17e7. Gates: fmt, clippy, cargo test
  (127), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready. Next: transform part 4 (backend
  request bodies and reply/stream parsing, resolve_api_key, make_backend).
- 2026-12-14 (27): transform part 4 578ca95. Gates: fmt, clippy, cargo test
  (129), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready. Next: transform part 5
  (Transformer: profile resolution, history, transform/transform_stream).
- 2026-12-14 (28): transform part 5 9364aca. Gates: fmt, clippy, cargo test
  (130), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready. Next: transform part 6
  (TransformCoordinator: submit/poll/stream apply/cancel/drain).
- 2026-12-14 (29): transform part 6 99804b0. Step 6 (transform) done.
  Gates: fmt, clippy, cargo test (132), full pytest, ruff, build ok.
  Smoke: service ready on cuda, capture pre-opened, wake word ready.
  Next: step 7 (tray, menu, OSD, settings window, dialog; drop PyO3 and
  Python).
- 2026-12-14 (30): wordfix_recent a200b0f. Gates: fmt, clippy, cargo test
  (134), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready. Before the final phase the
  remaining non-GUI modules are single_instance, ipc, lexicon_live and
  addon_setup (transcriber is step 8). Next: single_instance.
- 2026-12-14 (31): single_instance 77a0239. Gates: fmt, clippy, cargo test
  (135), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready; second tray refused. Next: ipc.
- 2026-12-14 (32): ipc bc18365. Gates: fmt, clippy, cargo test (138), full
  pytest, ruff, build ok. Smoke: service ready on cuda, capture
  pre-opened, wake word ready, no traceback. Next: lexicon_live.
- 2026-12-14 (33): lexicon_live 4876b04. Gates: fmt, clippy, cargo test
  (140), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready, no traceback. Next: addon_setup.
- 2026-12-14 (34): addon_setup 2394cb3. Gates: fmt, clippy, cargo test
  (141), full pytest, ruff, build ok. Smoke: service ready on cuda,
  capture pre-opened, wake word ready, no traceback. All non-GUI modules
  outside step 8 are now Rust-backed. Next: step 7 (GUI).
- 2026-12-14 (35): step 7 toolkit question filed for the owner on the
  wl-dictate board (t_214af9c8, waiting). Meanwhile: egui/slint spike
  numbers, then the Rust worker binary (same stdin/stdout protocol).
- 2026-12-14 (36): step 7 spike (one tab + word-fix dialog, release).
  egui 0.38: 20.6 MB, first frame 278 ms, RSS 171 MB. slint 1.19:
  23.3 MB, 240 ms, RSS 137 MB, real dialog windows. Numbers on
  t_214af9c8. Blocked on the owner's toolkit pick.
- 2026-12-14 (37): config paths/load/save 43e18c8. Owner disabled
  wl-dictate.service and asked to continue; smoke tests now drive the
  worker directly (utils/worker_smoke.py). Gates: fmt, clippy, cargo test
  (143), full pytest, ruff, build ok. Next: the wl-dictate binary crate
  (CLI + Rust worker), toolkit pick still open (t_214af9c8).
- 2026-12-14 (38): rust/wl-dictate CLI fe33bbb (all flags except --worker
  and the tray). Gates: fmt, clippy, cargo test (144), full pytest incl.
  37 CLI parity cases, ruff ok. Next: the Rust worker (--worker).
- 2026-12-14 (39): Parakeet model resolution 33abfad (Rust HF cache
  client). Gates: fmt, clippy, cargo test (148), full pytest, ruff, build,
  smoke ok. Next: Rust worker boot (engine load, ready, quit).
- 2026-12-14 (40): Parakeet transcribe logic b9dce0a. Gates: fmt, clippy,
  cargo test (150), pytest 1978 passed, ruff, build, smoke ok. Next: Rust
  worker boot (engine load, ready, quit).
- 2026-12-14 (41): Rust worker boot bc35343. Gates: fmt, clippy, cargo test
  (152), pytest 1981 passed, ruff ok. Next: the live session in Rust
  (wldictate-core::worker::session Live impl: VAD gate, streaming engine,
  emitter), then batch, hands-free, idle unload.
- 2026-12-14 (42): Rust live session 6fb7714. Gates: fmt, clippy, cargo test
  (157), pytest 1981 passed, ruff ok. Next: parakeet-batch sessions, then
  hands-free (wake word + stop phrase), idle unload, contextual transforms.
- 2026-12-14 (43): Rust batch session a8066ec. Gates: fmt, clippy, cargo test
  (158), pytest 1981 passed, ruff ok. Next: hands-free (wake word + stop
  phrase), idle unload, contextual transforms.
- 2026-12-14 (44): Rust hands-free 0fec842. Next: idle unload, contextual
  transforms, Whisper gate, tray, settings window.
- 2026-12-14 (45): Rust contextual transforms + idle unload. Gates: fmt,
  clippy, cargo test (workspace), e2e vs Python (utils/live_session_e2e.py
  --stub, utils/idle_unload_e2e.py). Next: Whisper gate, tray, settings window.
- 2026-12-14 (45): Whisper via whisper.cpp built and wired (Model::Whisper,
  load_whisper) but the gate failed for small.en (WER 4.549 -> 4.780), so it
  stays opt-in (WLD_WHISPER_CPP=1). Stopped per step 8; numbers in
  docs/rust-whisper-gate.md. Next: owner decision (default to turbo/large-v3
  where cpp wins, or tune small.en), then add-on hosting.
- 2026-12-14 (45): Rust tray (rp-tray). Not verified: real click on menu items, tray on non-Hyprland, drag of the pill. Next: settings window, switch service to the Rust binary.
- 2026-12-14 (45): settings window + word-fix dialog in slint (branch
  rp-settings). CLI contract: `wl-dictate --settings` edits/saves
  config.json itself and exits 0; prints one JSON line per save
  `{"event":"saved","changed":[paths],"restart":bool}` on stdout (restart =
  a non-live path changed: the tray should restart the worker).
  `wl-dictate --wordfix-dialog [WORD...]` (recent words, newest first; the
  first is prefilled) saves `word_fixes` itself, prints
  `{"saved":bool,"heard":..,"wanted":..}` and exits 0 (also on cancel,
  saved=false). Window title "wl-dictate Settings"/"Add word fix", app id
  `wl-dictate`. Not compared side by side with the PyQt window.
- 2026-12-14 (45): Rust release packaging (branch rp-packaging):
  `utils/build_rust.sh`, `utils/install_rust.sh`,
  `systemd/wl-dictate-rust.service` (repo copy only; `wl-dictate.service`
  and the installed unit untouched), README "Rust build (preview)".
  Measured (16 cores): clean release build 534 s with a venv capi, 407 s
  with a fresh target dir and the downloaded capi (second run, shared
  registry); wheel download 240 MB in ~14 s, sha256 checked. dist/wl-dictate
  = 42,406,272 B (40.4 MiB); embedded ORT 34.8 MB + models/VAD ~1.9 MB, so
  Rust code is ~5.7 MB. Two builds from different target dirs and ORT
  sources (venv vs downloaded wheel) give the same sha256 (30a6037a...), no
  build path in the binary. Guards pass: size cap, no leaked path, no
  dynamic ORT/Qt/Python, `--help`, `--check-models --json`, `--devices`.
  Install script verified with PREFIX=scratch dir. Profile already has
  opt-level s, lto, codegen-units 1, strip. Tried `panic = "abort"`:
  41,961,976 B (-444 KB, -1.0%), no speed measured; not adopted (a thread
  panic would abort the process, a behaviour change, for 1%). Profile
  unchanged, so no test rerun. Not verified: systemd unit under a real
  user manager (only `systemd-analyze verify`, which just flagged the
  binary missing), cold start / RSS of the packaged binary.
- 2026-12-14 (45): final-phase measurement harness (plan step 7.4),
  `utils/measure_port.py` (+ `measure_worker.py`, `measure_report.py`);
  `live_session_e2e.py` now timestamps events. Raw numbers:
  `docs/rust-port-measure.json`. Binary: this branch's `wl-dictate`
  (`cargo build --release -p wl-dictate`, 42,414,472 bytes), commit
  bdb219e + harness. RTX 3090 x2, shared machine.

  Commands (all from the worktree):
  `python3 utils/measure_port.py --rust $TARGET/release/wl-dictate --wait-gpu 2400`
  (size, cli x7, worker 1 warm-up + 3 boots, decode, e2e) and
  `... --only e2e --e2e-runs 5` (interleaved rounds);
  `python3 utils/measure_report.py docs/rust-port-measure.json`.

  | | Python source | Python PyInstaller | Rust |
  |---|---|---|---|
  | Binary (MiB) | n/a | 93.5 | 40.4 |
  | Install: code / venv (MiB) | 2.2 / 1065 | (in binary) | (in binary) |
  | --help median (s) | 0.052 | 1.479 | 0.002 |
  | --check-models --json median (s) | 0.135 | 2.464 | 0.053 |
  | Worker ready median (s) | 7.465 | 9.363 | 8.76 |
  | Worker RSS at ready (MiB) | 1429.8 | 1429.1 | 1351.5 |
  | Worker idle CPU 10 s (%) | 0.1 | 0.2 | 0.1 |
  | E2E speech end to last commit, median (s) | 0.84 | 0.84 | 0.84 |
  | E2E stop to stopped, median (s) | 0.03 | 0.04 | 0.04 |

  | Decode (GPU 1) | ref (onnx-asr, Python) | native (Rust engine) |
  |---|---|---|
  | 2 s window p50 / p95 (ms) | 32.2 / 51.0 | 28.3 / 45.7 |
  | 5 s window p50 / p95 (ms) | 65.9 / 99.6 | 44.8 / 82.7 |
  | 10 s window p50 / p95 (ms) | 107.1 / 132.8 | 69.2 / 112.5 |
  | 20 s window p50 / p95 (ms) | 184.0 / 221.9 | 123.4 / 180.1 |
  | per-clip p50 / p95 (ms), 320 clips | 162.7 / 336.0 | 169.0 / 337.8 |
  | WER | 2.363 % | 2.363 % |

  How to read it:
  - Python source = `.venv/bin/python wl_dictate.py`; PyInstaller =
    `dist/wl-dictate` (v1.8.0 build in the main checkout); Rust = this
    binary. Decode "ref" is the pre-port onnx-asr Python
    (`tests/py_reference`), "native" is the Rust engine crate the binary
    links, run through PyO3 by `utils/bench_parakeet_port.py` (1 fresh
    process each, GPU 1). The binary has no file-decode CLI, so the decode
    row is the engine, not the binary. Both Python worker rows already
    decode in Rust (PyO3), which is why worker RSS, ready time and e2e are
    close for all three.
  - Worker: temp `XDG_CONFIG_HOME` config (parakeet, wake word off,
    persistent capture off), `CUDA_VISIBLE_DEVICES=1`; ready = first
    `{"ev":"ready"}` after spawn, median of 3 boots after one discarded
    boot; RSS = VmRSS summed over the process tree 2 s after ready; idle
    CPU = utime+stime delta over the next 10 s. Per-boot ready times
    (s): Python source 7.5/5.7/8.3, PyInstaller 11.7/7.7/9.4, Rust
    8.0/8.8/9.0. Ready time is dominated by model load + CUDA warm-up, so
    Rust is not faster here (7.5 vs 8.8 s median; spread is larger than the
    gap).
  - E2E: 20 s of `tests/fixtures/replay/correcting_trim.npz` played in
    real time into a PipeWire null sink, `WL_DICTATE_EMIT=stdout`;
    speech end = last 20 ms frame with RMS >= 200 (18.18 s), commit time
    from the worker's stdout `commit` event. Last commit arrives 0.84 s
    after speech end for all three (5 rounds each, interleaved; one
    PyInstaller round 0.87 s, one Python-source round 0.90 s). The
    figure is mostly the live session's endpoint wait, not decode.
    pacat buffering adds ~0.1 s of uncertainty.
  - Context: 1-min load average 8-19 (other agents building/benchmarking
    on the box). CLI timings come from the second full
    run (1-min load 10.8 at start); the first attempt under load 46 gave
    `--help` 15 s for the PyInstaller binary and was discarded as
    uncontrolled. GPU 1 was idle (0-1 %, 22 MiB, 3 samples) at the start
    of the full run and at the e2e start; it was busy again (other jobs)
    when sampled after the full run (`gpu_after`), so decode p95 and the
    WER-run timings could have seen contention late in the run. WER is
    unaffected.
  - Findings: Rust binary is 40.4 MiB (plan estimate 20-35 MB, missed);
    CLI start 2 ms / 53 ms vs 1.48 s / 2.46 s for the PyInstaller binary
    and 52 ms / 135 ms for Python source; worker RSS 1352 vs 1430 MiB;
    idle CPU 0.1 % for all; WER 2.363 % identical.
  - Not verified: tray RSS and toggle latency (tray not ported; the
    `--tray CMD` hook in `measure_worker.tray_bench` exists but is
    untested); idle CPU/RSS with `persistent_capture` on (benchmark config
    turns it off); Whisper engine; AMD/Vulkan decode; a decode run through
    the binary itself (needs a file-decode entry point).
- 2026-12-14 (rp-tray2): tray hardening.
  - Split under the 300-SLOC gate, no behaviour change: `core.rs` 513 -> 263
    (tests in `core/tests.rs`), `menu.rs` 360 -> 211 (`menu/tests.rs`),
    `app.rs` 322 -> 210 (`app/control.rs` holds perform/send/prewarm/
    ensure_worker/start_dictation). Largest tray file now 263 SLOC.
  - Bug fixed (`spawn.rs`, `msg.rs`, `app.rs`): the tray inherited the
    helper windows' stdout and only reloaded the config when the window
    closed. Python applies each save at once (`saved` signal), so a worker
    restart that a Settings save needs waited for the window to close. The
    tray now reads the helper's stdout, echoes it, and on
    `{"event":"saved",..}` (`--settings`) or `{"saved":true,..}`
    (`--wordfix-dialog`) reloads the config at once (`Msg::ChildSaved`); the
    reload on exit stays. Unit-tested line parser (`is_saved_line`, 2 tests).
  - Live e2e, `utils/tray_menu_e2e.py` (35 checks, 35 PASS in the last run):
    Rust tray beside the running Python service (left untouched, still
    `active`), temp XDG config/state, a temp runtime dir that symlinks the
    session sockets (D-Bus, Wayland, Hyprland, PipeWire) but has its own
    lock/toggle socket, `WL_DICTATE_EMIT=stdout`, `WL_DICTATE_NO_HYPR_SETUP=1`,
    shim `systemctl`/`xdg-open`/`paplay` first in PATH (Restart/Reload/Open Log
    are recorded, never executed). Item found on the StatusNotifierWatcher by
    PID, layout via GetLayout, every item triggered with dbusmenu
    `Event(id,"clicked",<s "">,0)`:
    | item | verified effect |
    |---|---|
    | Start/Stop Dictation | worker.log `dictation started (standard)`, `listening`, then `stopped`; label flips |
    | Start/Stop Contextual | same with `(contextual)` |
    | Wake Word on/off | `hands_free.wake_word` true/false only; worker kept; log `wake word on`, `wake word ready`, `wake word off` |
    | Engine Parakeet batch / Parakeet | only `engine` changed; worker restarted |
    | Typing Append only / Live correcting | only `typing.mode`; restarted |
    | Unload After 5 minutes / Never | only `model_idle_unload_s`; restarted |
    | Show dictating pill, Start/stop sounds | only `ui.osd` / `ui.sound_cues`; NOT restarted (live paths) |
    | Keep microphone open, Type while I talk | only `audio.persistent_capture` / `streaming.enabled`; restarted |
    | Input Device row | `input_device` + `input_device_name` set; worker kept |
    | Settings… | child `--settings`, window `wl-dictate Settings` in `hyprctl clients`, closed; config edited on disk while open is reloaded on close (worker restarted, menu radio follows); reopens |
    | Add word fix… | child `--wordfix-dialog` (empty word, no recent), window `Add word fix`, closed, helper prints `{"saved":false,..}` |
    | Open Log | `xdg-open <state>/worker.log` |
    | Restart wl-dictate, Reload Devices | `systemctl --user restart wl-dictate.service` (Python's `reload_action` also calls `restart_service`) |
    | Quit | exit 0, worker gone, socket removed |
    Restart expectations are Python's `needs_worker_restart` (LIVE_PATHS from
    `wldictate/settings_schema.py`: wake_word, input_device(_name), lexicon,
    ui.idle_stop_s/osd/osd_x/osd_y/sound_cues, word_fixes).
  - RSS after the sessions above: tray 34.8-40.5 MB (two runs), worker
    1.40 GB (Parakeet loaded, `persistent_capture` toggled during the run).
  - Hyprland here evaluates `dispatch` as Lua: `hyprctl dispatch closewindow
    pid:N` is a syntax error; the e2e closes windows with
    `hl.dsp.window.close({ window = "pid:N" })` (classic form as fallback).
  - Not verified: a real save inside the Settings window (only the line
    parser is unit-tested; the e2e cannot press its buttons); word-fix
    prefill with recent words (no speech was fed); contextual commits;
    Whisper and Cloud API engine radios (config key not clicked: the
    worker would restart onto engines this run did not load); the other
    input-device rows; the pill itself (osd toggled, not screenshotted);
    Restart actually restarting a service (shimmed on purpose).
- 2026-12-14 (46): settings window / word-fix dialog parity pass (branch
  rp-settings2). Compared the PyQt window (offscreen grab of every page,
  text dump of every widget) with the slint one (grim of every page) under
  temp configs. Labels, help text, placeholders, choices and suffixes match
  (schema generated). Differences found and fixed: spin boxes had -/+
  buttons and an outside suffix (Python hides the buttons, suffix is inside
  the text, width 160; now Up/Down step); choices were 360 px (now 300);
  LLM endpoints card had an "Endpoint" label, an inline name field and
  dividers, and hid fields with no endpoint (now picker + "Add endpoint"
  on one row, name asked in a prompt like QInputDialog, no dividers, rows
  always shown); Store API key card had an "API key" label and a 400 px
  field (now full-width field + button, no label). Real bug: "Add endpoint"
  and "Store key" pressed ids never matched the handler (the buttons did
  nothing); ids reworked (button = row id + 1), tests updated. Word-fix
  dialog: focus now starts in Heard with the cursor at the end of the
  prefilled word (typed text appends there, as Python's combo does; checked
  live in both), editable-combo style recent list (button + list) replaces
  the "Recent" row, Ctrl+Enter saves. Files split: form.rs (form/edit.rs,
  form/render.rs), schema per page (utils/dump_settings_schema.py writes
  page_<key>.rs), settings.slint (rows.slint); every file <= 300 lines.
  Live (debug build, temp HOME, input only while `hyprctl activewindow` was
  our pid): word-fix recent list click, existing-rule note + prefilled
  wanted, Ctrl+Enter wrote word_fixes and printed saved=true; settings
  Up key stepped Trigger threshold 0.15 -> 0.16 and the status line showed
  1 unsaved change; Whisper-model drop-down list opened. Not verified: Ctrl+S
  while a field has focus did not save in the live run (not fixed: a
  candidate edit, matching the control character, was not built because
  the machine was overloaded); Add endpoint prompt, Store key, About Open
  buttons and Reset page not exercised live; PyQt sidebar icons, line-edit
  clear button and wheel stepping not ported; release build and the
  nice/-j3 clippy/test re-run after the last edits not done. Note for
  input tests: a top bar layer covers y<~56, so test windows go lower.

## Contextual: Anthropic backend, screenshot capture, revise/history (rp-ctx)

Harness: `utils/ctx_parity.py` runs the Python worker (`utils/py_worker_stub_url.py`,
main venv) and the Rust release binary through `utils/live_session_e2e.py`
against `utils/llm_stub.py` (now also the Anthropic Messages API: JSON and the
`message_start` .. `message_stop` SSE events, faults via `--fault KIND:WORD`),
with `hyprctl`/`wl-paste`/`grim` PATH shims (`utils/ctx_shims.py`: log argv + the
Wayland env, answer deterministically, `grim` emits a 3 MB blob) so no real screen
or clipboard is touched and no screenshot is ever written. Dummy key from env
(`sk-ant-dummy-e2e`); no real key or .env read. The Anthropic endpoint is
redirected by `WL_DICTATE_ANTHROPIC_URL` (loopback `http://` only; a Python
wrapper patches `AnthropicBackend.URL`, the Rust worker reads the variable).
Compared per run: commits, screen, errors, exit, every stub request (headers,
body, and a hash of the exact request bytes), and every shim call. A pair is
rerun when the dictated commits differ (segmentation under machine load).

Results (Python vs Rust): all IDENTICAL
- Anthropic stream and `--no-stream`, 20 s fixture: 4 requests each (prewarm
  `max_tokens: 0` + real), 6 shim calls.
- Screenshot `always` (Anthropic, stream and non-stream) and `local` (OpenAI
  stub): same hyprctl/wl-paste/grim calls (`grim -s 0.500 -g "10,20 2240x1000" -`),
  same Wayland env, same image part (base64 hash equal); Anthropic with `local`
  sends no image and never calls grim; `SHIM_GRIM_FAIL` run: no image, same text.
- Faults on Anthropic: HTTP 500 (`HttpError: HTTP 500: stub failure`), mid-stream
  error event (`HttpError: stream error: stub overloaded`), `stop_reason:
  max_tokens`; same errors, plain text kept on screen.
- Revise/history (espeak-ng in contextual mode, 8 utterances): "make that shorter"
  answered `@@REVISE@@ ...` replaces the previous output; history turns (cap 4)
  appear in later requests; "new line", "press enter", "scratch that", "undo that"
  executed without an LLM call; Anthropic stream and OpenAI non-stream.

Bug fixed (aba61ec): Rust request bodies went through serde_json (sorted keys,
compact separators), so they differed byte-wise from Python's `json.dumps`
(e.g. Anthropic image `source` key order, Content-Length). Bodies are now built in
insertion order and dumped with `pyjson` (ensure_ascii, `", "` / `": "`).

Not verified: the real `api.anthropic.com` (TLS, real key, prompt-cache hits);
real grim/Hyprland on the live screen (shims only); ASR missed some espeak
phrases ("delete that", "copy that" is a no-op on the stdout emitter), so those
were not driven end to end; Python-side `unicode`/escape cases only unit-tested.
