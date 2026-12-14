"""Controlled dictation worker.

Long-lived subprocess owned by the tray app. Loads the model once, then
starts/stops audio sessions on JSON commands from stdin and reports JSON
events on stdout (see ``wldictate.ipc``). All human-oriented text goes to
stderr or ``log`` events; stdout is exclusively the protocol channel.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from queue import Empty, Queue

from wldictate_native import (
    CaptureManagerCore,
    worker_execute_voice_command,
    worker_finish_voice_stop,
    worker_handle_final,
    worker_run_session,
    worker_session_join_timeout,
)

from . import ipc, lexicon_live
from .audio import AudioCapture
from .batch import run_batch_session
from .config import Config
from .emitter import CorrectingEmitter, make_emitter
from .handsfree import (
    STOP_KEY,
    HandsFreeController,
    PhraseSpotter,
)
from .model_holder import ManagedTranscriber
from .parakeet import ParakeetTranscriber
from .render import RenderProxy
from .streaming import StreamingSession
from .textproc import TextFormatter
from .transcriber import FasterWhisperTranscriber, Transcriber
from .transform import Transformer, TransformCoordinator, TransformUnavailable
from .vad import VadGate, make_vad

BATCH_ENGINE = "parakeet-batch"
CLOUD_ENGINE = "cloud"
PARAKEET_ENGINES = ("parakeet", BATCH_ENGINE)

_print_lock = threading.Lock()


def _emit(ev: str, *, text: str | None = None, msg: str | None = None) -> None:
    with _print_lock:
        print(ipc.format_event(ev, text=text, msg=msg), flush=True)


def _log(msg: str) -> None:
    _emit("log", msg=msg)


def _is_correcting(emitter) -> bool:
    return isinstance(getattr(emitter, "wrapped", emitter), CorrectingEmitter)


def _handle_final(
    final, emitter, formatter, coordinator, merge_all=False, stop_phrase=""
) -> str | None:
    """Route a finalized utterance: voice command, verbatim escape, or
    contextual transform (in that priority order). Returns "stop" when the
    utterance was the stop phrase (the caller ends the session).
    Rust: ``wldictate-core::worker::route``."""
    if not final:
        return None
    stop = worker_handle_final(
        final,
        emitter,
        formatter,
        coordinator,
        _is_correcting(emitter),
        merge_all,
        stop_phrase or "",
    )
    return "stop" if stop else None


def _finish_voice_stop(
    final, emitter, formatter, coordinator, phrase, merge_all
) -> bool:
    """The keyword spotter heard the stop phrase at the end of ``final``:
    erase the phrase from the screen and route whatever preceded it.
    Returns True when the phrase was erased."""
    if not final:
        return False
    return worker_finish_voice_stop(
        final,
        emitter,
        formatter,
        coordinator,
        _is_correcting(emitter),
        phrase,
        merge_all,
    )


def _execute_voice_command(action: str, emitter: CorrectingEmitter, formatter) -> None:
    """Run one LLM-free edit command. The spoken command itself is on screen
    (live-typed) as the current utterance region and is always removed."""
    worker_execute_voice_command(action, emitter, formatter)


def session_join_timeout(cfg: Config) -> float:
    """Upper bound on legitimate session-thread shutdown work (finalize,
    transform drain, typing; plus the batch decode budget for the
    parakeet-batch engine). See ``wldictate-core::worker``."""
    return worker_session_join_timeout(
        cfg.contextual.timeout_s, cfg.engine == BATCH_ENGINE
    )


def _open_capture(device: int | None) -> AudioCapture:
    capture = AudioCapture(device)
    capture.start()
    return capture


class _CaptureManager(CaptureManagerCore):
    """Owns the AudioCapture; in persistent mode the mic stream stays open
    across dictation toggles (USB bandwidth renegotiation glitches other
    devices on the controller). Rust: ``wldictate-core::worker::capture``.
    """

    def __new__(cls, persistent: bool):
        return super().__new__(cls, persistent, _open_capture)


def _run_session(
    cfg: Config,
    transcriber: Transcriber,
    captures: _CaptureManager,
    device: int | None,
    device_name: str | None,
    stop_event: threading.Event,
    mode: str = "standard",
    transformer: "Transformer | None" = None,
    spotter: PhraseSpotter | None = None,
    keep_buffer: bool = False,
) -> None:
    # Contextual mode replaces utterances in place, which REQUIRES the
    # correcting emitter; force it regardless of typing.mode.
    contextual = mode == "contextual" and transformer is not None
    typing_mode = "correcting" if contextual else cfg.typing.mode
    # RenderProxy moves all typing I/O onto a dedicated render thread with
    # latest-wins coalescing, so the session loop (VAD + decode dispatch)
    # never blocks behind keystroke delivery.
    emitter = RenderProxy(
        make_emitter(
            typing_mode,
            wtype_timeout_s=cfg.typing.wtype_timeout_s,
            wtype_delay_ms=cfg.typing.wtype_delay_ms,
            wtype_press_delay_ms=cfg.typing.wtype_press_delay_ms,
            electron_workaround=cfg.typing.electron_workaround,
            electron_classes=cfg.typing.electron_app_classes,
            backend=cfg.typing.backend,
        ),
        on_error=lambda msg: _emit("error", msg=msg),
    )
    # Fresh formatter per session: the cursor may have moved anywhere between
    # toggles, so spacing context must never leak across sessions (a stale
    # "needs a space" flag typed leading spaces into new text fields).
    formatter = TextFormatter(
        sentence_trailing_space=cfg.typing.sentence_trailing_space,
        capitalize_sentences=cfg.typing.capitalize_sentences,
        fixes=lexicon_live.fixes,
    )
    # Contextual mode uses a longer pause threshold so thinking pauses don't
    # fragment one message into separate transforms.
    min_silence_ms = cfg.vad.min_silence_ms
    if contextual and cfg.contextual.min_silence_ms > 0:
        min_silence_ms = max(min_silence_ms, cfg.contextual.min_silence_ms)
    gate = VadGate(
        make_vad(cfg.vad.backend),
        onset=cfg.vad.onset,
        offset=cfg.vad.offset,
        onset_frames=cfg.vad.onset_frames,
        min_silence_ms=min_silence_ms,
        pre_roll_ms=cfg.vad.pre_roll_ms,
        max_utterance_s=cfg.vad.max_utterance_s,
        speculative_silence_ms=cfg.vad.speculative_silence_ms,
    )
    # Final-only backends (cloud): no interim decodes, trims or audio
    # context; each would be another paid request with no gain.
    live = transcriber.live_decodes
    session = StreamingSession(
        transcriber,
        formatter,
        emitter,
        infer_interval_s=cfg.streaming.infer_interval_s,
        min_infer_interval_s=cfg.streaming.min_infer_interval_s,
        min_new_audio_s=cfg.streaming.min_new_audio_s,
        max_buffer_s=cfg.streaming.max_buffer_s,
        min_speech_s=cfg.vad.min_speech_s,
        streaming_enabled=cfg.streaming.enabled and live,
        correcting=typing_mode == "correcting",
        tail_confidence_min=cfg.streaming.tail_confidence_min,
        verify_trims=cfg.streaming.verify_trims and live,
        audio_context_s=cfg.streaming.audio_context_s if live else 0.0,
        # Contextual mode rewrites each utterance with an LLM; a held full
        # stop typed later would land outside the rewritten region.
        hold_period_s=0.0 if contextual else cfg.streaming.hold_period_s,
        on_commit=lambda text: _emit("commit", text=text),
        on_error=lambda msg: _emit("error", msg=msg),
    )
    coordinator: TransformCoordinator | None = None
    if contextual:
        coordinator = TransformCoordinator(
            transformer,
            emitter,  # RenderProxy over a CorrectingEmitter (barrier ops)
            formatter,
            timeout_s=cfg.contextual.timeout_s,
            notify_enabled=cfg.contextual.notify,
            stream_enabled=cfg.contextual.stream,
            on_error=lambda msg: _emit("error", msg=msg),
        )

    stop_stream = (
        spotter.new_stream() if spotter is not None and spotter.has(STOP_KEY) else None
    )

    def ensure_model() -> None:
        if isinstance(transcriber, ManagedTranscriber) and not transcriber.loaded:
            transcriber.ensure()

    # The loop, routing, stop flush and teardown order run in Rust
    # (wldictate-core::worker::session).
    worker_run_session(
        emit=lambda ev, **kw: _emit(ev, **kw),
        log=lambda msg: _log(msg),
        captures=captures,
        device=device,
        device_name=device_name,
        keep_buffer=keep_buffer,
        ensure_model=ensure_model,
        stop_event=stop_event,
        gate=gate,
        session=session,
        emitter=emitter,
        formatter=formatter,
        coordinator=coordinator,
        correcting=_is_correcting(emitter),
        stop_phrase=cfg.hands_free.stop_phrase or "",
        stop_stream=stop_stream,
        stop_key=STOP_KEY,
        clock=time,
    )


def _load_whisper(cfg: Config) -> FasterWhisperTranscriber:
    from .addon_setup import ensure_whisper
    from .hardware import resolve_whisper_model

    ensure_whisper(_log)  # binary: fetch the Whisper engine on first use

    whisper_model, whisper_note = resolve_whisper_model(cfg.model)
    if whisper_note:
        _log(f"transcription: {whisper_note}")
    _log(f"loading whisper model '{whisper_model}'...")
    transcriber = FasterWhisperTranscriber(
        model_name=whisper_model,
        # CTranslate2 has no Vulkan backend: "vulkan" means auto for Whisper.
        device="auto" if cfg.device == "vulkan" else cfg.device,
        compute_type=cfg.compute_type,
        # Vocabulary biases Whisper decoding in BOTH dictation modes.
        vocabulary=" ".join(cfg.contextual.vocabulary),
    )
    transcriber.load()
    return transcriber


def _pin_gpu(cfg: Config) -> None:
    """Run on the GPU chosen in Settings. Before any CUDA library loads."""
    if not cfg.gpu:
        return
    from .gpus import find, list_gpus, pin_cuda

    gpus = list_gpus()
    gpu = find(cfg.gpu, gpus)
    if gpu is None:
        _log(f"chosen GPU {cfg.gpu} not found; using automatic")
        cfg.gpu = ""
        return
    pin_cuda(gpu, gpus)
    _log(f"using {gpu.label}")


def _gpu_vendor(cfg: Config) -> str:
    from .gpus import find

    gpu = find(cfg.gpu) if cfg.gpu else None
    return gpu.vendor if gpu else ""


def _load_parakeet(cfg: Config) -> ParakeetTranscriber:
    """Parakeet on the backend for this machine (see ``parakeet_backend``):
    ONNX Runtime + CUDA, parakeet.cpp + Vulkan, or ONNX Runtime on the CPU.
    A Vulkan failure (no loader, download, no usable GPU) falls back to the
    CPU so dictation still works."""
    from .addon_setup import ensure_cuda, parakeet_backend

    backend = parakeet_backend(cfg.device, _gpu_vendor(cfg))
    if backend == "vulkan":
        try:
            return _load_parakeet_vulkan(cfg)
        except Exception as e:
            _emit("error", msg=f"Vulkan engine unavailable, using the CPU: {e}")
            from .notify import notify

            notify("Vulkan engine unavailable. Dictation uses the CPU.")
            backend = "cpu"
    if backend == "cuda":
        ensure_cuda(_log)  # binary: fetch the CUDA provider on NVIDIA machines
    _log(f"loading parakeet model '{cfg.parakeet_model}'...")
    transcriber = ParakeetTranscriber(
        cfg.parakeet_model, device="cpu" if backend == "cpu" else "cuda"
    )
    transcriber.load()
    return transcriber


def _load_parakeet_vulkan(cfg: Config) -> ParakeetTranscriber:
    from .addon_setup import ensure_vulkan
    from .parakeet_cpp import ParakeetCppTranscriber

    lib, gguf = ensure_vulkan(cfg.parakeet_model, cfg.vulkan_precision, _log)
    _log(f"loading parakeet.cpp model '{gguf.name}' (Vulkan)...")
    transcriber = ParakeetCppTranscriber(lib, gguf, pci=cfg.gpu)
    transcriber.load()
    return transcriber


def _load_cloud(cfg: Config) -> Transcriber:
    from .cloud import make_cloud_transcriber

    transcriber = make_cloud_transcriber(cfg.cloud)
    if transcriber is None:
        raise RuntimeError(
            f"no cloud API key: set ${cfg.cloud.api_key_env} or write it to"
            f" {cfg.cloud.api_key_file}"
        )
    _log(
        f"transcription: cloud ({cfg.cloud.model} at {cfg.cloud.base_url});"
        " audio of each utterance is sent to this API"
    )
    return transcriber


def _pick_engine(cfg: Config) -> str:
    """The configured engine, or "cloud" when this machine has no usable
    NVIDIA GPU (local models would run on the CPU) and a cloud key is set."""
    if cfg.engine == CLOUD_ENGINE:
        return CLOUD_ENGINE
    if not cfg.cloud.fallback or cfg.device != "auto":
        return cfg.engine  # device pinned by the user: respect it
    from .addon_setup import parakeet_backend
    from .hardware import cuda_available

    if cuda_available():
        return cfg.engine
    if (
        cfg.engine in PARAKEET_ENGINES
        and parakeet_backend(cfg.device, _gpu_vendor(cfg)) == "vulkan"
    ):
        return cfg.engine  # AMD GPU: Parakeet runs on Vulkan

    from .transform import resolve_api_key

    if resolve_api_key(cfg.cloud):
        _log("no CUDA GPU: using the cloud fallback (cloud.fallback)")
        return CLOUD_ENGINE
    _log(
        "no CUDA GPU: the local model runs on the CPU (slow). Set"
        f" ${cfg.cloud.api_key_env} or {cfg.cloud.api_key_file} for the cloud fallback"
    )
    return cfg.engine


def _load_named(cfg: Config, engine: str) -> Transcriber:
    """Load + warm one specific engine (also used for idle-unload reloads)."""
    if engine == CLOUD_ENGINE:
        transcriber = _load_cloud(cfg)
    elif engine in PARAKEET_ENGINES:
        transcriber = _load_parakeet(cfg)
    else:
        transcriber = _load_whisper(cfg)
    transcriber.warmup()
    return transcriber


def _load_engine(cfg: Config) -> tuple[Transcriber | None, str]:
    """Load + warm the configured engine. A Parakeet failure (missing
    onnx-asr, download error) falls back to Whisper so dictation still works;
    a cloud engine without a key falls back to local Parakeet."""
    engine = _pick_engine(cfg)
    if engine == CLOUD_ENGINE:
        try:
            transcriber = _load_cloud(cfg)
            return transcriber, engine
        except Exception as e:
            _emit("error", msg=f"cloud transcription unavailable, using local: {e}")
            engine = "parakeet" if cfg.engine == CLOUD_ENGINE else cfg.engine
    uses_parakeet = engine in PARAKEET_ENGINES
    t0 = time.monotonic()
    try:
        transcriber = _load_parakeet(cfg) if uses_parakeet else _load_whisper(cfg)
    except Exception as e:
        if not uses_parakeet:
            _emit("error", msg=f"model load failed: {e}")
            return None, engine
        _emit("error", msg=f"parakeet load failed, falling back to whisper: {e}")
        engine, t0 = "whisper", time.monotonic()
        try:
            transcriber = _load_whisper(cfg)
        except Exception as e2:
            _emit("error", msg=f"model load failed: {e2}")
            return None, engine
    warmup_s = transcriber.warmup()
    _log(
        f"{engine} model ready on {transcriber.device} "
        f"(load {time.monotonic() - t0 - warmup_s:.2f}s, warmup {warmup_s:.2f}s)"
    )
    return transcriber, engine


def _resolve_by_name(name: str, fallback: int | None) -> int | None:
    """Device index for ``name`` (indices drift); ``fallback`` if missing."""
    from .audio import resolve_device

    try:
        return resolve_device(name)
    except ValueError:
        _log(f"device {name!r} not found by name; using index {fallback}")
        return fallback


def run() -> int:
    cfg = Config.load()
    for warning in cfg.warnings:
        _log(f"config: {warning}")
    _pin_gpu(cfg)

    # Pick a contextual profile this machine can actually run (a laptop can't
    # serve the 9B local model): downgrade to a smaller local model or a cloud
    # profile before the first transform, so it fails loudly here, not silently
    # on connect.
    from .hardware import autoselect_profile

    if cfg.contextual.enabled:
        for note in autoselect_profile(cfg.contextual):
            _log(f"contextual: {note}")

    # Resolve model="auto" to a concrete Whisper model for THIS machine's GPU/
    # CPU (large-v3 on a big GPU, base.en on a CPU laptop); so one config is
    # portable across machines.
    loaded, engine = _load_engine(cfg)
    if loaded is None:
        return 1
    if engine != CLOUD_ENGINE:
        cfg.engine = engine  # in-memory only: reflects a whisper fallback
    transcriber = ManagedTranscriber(
        lambda: _load_named(cfg, engine),
        # Nothing to free for a remote backend.
        idle_unload_s=0.0 if engine == CLOUD_ENGINE else cfg.model_idle_unload_s,
        live_decodes=loaded.live_decodes,
        log=_log,
    )
    transcriber.adopt(loaded)
    _emit("ready")

    captures = _CaptureManager(persistent=cfg.audio.persistent_capture)
    # Last device the tray asked for (the wake listener listens on it).
    mic = {"device": cfg.input_device, "name": cfg.input_device_name}
    if cfg.input_device_name:
        mic["device"] = _resolve_by_name(cfg.input_device_name, cfg.input_device)
    if cfg.audio.persistent_capture:
        # Pre-open the mic now: the one-time USB isochronous bandwidth
        # negotiation happens at boot, not mid-playback on the first toggle.
        try:
            captures.acquire(mic["device"], mic["name"])
            _log("persistent capture pre-opened")
        except Exception as e:
            _log(f"capture pre-open failed (will retry on start): {e}")
    handsfree = HandsFreeController(
        cfg.hands_free,
        lambda: captures.acquire(mic["device"], mic["name"]),
        on_wake=lambda: _emit("wake"),
        log=_log,
        error=lambda msg: _emit("error", msg=msg),
    )

    commands: Queue[ipc.Command | None] = Queue()

    def _reader() -> None:
        try:
            for line in sys.stdin:
                cmd = ipc.parse_command(line)
                if cmd is not None:
                    commands.put(cmd)
                elif line.strip():
                    _log(f"ignoring malformed command: {line.strip()!r}")
        except Exception:
            pass
        finally:
            commands.put(None)  # EOF: parent died -> shut down

    threading.Thread(target=_reader, daemon=True, name="stdin-reader").start()

    stop_event = threading.Event()
    session_thread: threading.Thread | None = None

    def _session_running() -> bool:
        return session_thread is not None and session_thread.is_alive()

    def _stop_session() -> None:
        nonlocal session_thread
        if session_thread is None:
            return
        stop_event.set()
        session_thread.join(timeout=session_join_timeout(cfg))
        if session_thread.is_alive():
            _emit("error", msg="session thread did not stop in time")
        session_thread = None
        transcriber.touch()  # idle time counts from the end of dictation

    while True:
        if not _session_running():
            # Between sessions (also after a voice stop ended one by itself).
            transcriber.maybe_unload()
            handsfree.idle_tick()
        try:
            command = commands.get(timeout=0.2)
        except Empty:
            continue
        if command is None or command.cmd == "quit":
            break
        if command.cmd == "stop":
            _stop_session()
        elif command.cmd in ("wake_on", "wake_off"):
            handsfree.set_enabled(command.cmd == "wake_on")
        elif command.cmd == "start":
            if _session_running():
                _log("start ignored: session already active")
                continue
            transformer: Transformer | None = None
            if command.mode == "contextual" and not cfg.contextual.enabled:
                _emit(
                    "error", msg="contextual dictation is disabled (contextual.enabled)"
                )
                continue
            if command.mode == "contextual" and cfg.engine == BATCH_ENGINE:
                _emit(
                    "error",
                    msg=f'contextual dictation is unavailable with engine "{BATCH_ENGINE}"',
                )
                continue
            if command.mode == "contextual":
                try:
                    transformer = Transformer(cfg.contextual)
                except TransformUnavailable as e:
                    _emit("error", msg=f"contextual dictation unavailable: {e}")
                    try:
                        from .notify import notify

                        notify(f"Contextual dictation unavailable: {e}")
                    except Exception:
                        pass
                    continue  # standard mode is unaffected; session not started
            # Re-resolve by name at start time: indices drift.
            device = command.device
            if command.device_name:
                device = _resolve_by_name(command.device_name, device)
            mic["device"], mic["name"] = device, command.device_name
            woke = handsfree.pause()  # the session owns the mic now
            _stop_session()  # reap a session that ended by voice stop
            stop_event.clear()
            if cfg.engine == BATCH_ENGINE:
                target, args = (
                    run_batch_session,
                    (
                        cfg,
                        transcriber,
                        captures,
                        device,
                        command.device_name,
                        stop_event,
                        _emit,
                    ),
                )
            else:
                target, args = (
                    _run_session,
                    (
                        cfg,
                        transcriber,
                        captures,
                        device,
                        command.device_name,
                        stop_event,
                        command.mode,
                        transformer,
                        handsfree.session_spotter(),
                        woke,
                    ),
                )
            session_thread = threading.Thread(
                target=target, args=args, daemon=True, name="audio-session"
            )
            session_thread.start()

    handsfree.pause()
    _stop_session()
    captures.shutdown()
    _log("worker exiting")
    return 0


def exit_worker(code: int) -> None:
    """Leave the process. After parakeet.cpp + Vulkan was loaded, skip the
    C++ static teardown: ggml's Vulkan cleanup segfaults at exit."""
    from . import parakeet_cpp

    if parakeet_cpp.LOADED:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    sys.exit(code)


if __name__ == "__main__":
    exit_worker(run())
