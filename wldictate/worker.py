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

from wldictate_native import PARAKEET_ENGINES as _PARAKEET_ENGINES
from wldictate_native import (
    BATCH_ENGINE,
    CLOUD_ENGINE,  # noqa: F401 - re-exported
    worker_load_cloud,
    worker_load_engine,
    worker_load_named,
    worker_load_parakeet,
    worker_pick_engine,
    worker_pin_message,
    worker_resolve_by_name,
    worker_run,
    worker_whisper_plan,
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

PARAKEET_ENGINES = tuple(_PARAKEET_ENGINES)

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
    device, messages = worker_whisper_plan(
        cfg.device, whisper_model, whisper_note or ""
    )
    for msg in messages:
        _log(msg)
    transcriber = FasterWhisperTranscriber(
        model_name=whisper_model,
        device=device,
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
        _log(worker_pin_message(None, cfg.gpu))
        cfg.gpu = ""
        return
    pin_cuda(gpu, gpus)
    _log(worker_pin_message(gpu.label, cfg.gpu))


def _gpu_vendor(cfg: Config) -> str:
    from .gpus import find

    gpu = find(cfg.gpu) if cfg.gpu else None
    return gpu.vendor if gpu else ""


def _engine_settings(cfg: Config) -> dict:
    return {
        "engine": cfg.engine,
        "device": cfg.device,
        "cloud_fallback": cfg.cloud.fallback,
        "api_key_env": cfg.cloud.api_key_env,
        "api_key_file": cfg.cloud.api_key_file,
    }


def _notify(msg: str) -> None:
    from .notify import notify

    notify(msg)


def _parakeet_backend(cfg: Config) -> str:
    from .addon_setup import parakeet_backend

    return parakeet_backend(cfg.device, _gpu_vendor(cfg))


def _cuda_available() -> bool:
    from .hardware import cuda_available

    return cuda_available()


def _has_cloud_key(cfg: Config) -> bool:
    from .transform import resolve_api_key

    return bool(resolve_api_key(cfg.cloud))


def _loaders(cfg: Config) -> dict:
    """The callables the Rust selection/loading flow drives
    (``wldictate-core::worker::engine``). Module globals are looked up at
    call time, so tests can replace the loaders."""
    return {
        "emit": lambda ev, **kw: _emit(ev, **kw),
        "log": lambda msg: _log(msg),
        "notify": _notify,
        "clock": time.monotonic,
        "cuda_available": _cuda_available,
        "parakeet_backend": lambda: _parakeet_backend(cfg),
        "cloud_key": lambda: _has_cloud_key(cfg),
        "load_cloud": lambda: _load_cloud(cfg),
        "load_parakeet": lambda: _load_parakeet(cfg),
        "load_whisper": lambda: _load_whisper(cfg),
    }


def _load_parakeet(cfg: Config) -> ParakeetTranscriber:
    """Parakeet on the backend for this machine (see ``parakeet_backend``):
    ONNX Runtime + CUDA, parakeet.cpp + Vulkan, or ONNX Runtime on the CPU.
    A Vulkan failure (no loader, download, no usable GPU) falls back to the
    CPU so dictation still works."""

    def ensure_cuda() -> None:
        from .addon_setup import ensure_cuda

        ensure_cuda(_log)  # binary: fetch the CUDA provider on NVIDIA machines

    def load_onnx(device: str) -> ParakeetTranscriber:
        transcriber = ParakeetTranscriber(cfg.parakeet_model, device=device)
        transcriber.load()
        return transcriber

    fns = _loaders(cfg)
    fns.update(
        load_vulkan=lambda: _load_parakeet_vulkan(cfg),
        ensure_cuda=ensure_cuda,
        load_onnx=load_onnx,
    )
    return worker_load_parakeet(cfg.parakeet_model, fns)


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

    fns = _loaders(cfg)
    fns["make_cloud"] = lambda: make_cloud_transcriber(cfg.cloud)
    return worker_load_cloud(
        _engine_settings(cfg), cfg.cloud.model, cfg.cloud.base_url, fns
    )


def _pick_engine(cfg: Config) -> str:
    """The configured engine, or "cloud" when this machine has no usable
    NVIDIA GPU (local models would run on the CPU) and a cloud key is set."""
    return worker_pick_engine(_engine_settings(cfg), _loaders(cfg))


def _load_named(cfg: Config, engine: str) -> Transcriber:
    """Load + warm one specific engine (also used for idle-unload reloads)."""
    return worker_load_named(engine, _loaders(cfg))


def _load_engine(cfg: Config) -> tuple[Transcriber | None, str]:
    """Load + warm the configured engine. A Parakeet failure (missing
    onnx-asr, download error) falls back to Whisper so dictation still works;
    a cloud engine without a key falls back to local Parakeet."""
    return worker_load_engine(_engine_settings(cfg), _loaders(cfg))


def _resolve_by_name(name: str, fallback: int | None) -> int | None:
    """Device index for ``name`` (indices drift); ``fallback`` if missing."""
    from .audio import resolve_device

    fns = {"log": lambda msg: _log(msg), "resolve": lambda: resolve_device(name)}
    return worker_resolve_by_name(name, fallback, fns)


class _Run:
    """The worker's objects for one ``run()``: the callables the Rust
    startup/command loop drives (``wldictate-core::worker::run``)."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.loaded: Transcriber | None = None
        self.transcriber: ManagedTranscriber | None = None
        self.captures: _CaptureManager | None = None
        # Last device the tray asked for (the wake listener listens on it).
        self.mic = {"device": cfg.input_device, "name": cfg.input_device_name}
        self.handsfree: HandsFreeController | None = None
        self.commands: Queue[ipc.Command | None] = Queue()
        self.stop_event = threading.Event()
        self.session_thread: threading.Thread | None = None

    # ── startup ──────────────────────────────────────────────────────────

    def autoselect_profile(self) -> list[str]:
        from .hardware import autoselect_profile

        return list(autoselect_profile(self.cfg.contextual))

    def load_engine(self) -> str | None:
        self.loaded, engine = _load_engine(self.cfg)
        return None if self.loaded is None else engine

    def set_engine(self, engine: str) -> None:
        self.cfg.engine = engine

    def manage_model(self, engine: str, idle_unload: bool) -> None:
        loaded = self.loaded
        assert loaded is not None
        self.transcriber = ManagedTranscriber(
            lambda: _load_named(self.cfg, engine),
            idle_unload_s=self.cfg.model_idle_unload_s if idle_unload else 0.0,
            live_decodes=loaded.live_decodes,
            log=_log,
        )
        self.transcriber.adopt(loaded)

    def resolve_mic(self) -> None:
        self.captures = _CaptureManager(persistent=self.cfg.audio.persistent_capture)
        if self.cfg.input_device_name:
            self.mic["device"] = _resolve_by_name(
                self.cfg.input_device_name, self.cfg.input_device
            )

    def preopen(self) -> bool:
        if not self.cfg.audio.persistent_capture:
            return False
        self.captures.acquire(self.mic["device"], self.mic["name"])
        return True

    def start_inputs(self) -> None:
        self.handsfree = HandsFreeController(
            self.cfg.hands_free,
            lambda: self.captures.acquire(self.mic["device"], self.mic["name"]),
            on_wake=lambda: _emit("wake"),
            log=_log,
            error=lambda msg: _emit("error", msg=msg),
        )
        threading.Thread(target=self._reader, daemon=True, name="stdin-reader").start()

    def _reader(self) -> None:
        try:
            for line in sys.stdin:
                cmd = ipc.parse_command(line)
                if cmd is not None:
                    self.commands.put(cmd)
                elif line.strip():
                    _log(f"ignoring malformed command: {line.strip()!r}")
        except Exception:
            pass
        finally:
            self.commands.put(None)  # EOF: parent died -> shut down

    # ── command loop ─────────────────────────────────────────────────────

    def next(self, timeout: float) -> tuple:
        try:
            command = self.commands.get(timeout=timeout)
        except Empty:
            return ("empty",)
        if command is None or command.cmd == "quit":
            return ("quit",)
        if command.cmd == "stop":
            return ("stop",)
        if command.cmd in ("wake_on", "wake_off"):
            return ("wake", command.cmd == "wake_on")
        if command.cmd == "start":
            return ("start", command.mode, command.device, command.device_name)
        return ("other",)

    def session_running(self) -> bool:
        return self.session_thread is not None and self.session_thread.is_alive()

    def idle(self) -> None:
        assert self.transcriber is not None and self.handsfree is not None
        self.transcriber.maybe_unload()
        self.handsfree.idle_tick()

    def stop_and_join(self, timeout: float) -> bool:
        assert self.session_thread is not None
        self.stop_event.set()
        self.session_thread.join(timeout=timeout)
        return self.session_thread.is_alive()

    def reap(self) -> None:
        assert self.transcriber is not None
        self.session_thread = None
        self.transcriber.touch()  # idle time counts from the end of dictation

    def set_mic(self, device, name) -> None:
        self.mic["device"], self.mic["name"] = device, name

    def start(self, batch, device, device_name, mode, transformer, woke) -> None:
        self.stop_event.clear()
        if batch:
            target, args = (
                run_batch_session,
                (
                    self.cfg,
                    self.transcriber,
                    self.captures,
                    device,
                    device_name,
                    self.stop_event,
                    _emit,
                ),
            )
        else:
            assert self.handsfree is not None
            target, args = (
                _run_session,
                (
                    self.cfg,
                    self.transcriber,
                    self.captures,
                    device,
                    device_name,
                    self.stop_event,
                    mode,
                    transformer,
                    self.handsfree.session_spotter(),
                    woke,
                ),
            )
        self.session_thread = threading.Thread(
            target=target, args=args, daemon=True, name="audio-session"
        )
        self.session_thread.start()

    def fns(self) -> dict:
        cfg = self.cfg
        return {
            "log": lambda msg: _log(msg),
            "error": lambda msg: _emit("error", msg=msg),
            "notify": _notify,
            "ready": lambda: _emit("ready"),
            "config_warnings": lambda: list(cfg.warnings),
            "pin_gpu": lambda: _pin_gpu(cfg),
            "autoselect_profile": self.autoselect_profile,
            "load_engine": self.load_engine,
            "set_engine": self.set_engine,
            "manage_model": self.manage_model,
            "resolve_mic": self.resolve_mic,
            "preopen": self.preopen,
            "start_inputs": self.start_inputs,
            "loop_settings": lambda: (
                cfg.engine == BATCH_ENGINE,
                session_join_timeout(cfg),
            ),
            "next": self.next,
            "session_running": self.session_running,
            "idle": self.idle,
            "set_wake": lambda on: self.handsfree.set_enabled(on),
            "has_session": lambda: self.session_thread is not None,
            "stop_and_join": self.stop_and_join,
            "reap": self.reap,
            "make_transformer": lambda: Transformer(cfg.contextual),
            "TransformUnavailable": TransformUnavailable,
            "resolve_by_name": lambda name, fallback: _resolve_by_name(name, fallback),
            "set_mic": self.set_mic,
            "pause_wake": lambda: self.handsfree.pause(),
            "start": self.start,
            "shutdown_captures": lambda: self.captures.shutdown(),
        }


def run() -> int:
    """Startup, then start/stop sessions on tray commands until quit/EOF.
    Rust: ``wldictate-core::worker::run``."""
    cfg = Config.load()
    return worker_run(contextual_enabled=cfg.contextual.enabled, fns=_Run(cfg).fns())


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
