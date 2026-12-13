"""Text emitters: deliver committed text to the focused window.

``WtypeEmitter`` is the production device emitter (typing via wtype).
``CorrectingEmitter`` wraps a device emitter and rewrites already-typed
tentative text in place (backspace + retype) for the live self-correcting
``typing.mode = "correcting"``. Alternative sinks (stdout for debugging,
null for benchmarks) swap in without touching the streaming engine.

The correcting diff (``Regions``) and the wtype device logic are
implemented in Rust (``wldictate-core::regions``, ``wldictate-io::wtype``).
The device's side effects call back into this module (``subprocess.run``
and the clipboard/focus/vkbd hooks on ``WtypeEmitter``), looked up per
call, so they stay patchable.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import threading
from abc import ABC, abstractmethod

from wldictate_native import CLIPBOARD_RESTORE_DELAY_S as _CLIPBOARD_RESTORE_DELAY_S  # noqa: F401
from wldictate_native import MAX_BACKSPACES as _MAX_BACKSPACES
from wldictate_native import PASTE_MIN_CHARS as _PASTE_MIN_CHARS  # noqa: F401
from wldictate_native import Regions, wtype_press_key, wtype_rewrite, wtype_rewrite_bulk


class Emitter(ABC):
    @abstractmethod
    def emit(self, text: str) -> bool:
        """Deliver text; returns True on success."""

    def rewrite(self, backspaces: int, text: str) -> str | None:
        """Delete ``backspaces`` characters, then type ``text``, atomically.

        Returns the typed string, or None on failure. Default: devices that
        cannot delete just emit the text (best effort).
        """
        return text if self.emit(text) else None

    def rewrite_bulk(self, backspaces: int, text: str) -> str | None:
        """Like ``rewrite`` but for large one-shot replacements; devices may
        use a faster delivery (clipboard paste). Default: plain rewrite."""
        return self.rewrite(backspaces, text)

    def press_key(self, keysym: str) -> bool:
        """Press a named key (e.g. "Return"). Default: unsupported."""
        return False

    def set_clipboard(self, text: str) -> bool:
        """Put text on the clipboard. Default: unsupported."""
        return False

    def close(self) -> None:  # pragma: no cover - default no-op
        pass


class NullEmitter(Emitter):
    """Discards text (used when typing is disabled, e.g. benchmarks)."""

    def emit(self, text: str) -> bool:
        return True

    def rewrite(self, backspaces: int, text: str) -> str | None:
        return text


class StdoutEmitter(Emitter):
    """Prints text to stderr instead of typing (debugging/verification).

    stderr, not stdout: worker stdout is the JSON IPC channel.
    """

    def emit(self, text: str) -> bool:
        print(f"[emit] {text!r}", file=sys.stderr, flush=True)
        return True

    def rewrite(self, backspaces: int, text: str) -> str | None:
        print(f"[rewrite] -{backspaces} +{text!r}", file=sys.stderr, flush=True)
        return text


_DISPLAY_NAME = re.compile(r"wayland-[0-9]+")


def _guess_wayland_env(env: dict[str, str]) -> None:
    """Best-effort fill of WAYLAND_DISPLAY/XDG_RUNTIME_DIR from runtime dirs."""
    if env.get("WAYLAND_DISPLAY") and env.get("XDG_RUNTIME_DIR"):
        return
    candidates = []
    runtime = env.get("XDG_RUNTIME_DIR")
    if runtime:
        candidates.append(runtime)
    try:
        candidates.append(f"/run/user/{os.getuid()}")
    except Exception:
        pass
    for candidate in candidates:
        try:
            sockets = glob.glob(os.path.join(candidate, "wayland-*"))
        except OSError:
            continue
        # Only compositor sockets (`wayland-<N>`): other programs put their
        # own sockets next to them (`wayland-1-awww-daemon.sock`).
        sockets = sorted(
            s for s in sockets if _DISPLAY_NAME.fullmatch(os.path.basename(s))
        )
        if sockets:
            env["XDG_RUNTIME_DIR"] = candidate
            env["WAYLAND_DISPLAY"] = os.path.basename(sockets[0])
            return


#: TTL cache for the hyprctl subprocess fallback: never more than one spawn
#: per _FALLBACK_TTL_S even when the event-socket tracker is unavailable.
_FALLBACK_TTL_S = 2.0
_fallback_lock = threading.Lock()
_fallback_at = 0.0
_fallback_result: tuple[str, str] = ("", "")


def focused_window(env: dict[str, str]) -> tuple[str, str]:
    """(class, title) of the focused window; ("", "") if unknown/not Hyprland.

    Served from the Hyprland event-socket cache (one persistent
    subscription, zero subprocesses; see ``wldictate.hypr``); the hyprctl
    subprocess remains as a TTL-cached fallback for sessions where the
    event socket is unavailable.
    """
    from . import hypr

    tracker = hypr.get_focus_tracker(env)
    if tracker is not None and tracker.ok:
        return tracker.focused()

    global _fallback_at, _fallback_result
    import time as _time

    now = _time.monotonic()
    with _fallback_lock:
        if now - _fallback_at < _FALLBACK_TTL_S:
            return _fallback_result
    result = _focused_window_subprocess(env)
    with _fallback_lock:
        _fallback_at, _fallback_result = now, result
    return result


def _focused_window_subprocess(env: dict[str, str]) -> tuple[str, str]:
    try:
        result = subprocess.run(
            ["hyprctl", "-j", "activewindow"],
            env=env,
            timeout=1.0,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            return "", ""
        import json

        data = json.loads(result.stdout)
        cls = str(data.get("class") or data.get("initialClass") or "")
        title = str(data.get("title") or "")
        return cls, title
    except Exception:
        return "", ""


class WtypeEmitter(Emitter):
    """Types text into the focused window.

    Preferred device is a persistent in-process virtual keyboard (see
    ``wldictate.vkbd``): one Wayland connection for the worker lifetime, no
    per-rewrite process spawn, and every key at its real evdev scancode so
    scancode-sensitive apps (Chromium/Electron) accept it. The wtype
    subprocess remains as the always-available fallback (and the default
    for bare construction, so tests and non-worker callers never touch the
    live compositor).

    ``electron_workaround``/``electron_classes`` gate the clipboard-paste
    fast path for large replacements (see ``rewrite_bulk``).
    """

    def __init__(
        self,
        timeout_s: float = 10.0,
        delay_ms: int = 6,
        press_delay_ms: int = 0,
        electron_workaround: bool = True,
        electron_classes: tuple[str, ...] | list[str] = (
            "vesktop",
            "discord",
            "webcord",
            "legcord",
            "chromium",
            "chrome",
            "electron",
            "slack",
            "element",
            "signal",
        ),
        backend: str = "wtype",  # wtype | vkbd | auto (vkbd w/ fallback)
    ) -> None:
        self._timeout = timeout_s
        # Per-keystroke delay (`wtype -d`), paces bursts for slow consumers.
        self._delay_ms = max(0, int(delay_ms))
        # Settle delay before the first keystroke of each call (`wtype -s`).
        self._press_delay_ms = max(0, int(press_delay_ms))
        self._electron_workaround = electron_workaround
        self._electron_classes = tuple(c.lower() for c in electron_classes)
        self._backend = backend
        self._env = os.environ.copy()
        _guess_wayland_env(self._env)

    def _vkbd(self):
        """The shared persistent virtual keyboard, or None (unavailable /
        backend disabled). Availability is cached process-wide."""
        if self._backend not in ("auto", "vkbd"):
            return None
        from . import vkbd  # lazy: never imported on the pure-wtype path

        return vkbd.get_virtual_keyboard(self._env)

    def _vkbd_failed(self, e: Exception) -> None:
        """Runtime failure on the persistent connection: drop it so the next
        call reconnects (compositor restart) or falls back for good."""
        print(f"virtual keyboard error: {e}", file=sys.stderr)
        from . import vkbd

        vkbd.invalidate(self._env)

    def _focused_window_class(self) -> str:
        """Window class of the focused window ("" if unknown / not Hyprland)."""
        return focused_window(self._env)[0]

    def emit(self, text: str) -> bool:
        if not text:
            return True
        return self.rewrite(0, text) is not None

    def rewrite(self, backspaces: int, text: str) -> str | None:
        """Delete ``backspaces`` chars then type ``text``: the virtual
        keyboard, else ONE wtype call. Returns the typed string or None."""
        return wtype_rewrite(self, backspaces, text)

    def rewrite_bulk(self, backspaces: int, text: str) -> str | None:
        """Large replacement: clipboard + Ctrl+V in Electron/Chromium apps
        (terminals/editors keep keystroking: Ctrl+V is not paste there)."""
        return wtype_rewrite_bulk(self, backspaces, text)

    def press_key(self, keysym: str) -> bool:
        return wtype_press_key(self, keysym)

    def set_clipboard(self, text: str) -> bool:
        return self._write_clipboard(text)

    def _read_clipboard(self) -> str | None:
        try:
            result = subprocess.run(
                ["wl-paste", "--no-newline"],
                env=self._env,
                timeout=1.0,
                capture_output=True,
                text=True,
                errors="replace",
            )
            return result.stdout if result.returncode == 0 else None
        except Exception:
            return None

    def _write_clipboard(self, text: str) -> bool:
        try:
            result = subprocess.run(
                ["wl-copy"],
                input=text,
                env=self._env,
                timeout=1.0,
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception:
            return False


class CorrectingEmitter(Emitter):
    """Rewrites tentative text in place (live self-correcting mode).

    Tracks the characters typed for the current utterance and syncs the
    screen to a desired string via a minimal common-prefix diff: backspace
    the divergent suffix, retype the new one. Never backspaces past what the
    current utterance typed, so text finalized before ``begin_utterance()``
    is immutable.
    """

    def __init__(self, device: Emitter) -> None:
        self._device = device
        self._regions = Regions()

    def begin_utterance(self, carry: bool = False) -> None:
        """Advance the typing baseline; the previous utterance's region is
        kept (revisable/deletable), anything older is immutable. ``carry``:
        a long-speech rollover; the previous region accumulates."""
        self._regions.begin_utterance(carry)

    @property
    def previous_len(self) -> int:
        """Physical length of the previous utterance's region (0 = none)."""
        return self._regions.previous_len

    def merge_previous(self) -> bool:
        """Fold the previous region into the current mutable one, so the
        next ``sync`` can rewrite or delete across both."""
        return self._regions.merge_previous()

    @property
    def logical(self) -> str:
        """Text of the current mutable region."""
        return self._regions.logical

    def sync(
        self,
        desired: str,
        *,
        max_backspaces: int | None = None,
        bulk: bool = False,
    ) -> bool:
        """Make the screen show ``desired`` (for this utterance's region).

        ``max_backspaces`` overrides the default safety cap (the contextual
        transform passes a large budget so a full replacement is never
        truncated). ``bulk`` marks a one-shot replacement eligible for the
        device's paste fast-path.
        """
        cap = _MAX_BACKSPACES if max_backspaces is None else max_backspaces
        plan = self._regions.plan(desired, cap)
        if plan is None:
            return False  # frozen
        keep, backspaces, suffix = plan
        if backspaces == 0 and not suffix:
            return True
        rewrite = self._device.rewrite_bulk if bulk else self._device.rewrite
        typed = rewrite(backspaces, suffix)
        if typed is None:
            self._regions.freeze()  # some keys may have landed: state unknown
            return False
        self._regions.commit(keep, typed)
        return True

    def emit(self, text: str) -> bool:
        """Append-only compatibility path (tracked so later syncs can fix it)."""
        if not text:
            return True
        return self.sync(self._regions.logical + text)

    def press_key(self, keysym: str) -> bool:
        return self._device.press_key(keysym)

    def set_clipboard(self, text: str) -> bool:
        return self._device.set_clipboard(text)

    @property
    def previous_logical(self) -> str:
        """Text of the previous utterance's region."""
        return self._regions.previous_logical

    def reset_regions(self) -> None:
        """Screen ownership ended (e.g. Return sent a chat message)."""
        self._regions.reset_regions()

    def close(self) -> None:
        self._device.close()


def make_emitter(
    mode: str,
    *,
    wtype_timeout_s: float = 10.0,
    wtype_delay_ms: int = 6,
    wtype_press_delay_ms: int = 0,
    electron_workaround: bool = True,
    electron_classes: tuple[str, ...] | list[str] | None = None,
    backend: str = "wtype",
) -> Emitter:
    """Factory honoring the WL_DICTATE_EMIT env override (wtype|stdout|null).

    The env override selects the *device* (useful for debugging: with
    ``WL_DICTATE_EMIT=stdout`` correcting mode prints its rewrite ops); the
    ``mode`` stays orthogonal; ``"correcting"`` wraps the device in a
    :class:`CorrectingEmitter`, anything else returns the bare device.
    """
    override = os.environ.get("WL_DICTATE_EMIT", "").strip().lower()
    device_choice = override or ("wtype" if mode in ("commit", "correcting") else mode)
    device: Emitter
    if device_choice in ("null", "none"):
        device = NullEmitter()
    elif device_choice == "stdout":
        device = StdoutEmitter()
    else:
        kwargs: dict = dict(
            timeout_s=wtype_timeout_s,
            delay_ms=wtype_delay_ms,
            press_delay_ms=wtype_press_delay_ms,
            electron_workaround=electron_workaround,
            backend=backend,
        )
        if electron_classes is not None:
            kwargs["electron_classes"] = electron_classes
        device = WtypeEmitter(**kwargs)
    if mode == "correcting":
        return CorrectingEmitter(device)
    return device
