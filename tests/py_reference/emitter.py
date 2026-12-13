"""REFERENCE ONLY: wldictate/emitter.py before the Rust port (2afd444).

Text emitters: deliver committed text to the focused window.

``WtypeEmitter`` is the production device emitter (typing via wtype).
``CorrectingEmitter`` wraps a device emitter and rewrites already-typed
tentative text in place (backspace + retype) for the live self-correcting
``typing.mode = "correcting"``. Alternative sinks (stdout for debugging,
null for benchmarks) swap in without touching the streaming engine.
"""

from __future__ import annotations

import glob
import os
import re
import subprocess
import sys
import threading
from abc import ABC, abstractmethod

#: Safety cap on backspaces per sync: a pathological diff rewrites at most the
#: last N physical characters instead of machine-gunning the whole utterance.
_MAX_BACKSPACES = 500

#: Bulk rewrites at/above this many typed characters go through the clipboard
#: paste fast-path (where the focused app supports Ctrl+V paste): ~6ms/char
#: keystroking turns a 200-char LLM replacement into >1s of visible churn;
#: paste is one keystroke.
_PASTE_MIN_CHARS = 120

#: How long after Ctrl+V before the previous clipboard is restored. Paste
#: consumers read the clipboard when handling the paste event; restoring too
#: early races them.
_CLIPBOARD_RESTORE_DELAY_S = 0.4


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
        """Delete ``backspaces`` chars then type ``text`` in ONE wtype call.

        wtype processes argv sequentially, so the BackSpace keys land before
        the stdin text (the trailing ``-``). ``-d`` paces only *text* typing;
        keys are paced by interleaving ``-s`` before each BackSpace (Electron
        drops keys that arrive too fast). Returns the typed string or None
        on error.
        """
        backspaces = max(0, backspaces)
        if backspaces == 0 and not text:
            return ""
        vk = self._vkbd()
        if vk is not None:
            sent_before = vk.keys_sent
            try:
                vk.type_backspaces(backspaces, self._delay_ms)
                vk.type_text(text, self._delay_ms)
                return text
            except Exception as e:
                self._vkbd_failed(e)
                if vk.keys_sent != sent_before:
                    return None  # keys may have landed: screen state unknown
                # Nothing was delivered; safe to retry via the subprocess.
        # Pass text on stdin via wtype's "-" placeholder rather than as an
        # argv word: text that begins with "-" (e.g. a spoken dash) would
        # otherwise be misparsed as a flag ("Missing argument to -foo").
        cmd = ["wtype"]
        if self._press_delay_ms > 0:
            cmd += ["-s", str(self._press_delay_ms)]
        if self._delay_ms > 0:
            cmd += ["-d", str(self._delay_ms)]
        for _ in range(backspaces):
            if self._delay_ms > 0:
                cmd += ["-s", str(self._delay_ms)]
            cmd += ["-k", "BackSpace"]
        if text:
            cmd.append("-")
        try:
            result = subprocess.run(
                cmd,
                input=text,
                env=self._env,
                timeout=self._timeout,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            print("wtype timed out", file=sys.stderr)
            return None
        except FileNotFoundError:
            print("wtype is not installed", file=sys.stderr)
            return None
        except OSError as e:
            print(f"wtype failed to launch: {e}", file=sys.stderr)
            return None
        if result.returncode != 0:
            detail = (result.stderr or "").strip() or f"exit code {result.returncode}"
            print(f"wtype failed: {detail}", file=sys.stderr)
            return None
        return text

    def rewrite_bulk(self, backspaces: int, text: str) -> str | None:
        """Large replacement: clipboard + Ctrl+V where the app supports it.

        Only used for Electron/Chromium apps (slowest to keystroke into AND
        reliably Ctrl+V-pasteable). Terminals/editors keep plain keystroking:
        Ctrl+V is not paste there. The previous clipboard is restored shortly
        after the paste lands. Falls back to plain rewrite on any failure.
        """
        if len(text) < _PASTE_MIN_CHARS or not self._electron_workaround:
            return self.rewrite(backspaces, text)
        focused = self._focused_window_class().lower()
        if not focused or not any(cls in focused for cls in self._electron_classes):
            return self.rewrite(backspaces, text)

        previous = self._read_clipboard()
        if not self._write_clipboard(text):
            return self.rewrite(backspaces, text)
        ok = False
        partial = False  # some keys delivered on a failed vkbd attempt
        vk = self._vkbd()
        if vk is not None:
            sent_before = vk.keys_sent
            try:
                vk.type_backspaces(max(0, backspaces), self._delay_ms)
                vk.ctrl_tap("v")
                ok = True
            except Exception as e:
                self._vkbd_failed(e)
                partial = vk.keys_sent != sent_before
        if not ok and not partial:
            cmd = ["wtype"]
            if self._press_delay_ms > 0:
                cmd += ["-s", str(self._press_delay_ms)]
            for _ in range(max(0, backspaces)):
                if self._delay_ms > 0:
                    cmd += ["-s", str(self._delay_ms)]
                cmd += ["-k", "BackSpace"]
            cmd += [
                "-s",
                str(max(10, self._delay_ms)),
                "-M",
                "ctrl",
                "-k",
                "v",
                "-m",
                "ctrl",
            ]
            try:
                result = subprocess.run(
                    cmd,
                    env=self._env,
                    timeout=self._timeout,
                    capture_output=True,
                    text=True,
                )
                ok = result.returncode == 0
            except Exception as e:
                print(f"wtype paste failed: {e}", file=sys.stderr)
                ok = False
        if previous is not None:
            timer = threading.Timer(
                _CLIPBOARD_RESTORE_DELAY_S, self._write_clipboard, args=(previous,)
            )
            timer.daemon = True
            timer.start()
        if not ok:
            return None  # backspaces may have landed: caller treats as failure
        return text

    def press_key(self, keysym: str) -> bool:
        vk = self._vkbd()
        if vk is not None:
            sent_before = vk.keys_sent
            try:
                vk.press_named(keysym)
                return True
            except Exception as e:
                self._vkbd_failed(e)
                if vk.keys_sent != sent_before:
                    return False  # may have landed: don't risk a double press
        cmd = ["wtype"]
        if self._press_delay_ms > 0:
            cmd += ["-s", str(self._press_delay_ms)]
        cmd += ["-k", keysym]
        try:
            result = subprocess.run(
                cmd,
                env=self._env,
                timeout=self._timeout,
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception as e:
            print(f"wtype key press failed: {e}", file=sys.stderr)
            return False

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
        self._screen = ""  # chars typed this utterance
        # Physical text of the PREVIOUS utterance (one level of history);
        # enables revise-in-place and "scratch that" to reach back across the
        # baseline. Cleared whenever screen state becomes unknown.
        self._prev_screen = ""
        self._frozen = False  # device failure: screen state unknown

    def begin_utterance(self, carry: bool = False) -> None:
        """Advance the typing baseline; the previous utterance's region is
        kept (revisable/deletable), anything older is immutable.

        ``carry``: this utterance seamlessly continues the previous one (a
        long-speech rollover); the previous region ACCUMULATES instead of
        being replaced, so a later combined transform can rewrite the whole
        chain as one message."""
        if self._frozen:
            self._prev_screen = ""
        elif carry:
            self._prev_screen = self._prev_screen + self._screen
        else:
            self._prev_screen = self._screen
        self._screen = ""
        self._frozen = False

    @property
    def previous_len(self) -> int:
        """Physical length of the previous utterance's region (0 = none)."""
        return len(self._prev_screen)

    def merge_previous(self) -> bool:
        """Fold the previous utterance's region into the current mutable
        region, so the next ``sync`` can rewrite or delete across both.
        Returns False when there is no previous region to reach."""
        if self._frozen or not self._prev_screen:
            return False
        self._screen = self._prev_screen + self._screen
        self._prev_screen = ""
        return True

    @property
    def logical(self) -> str:
        """Text of the current mutable region."""
        return self._screen

    def sync(
        self,
        desired: str,
        *,
        max_backspaces: int | None = None,
        bulk: bool = False,
    ) -> bool:
        """Make the screen show ``desired`` (for this utterance's region).

        ``max_backspaces`` overrides the default safety cap; the contextual
        transform passes a large budget so a full-utterance replacement is
        never truncated (live decodes keep the tight default: a pathological
        mid-stream diff is recoverable by the next decode). ``bulk`` marks a
        one-shot replacement eligible for the device's paste fast-path.
        """
        if self._frozen:
            return False
        cap = _MAX_BACKSPACES if max_backspaces is None else max_backspaces
        # Longest common prefix.
        p = 0
        for a, b in zip(self._screen, desired):
            if a != b:
                break
            p += 1
        backspaces = len(self._screen) - p
        suffix = desired[p:]
        if backspaces > cap:
            # Pathological rewrite: keep the (possibly wrong) older prefix and
            # rewrite only the last ``cap`` chars.
            p = len(self._screen) - cap
            backspaces = cap
            suffix = desired[p:]
        if backspaces == 0 and not suffix:
            return True
        if bulk:
            typed = self._device.rewrite_bulk(backspaces, suffix)
        else:
            typed = self._device.rewrite(backspaces, suffix)
        if typed is None:
            self._frozen = True  # some keys may have landed: state unknown
            return False
        self._screen = self._screen[:p] + typed
        return True

    def emit(self, text: str) -> bool:
        """Append-only compatibility path (tracked so later syncs can fix it)."""
        if not text:
            return True
        return self.sync(self._screen + text)

    def press_key(self, keysym: str) -> bool:
        return self._device.press_key(keysym)

    def set_clipboard(self, text: str) -> bool:
        return self._device.set_clipboard(text)

    @property
    def previous_logical(self) -> str:
        """Text of the previous utterance's region."""
        return self._prev_screen

    def reset_regions(self) -> None:
        """Screen ownership ended (e.g. Return sent a chat message): nothing
        on screen belongs to us anymore."""
        self._screen = ""
        self._prev_screen = ""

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
