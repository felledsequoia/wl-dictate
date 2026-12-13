"""Persistent Wayland virtual keyboard (zwp_virtual_keyboard_v1).

Every wtype invocation pays fork+exec, a fresh Wayland connect, and the
virtual-keyboard handshake; dozens of times per utterance in correcting
mode. This module speaks the Wayland wire protocol directly (no
dependencies) and keeps ONE virtual keyboard alive for the worker's
lifetime; the same first-principles move as ``persistent_capture`` for
the microphone: negotiate once, never again. Typing a rewrite becomes a
handful of small socket writes instead of a process spawn.

Keymap strategy (unlike wtype, which invents keycodes): every key that
exists on a physical US keyboard sits at its REAL evdev scancode, with
shifted characters as a second shift level on their base key; because
Chromium derives DOM ``event.code`` from the scancode (not the keymap) and
apps break on synthetic input at made-up codes (Discord dropped every
space), while scancode-matching consumers (compositor media binds, logind)
can fire on them (a capital 'I' at KEY_MUTE muted the audio). Exotic
unicode allocates LRU slots from the few scancodes the kernel leaves
undefined, re-uploading the keymap on demand.

Everything here is best-effort: any failure raises, and the emitter falls
back to the wtype subprocess path (see ``WtypeEmitter``).

Implemented in Rust (``rust/wldictate-io/src/vkbd/``): the connection,
wire protocol and keymap live there, and typing releases the GIL. The
private helpers below (``_char_plan``, ``keymap_text``, ``_handle_event``)
delegate to the same native functions; they serve introspection only.
"""

from __future__ import annotations

import os
import sys
import threading

from wldictate_native import VKBD_DYN_CODES, VirtualKeyboard, VkbdError, VkbdUnavailable
from wldictate_native import vkbd_char_plan as _native_char_plan
from wldictate_native import vkbd_keymap_text as _native_keymap_text
from wldictate_native import vkbd_marshal_string as _marshal_string  # noqa: F401
from wldictate_native import vkbd_pad as _pad  # noqa: F401
from wldictate_native import vkbd_parse_event as _parse_event
from wldictate_native import vkbd_socket_path as _native_socket_path
from wldictate_native import vkbd_sym_for_char as _native_sym_for_char

__all__ = [
    "MOD_CONTROL",
    "MOD_SHIFT",
    "VkbdError",
    "VkbdUnavailable",
    "WaylandVirtualKeyboard",
    "get_virtual_keyboard",
    "invalidate",
]

#: Real-modifier bitmasks in the fixed core order
#: (Shift=1, Lock=2, Control=4, Mod1..Mod5).
MOD_SHIFT = 1
MOD_CONTROL = 4
#: Wire codes for exotic keysyms (see the Rust module for why these).
_DYN_CODES: tuple[int, ...] = tuple(VKBD_DYN_CODES)
_ENV_KEYS = ("WAYLAND_DISPLAY", "XDG_RUNTIME_DIR")


def _socket_path(env: dict[str, str]) -> str:
    return _native_socket_path({k: env[k] for k in _ENV_KEYS if k in env})


class WaylandVirtualKeyboard:
    """One long-lived zwp_virtual_keyboard_v1 over a raw Wayland socket."""

    def __init__(
        self, env: dict[str, str] | None = None, timeout_s: float = 3.0
    ) -> None:
        self._conn = VirtualKeyboard(_socket_path(env or os.environ.copy()), timeout_s)

    @property
    def keys_sent(self) -> int:
        """Total key events delivered on this connection."""
        return self._conn.keys_sent

    @property
    def _sym_code(self) -> dict[str, int]:
        """Exotic keysym -> wire code, least recently used first."""
        conn = self.__dict__.get("_conn")
        if conn is not None:
            return dict(conn.sym_code())
        return self.__dict__.setdefault("_bare_sym_code", {})

    @_sym_code.setter
    def _sym_code(self, value: dict[str, int]) -> None:
        self.__dict__["_bare_sym_code"] = value

    # ── Keymap ───────────────────────────────────────────────────────────

    @staticmethod
    def _sym_for_char(ch: str) -> str:
        """Hex keysym literal for one character (xkb rejects ``U+XXXX``)."""
        return _native_sym_for_char(ch)

    def _char_plan(self, ch: str) -> tuple[int, int]:
        """(wire code, modifier mask) delivering one character."""
        conn = self.__dict__.get("_conn")
        if conn is not None:
            return conn.char_plan(ch)
        code, mods, slots, upload = _native_char_plan(ch, list(self._sym_code.items()))
        self._sym_code = dict(slots)
        if upload:
            self._upload_keymap()
        return code, mods

    def keymap_text(self) -> str:
        return _native_keymap_text(list(self._sym_code.items()))

    def _upload_keymap(self) -> None:
        self._conn.upload_keymap()

    def _handle_event(self, obj: int, opcode: int, payload: bytes) -> None:
        ev = _parse_event(obj, opcode, payload, self._registry, set(self._callbacks))
        if ev is None:
            return
        if ev[0] == "error":
            raise VkbdError(ev[1])
        if ev[0] == "global":
            self._globals[ev[2]] = (ev[1], ev[3])
        else:
            self._done_callbacks.add(ev[1])

    # ── Typing ───────────────────────────────────────────────────────────

    def drain(self) -> None:
        """Non-blocking read of queued events (surfaces protocol errors)."""
        self._conn.drain()

    def type_backspaces(self, count: int, delay_ms: int = 0) -> None:
        self._conn.type_backspaces(count, delay_ms)

    def type_text(self, text: str, delay_ms: int = 0) -> None:
        self._conn.type_text(text, delay_ms)

    def press_named(self, keysym: str, delay_ms: int = 0) -> None:
        """Tap one named xkb keysym (e.g. "Return", "Tab", "Escape")."""
        self._conn.press_named(keysym, delay_ms)

    def ctrl_tap(self, ch: str) -> None:
        """Tap Control+<ch> (e.g. the paste chord Ctrl+V) at its real
        scancode, so apps that match the chord by DOM code accept it."""
        self._conn.ctrl_tap(ch)

    def close(self) -> None:
        self._conn.close()


# ── Process-wide connection cache ────────────────────────────────────────────

_cache_lock = threading.Lock()
_cache: dict[tuple[str, str], WaylandVirtualKeyboard | None] = {}


def _cache_key(env: dict[str, str]) -> tuple[str, str]:
    return (env.get("XDG_RUNTIME_DIR", ""), env.get("WAYLAND_DISPLAY", ""))


def get_virtual_keyboard(env: dict[str, str]) -> WaylandVirtualKeyboard | None:
    """Shared per-display connection; None (cached) when unavailable."""
    key = _cache_key(env)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
        try:
            vk = WaylandVirtualKeyboard(env)
        except Exception as e:
            print(
                f"virtual keyboard unavailable ({e}); falling back to wtype",
                file=sys.stderr,
            )
            vk = None
        _cache[key] = vk
        return vk


def invalidate(env: dict[str, str]) -> None:
    """Drop the cached connection (runtime failure): next call reconnects."""
    key = _cache_key(env)
    with _cache_lock:
        vk = _cache.pop(key, None)
    if vk is not None:
        vk.close()
