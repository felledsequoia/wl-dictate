"""JSON-lines IPC between the tray app and the dictation worker.

Commands (tray -> worker stdin), one JSON object per line:
    {"cmd": "start", "device": 3}                 device optional
    {"cmd": "start", "mode": "contextual"}        mode optional (default standard)
    {"cmd": "stop"}
    {"cmd": "wake_on"} / {"cmd": "wake_off"}  hands-free wake word on/off
    {"cmd": "quit"}

Events (worker -> tray stdout), one JSON object per line:
    {"ev": "ready"}                       model loaded and warmed
    {"ev": "listening"}                   audio session active
    {"ev": "stopped"}                     audio session ended
    {"ev": "commit", "text": "..."}       text committed (already typed)
    {"ev": "error", "msg": "..."}         recoverable error
    {"ev": "log", "msg": "..."}           informational
    {"ev": "wake"}                        wake phrase heard (tray starts dictation)
    {"ev": "voice_stop"}                  stop phrase heard (session ending)

Any non-JSON line on either channel is treated as plain log text: third-party
libraries occasionally print to stdout, and that must never break the protocol.
"""

from __future__ import annotations

from dataclasses import dataclass

from wldictate_native import (
    IPC_VALID_COMMANDS,
    IPC_VALID_EVENTS,
    IPC_VALID_MODES,
    ipc_format_command,
    ipc_format_event,
    ipc_parse_command,
    ipc_parse_event,
)

# Rust: wldictate-core::ipc (JSON with Python json semantics in
# wldictate-core::pyjson).
VALID_COMMANDS = tuple(IPC_VALID_COMMANDS)
VALID_EVENTS = tuple(IPC_VALID_EVENTS)
VALID_MODES = tuple(IPC_VALID_MODES)


@dataclass(frozen=True)
class Command:
    cmd: str
    device: int | None = None
    # Authoritative device identity: Pulse/PipeWire indices drift as streams
    # appear/disappear, so the worker re-resolves by name at start time.
    device_name: str | None = None
    # Dictation mode for "start"; unknown/absent values parse as "standard"
    # (old workers ignore the key entirely; forward/backward compatible).
    mode: str = "standard"


@dataclass(frozen=True)
class Event:
    ev: str
    text: str | None = None
    msg: str | None = None


def format_command(
    cmd: str,
    device: int | None = None,
    device_name: str | None = None,
    mode: str | None = None,
) -> str:
    return ipc_format_command(cmd, device, device_name, mode)


def parse_command(line: str) -> Command | None:
    """Parse a command line; returns None for junk/unknown input."""
    parsed = ipc_parse_command(line)
    return None if parsed is None else Command(*parsed)


def format_event(ev: str, *, text: str | None = None, msg: str | None = None) -> str:
    return ipc_format_event(ev, text, msg)


def parse_event(line: str) -> Event | None:
    """Parse an event line; non-JSON/unknown lines return None (treat as log)."""
    parsed = ipc_parse_event(line)
    return None if parsed is None else Event(*parsed)
