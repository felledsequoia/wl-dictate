"""PyQt5 system tray app; worker lifecycle, device menu, toggle socket.

Hardened vs. the old tray_app.py:
- JSON event protocol with the worker (no stdout string matching)
- automatic worker restart with exponential backoff on abnormal exit
- toggle socket in $XDG_RUNTIME_DIR with SO_PEERCRED same-user check
- non-blocking notifications (no more 3s Qt main-thread stalls)
- config in XDG config dir, log in XDG state dir
"""

from __future__ import annotations

import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

from PyQt5.QtCore import QSocketNotifier, Qt, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices, QIcon
from PyQt5.QtWidgets import (
    QApplication,
    QActionGroup,
    QLabel,
    QSystemTrayIcon,
    QWidget,
)

from . import ipc, osd
from .config import Config, socket_path, state_dir
from .notify import notify
from .settings_schema import changed_paths, get_path, needs_worker_restart, set_path
from .toggle import fast_tool
from .tray_menu import TrayMenu
from .wordfix_recent import RecentWords

_EVENT_TIMER_MS = 100
_LOG_ROTATE_BYTES = 512 * 1024
_RESTART_BACKOFF_BASE_S = 1.0
_RESTART_BACKOFF_MAX_S = 30.0
_RESTART_STABLE_RESET_S = 60.0


OSD_TITLE = "wl-dictate-osd"
_APP_ID = "wl-dictate"
#: Hyprland runtime window rule name for the settings window.
_SETTINGS_RULE = "wl-dictate-settings"
#: The pill maps asynchronously after show(): poll Hyprland for it.
_OSD_PLACE_DELAY_MS = 60
_OSD_PLACE_RETRIES = 8
#: Pill drag on Hyprland: follow the cursor at ~60 Hz over IPC.
_OSD_DRAG_STEP_MS = 16
#: Default pill gap above the bottom edge of its monitor (px).
_OSD_BOTTOM_GAP = 48


def _qt_argv() -> list[str]:
    """Qt argv: native Wayland first on Wayland sessions.

    Qt 5 only picks Wayland on its own when XDG_SESSION_TYPE=wayland, which
    systemd user services and some launchers do not set: the tray then ran
    under XWayland. An explicit QT_QPA_PLATFORM still wins; xcb stays as
    fallback when the Wayland plugin cannot load.
    """
    if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("QT_QPA_PLATFORM"):
        return [*sys.argv, "-platform", "wayland;xcb"]
    return list(sys.argv)


class _StatusOsd(QWidget):
    """Frameless on-screen status pill; an unmissable listening indicator.

    On Wayland a parentless Qt.ToolTip never maps, so this is a real
    frameless toplevel; Hyprland window rules (installed at tray startup,
    keyed on the window title) make it float, pin to all workspaces, take no
    focus, and sit bottom-center; it never disturbs tiling or steals keys
    from the app being dictated into.
    """

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.Window | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint,
        )
        self.setWindowTitle(OSD_TITLE)
        # Hyprland drag state: grab offset inside the pill, last position.
        self._drag_grab: tuple[int, int] | None = None
        self._drag_at: tuple[int, int] | None = None
        self._drag_timer = QTimer(self)
        self._drag_timer.setInterval(_OSD_DRAG_STEP_MS)
        self._drag_timer.timeout.connect(self._drag_step)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self._label = QLabel(self)
        self._label.setStyleSheet(
            "QLabel { background-color: rgba(18, 18, 22, 235); color: #e8e8f0;"
            " border-radius: 14px; padding: 7px 16px;"
            " font-size: 13px; font-weight: 600; }"
        )

    def show_state(self, text: str) -> None:
        self._label.setText(text)
        self._label.adjustSize()
        self.resize(self._label.size())
        # Wayland ignores client-side positioning (the tray places us via
        # Hyprland IPC after map); still move() for X11 sessions.
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.geometry()
            self.move(
                geo.x() + (geo.width() - self.width()) // 2,
                geo.y() + geo.height() - self.height() - _OSD_BOTTOM_GAP,
            )
        self.show()

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt API)
        # Drag the pill anywhere. The tray reads the final position back
        # when the pill hides.
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        cursor = osd.cursor_position()
        at = osd.window_position(OSD_TITLE)
        if cursor is None or at is None:
            # Not Hyprland: the compositor runs the move.
            handle = self.windowHandle()
            if handle is not None:
                handle.startSystemMove()
            return
        # Hyprland: move the pill over IPC while the button is held. A
        # system move would work too, but Hyprland focuses the pill when it
        # ends and never sends the release, so focus could not be handed
        # back reliably. Here the release always arrives.
        self._drag_grab = (cursor[0] - at[0], cursor[1] - at[1])
        self._drag_at = at
        self._drag_timer.start()

    def _drag_step(self) -> None:
        if self._drag_grab is None:
            self._drag_timer.stop()
            return
        cursor = osd.cursor_position()
        if cursor is None:
            return
        at = (cursor[0] - self._drag_grab[0], cursor[1] - self._drag_grab[1])
        if at != self._drag_at and osd.move_window(OSD_TITLE, *at):
            self._drag_at = at

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if event.button() != Qt.LeftButton or self._drag_grab is None:
            super().mouseReleaseEvent(event)
            return
        self._drag_step()
        self._drag_grab = None
        self._drag_timer.stop()
        # The click focused the pill: hand focus back to the app being
        # dictated into, or the next words are typed into the pill.
        osd.refocus_previous(OSD_TITLE)


_CUE_SOUNDS = {
    "start": "/usr/share/sounds/freedesktop/stereo/power-plug.oga",
    "stop": "/usr/share/sounds/freedesktop/stereo/power-unplug.oga",
}


def _play_cue(kind: str) -> None:
    path = _CUE_SOUNDS.get(kind, "")
    if not path or not os.path.exists(path):
        return
    try:
        subprocess.Popen(
            ["paplay", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass


class _WorkerRelay(threading.Thread):
    """Reads worker stdout: tees raw lines to the log, queues parsed events."""

    def __init__(self, app: "DictationTrayApp", process: subprocess.Popen) -> None:
        super().__init__(daemon=True, name="worker-relay")
        self._app = app
        self._process = process

    def run(self) -> None:
        stream = self._process.stdout
        if stream is None:
            return
        try:
            for line in stream:
                self._app._write_worker_log(line)
                event = ipc.parse_event(line)
                if event is not None:
                    self._app._events.append(event)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass


class _WorkerMonitor(threading.Thread):
    """Waits for worker exit and queues a synthetic exit event."""

    def __init__(self, app: "DictationTrayApp", process: subprocess.Popen) -> None:
        super().__init__(daemon=True, name="worker-monitor")
        self._app = app
        self._process = process
        self.cancelled = threading.Event()

    def run(self) -> None:
        exit_code = self._process.wait()
        if not self.cancelled.is_set():
            self._app._events.append(("exit", exit_code))


class DictationTrayApp:
    def __init__(self) -> None:
        self.app = QApplication(_qt_argv())
        self.app.setQuitOnLastWindowClosed(False)
        # Wayland app_id / X11 class: lets compositors match our windows.
        self.app.setDesktopFileName(_APP_ID)
        self.tray_icon = QSystemTrayIcon()
        self._device_group: QActionGroup | None = None

        self.app.aboutToQuit.connect(self.cleanup)
        self._sig_flag = False
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "_sig_flag", True))
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "_sig_flag", True))
        self._sig_timer = QTimer()
        self._sig_timer.timeout.connect(self._check_signals)
        self._sig_timer.start(250)

        self.script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self._binary_dir = os.path.dirname(os.path.abspath(sys.executable))

        self.config = Config.load()
        for warning in self.config.warnings:
            print(f"config: {warning}", file=sys.stderr)

        self.worker_process: subprocess.Popen | None = None
        self._worker_monitor: _WorkerMonitor | None = None
        self._events: deque = deque()
        self._log_lock = threading.Lock()
        self._log_file = None
        self._worker_ready = False
        self._active_mode: str | None = None  # None | "standard" | "contextual"
        self._hold_session = False  # current session was started by push-to-talk
        self._osd = _StatusOsd() if self.config.ui.osd else None
        self._osd_placed_at: tuple[int, int] | None = None
        self._last_activity = time.monotonic()  # for ui.idle_stop_s
        self._listening_notified = False
        self._cleaned = False
        self._shutting_down = False
        self._worker_spawned_at = 0.0
        self._restart_attempts = 0
        self._restart_pending = False
        self._settings_restart = False  # worker quit on purpose to apply settings
        self._announce_ready = False
        self._settings_window = None
        self._recent_words = RecentWords()  # in memory only; for "Add word fix"

        self._event_timer = QTimer()
        self._event_timer.timeout.connect(self._process_events)
        self._event_timer.start(_EVENT_TIMER_MS)

        self._socket: socket.socket | None = None
        self._notifier: QSocketNotifier | None = None
        self._socket_path = str(socket_path())
        self._start_socket_listener()
        self._ensure_wayland_hotkey_binding()
        self._ensure_osd_rules()

        self.set_icon(False)
        self.tray_icon.show()

        self.tray_menu = TrayMenu(self)  # also creates self.device_menu
        self.menu = self.tray_menu.menu
        self.reload_devices()
        self.tray_menu.refresh()
        self.tray_icon.setContextMenu(self.menu)
        self.tray_icon.activated.connect(self.on_icon_click)

        self._prewarm_worker()

    # ── Toggle socket ────────────────────────────────────────────────────

    def _start_socket_listener(self) -> None:
        try:
            sock_path = Path(self._socket_path)
            sock_path.parent.mkdir(parents=True, exist_ok=True)
            if sock_path.exists():
                sock_path.unlink()
            self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._socket.bind(self._socket_path)
            os.chmod(self._socket_path, 0o600)
            self._socket.listen(5)
            self._socket.setblocking(False)
            self._notifier = QSocketNotifier(
                self._socket.fileno(), QSocketNotifier.Read
            )
            self._notifier.activated.connect(self._socket_ready)
        except Exception as e:
            print(f"Could not start socket listener: {e}", file=sys.stderr)

    def _socket_ready(self) -> None:
        if not self._socket:
            return
        try:
            conn, _ = self._socket.accept()
        except OSError:
            return
        try:
            if not self._peer_is_same_user(conn):
                return
            conn.settimeout(0.5)
            data = conn.recv(64).decode(errors="replace").strip()
        except OSError:
            return
        finally:
            try:
                conn.close()
            except OSError:
                pass
        if data == "toggle":
            self.toggle_dictation("standard")
        elif data == "toggle-contextual":
            self.toggle_dictation("contextual")
        elif data == "hold-start":
            self.hold_start("standard")
        elif data == "hold-start-contextual":
            self.hold_start("contextual")
        elif data == "hold-stop":
            self.hold_stop()

    @staticmethod
    def _peer_is_same_user(conn: socket.socket) -> bool:
        try:
            creds = conn.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
            )
            _pid, uid, _gid = struct.unpack("3i", creds)
            return uid == os.getuid()
        except OSError:
            return False

    # ── Hyprland keybinding repair (unchanged behavior) ──────────────────

    def _run_hyprctl(self, *args):
        return subprocess.run(
            ["hyprctl", *args], capture_output=True, text=True, timeout=3, check=False
        )

    def _is_compiled(self) -> bool:
        return "__compiled__" in globals() or getattr(sys, "frozen", False)

    def _get_toggle_command(self, flag: str = "--toggle") -> str:
        fast = fast_tool(self._binary_dir, self.script_dir)
        if fast:
            return f"{fast} {flag}"
        if self._is_compiled():
            return f"{sys.executable} {flag}"
        entry = Path(self.script_dir) / "wl_dictate.py"
        return f"{sys.executable} {entry} {flag}"

    def _ensure_wayland_hotkey_binding(self) -> None:
        if os.environ.get("XDG_CURRENT_DESKTOP") != "Hyprland":
            return
        try:
            import json as _json

            result = self._run_hyprctl("-j", "binds")
            if result.returncode != 0:
                return
            binds = _json.loads(result.stdout)
        except Exception:
            return
        # Standard dictation: Ctrl+Alt+F; contextual: Ctrl+Alt+D. An existing
        # bind on either combo; ours (any interpreter path) or the user's own
        # ; is left untouched: installing on top of our own produces a
        # DUPLICATE bind (every keypress fires twice: start then stop), and a
        # foreign bind must not be clobbered.
        self._ensure_bind(
            binds,
            key="f",
            command=self._get_toggle_command("--toggle"),
            label="Ctrl+Alt+F dictation toggle",
        )
        if self.config.contextual.enabled:
            self._ensure_bind(
                binds,
                key="d",
                command=self._get_toggle_command("--toggle-contextual"),
                label="Ctrl+Alt+D contextual dictation toggle",
            )
        # Push-to-talk: hold Ctrl+Alt+Tab to talk; release finalizes
        # immediately (no silence-detection wait). Press+release bind pair.
        self._ensure_bind(
            binds,
            key="tab",
            command=self._get_toggle_command("--hold-start"),
            label="Ctrl+Alt+Tab push-to-talk",
        )
        self._ensure_bind(
            binds,
            key="tab",
            command=self._get_toggle_command("--hold-stop"),
            release=True,
            label=None,  # one notification for the pair is enough
        )

    def _ensure_osd_rules(self) -> None:
        """Hyprland rules for the OSD pill: floating, pinned to every
        workspace, focus-proof, bottom-center.

        Runtime ``hyprctl keyword windowrule`` additions are accepted but NOT
        applied to new windows on current Hyprland; window rules only work
        from the config. So the tray maintains a small sourced rules file and
        adds one ``source =`` line to hyprland.conf (marker-guarded, once).
        """
        if self._osd is None:
            return
        if os.environ.get("XDG_CURRENT_DESKTOP") != "Hyprland":
            return
        try:
            rules_path = (
                Path(
                    os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
                )
                / "wl-dictate"
                / "hyprland-osd.conf"
            )
            # NOTE: fields are space-separated ("match:title <regex>, float
            # yes"); an "=" inside the field is silently treated as part of
            # the value and the rule matches nothing.
            # no_focus would also block the mouse (no drag): the pill takes
            # no focus on map or hover instead, and hands back click focus.
            rules = (
                "# Managed by wl-dictate: status pill (OSD) window rules.\n"
                f"windowrule = match:title ^({OSD_TITLE})$,"
                " float yes, pin yes, no_initial_focus yes, no_follow_mouse yes\n"
                f"windowrule = match:title ^({OSD_TITLE})$,"
                " move 50%-w/2 100%-h-48\n"
            )
            rules_path.parent.mkdir(parents=True, exist_ok=True)
            fresh = not rules_path.exists() or rules_path.read_text() != rules
            if fresh:
                rules_path.write_text(rules)

            hypr_conf = (
                Path(
                    os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
                )
                / "hypr"
                / "hyprland.conf"
            )
            if not hypr_conf.exists():
                # Lua config (Hyprland >= 0.55): nothing to source the rules
                # into. Reloading anyway reloaded the whole desktop config on
                # every tray start, so do nothing.
                return
            source_line = f"source = {rules_path}"
            sourced = source_line in hypr_conf.read_text()
            if not sourced:
                with open(hypr_conf, "a") as f:
                    f.write(f"\n# wl-dictate OSD rules (auto-added)\n{source_line}\n")
                notify("Added wl-dictate OSD window rules to hyprland.conf")
            if fresh or not sourced:
                self._run_hyprctl("reload")
        except Exception as e:
            print(f"could not install OSD window rules: {e}", file=sys.stderr)

    def _ensure_bind(self, binds, *, key, command, label, release=False) -> None:
        """Install one Ctrl+Alt+<key> runtime bind unless the combo is taken.

        modmask 12 = CTRL(4) | ALT(8). ``release`` installs a ``bindr``
        (fires on key release) and only considers existing release binds
        when checking whether the combo is taken.
        """
        for bind in binds:
            if bind.get("key", "").lower() != key:
                continue
            if bind.get("modmask") != 12:
                continue
            if bool(bind.get("release")) != release:
                continue
            return  # combo taken (see caller comment)
        keyword = "bindr" if release else "bind"
        bind_result = self._run_hyprctl(
            "keyword", keyword, f"CTRL ALT, {key.upper()}, exec, {command}"
        )
        if bind_result.returncode != 0:
            return
        if label:
            notify(f"Installed Hyprland {label}")

    # ── Worker lifecycle ─────────────────────────────────────────────────

    def _get_worker_command(self) -> list[str]:
        if self._is_compiled():
            return [sys.executable, "--worker"]
        entry = os.path.join(self.script_dir, "wl_dictate.py")
        return [sys.executable, entry, "--worker"]

    def _prewarm_worker(self) -> None:
        try:
            self._write_worker_log(
                f"\n--- worker prewarm at {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n"
            )
            self._ensure_worker_process()
        except Exception as e:
            self._write_worker_log(f"Prewarm failed: {e}\n")

    def _ensure_worker_process(self) -> None:
        if self.worker_process and self.worker_process.poll() is None:
            return
        env = os.environ.copy()
        for var in (
            "DISPLAY",
            "WAYLAND_DISPLAY",
            "XDG_RUNTIME_DIR",
            "XDG_CURRENT_DESKTOP",
        ):
            if not os.environ.get(var):
                env.pop(var, None)
        env["PYTHONUNBUFFERED"] = "1"
        self._worker_ready = False
        self.worker_process = subprocess.Popen(
            self._get_worker_command(),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._worker_spawned_at = time.monotonic()
        _WorkerRelay(self, self.worker_process).start()
        self._worker_monitor = _WorkerMonitor(self, self.worker_process)
        self._worker_monitor.start()

    def _send_worker_command(
        self,
        cmd: str,
        device: int | None = None,
        device_name: str | None = None,
        mode: str | None = None,
    ) -> None:
        if not self.worker_process or self.worker_process.stdin is None:
            raise RuntimeError("dictation worker is not running")
        try:
            self.worker_process.stdin.write(
                ipc.format_command(cmd, device, device_name, mode=mode) + "\n"
            )
            self.worker_process.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise RuntimeError(f"dictation worker is not running ({e})") from e

    # ── Event pump ───────────────────────────────────────────────────────

    def _check_signals(self) -> None:
        if self._sig_flag:
            self._sig_flag = False
            self.cleanup()
            self.app.quit()

    def _process_events(self) -> None:
        while self._events:
            item = self._events.popleft()
            if isinstance(item, tuple) and item[0] == "exit":
                self._on_worker_exit(item[1])
                continue
            event: ipc.Event = item
            if event.ev == "ready":
                self._worker_ready = True
                self._restart_attempts = 0
                if self._announce_ready:
                    self._announce_ready = False
                    notify("Settings applied. Dictation is ready.")
            elif event.ev == "listening":
                if self.is_dictating and not self._listening_notified:
                    self._listening_notified = True
                    notify("Dictation is ready. Speak now.")
            elif event.ev == "stopped":
                pass  # informational; is_dictating is tray-driven
            elif event.ev == "wake":
                if not self.is_dictating:
                    self.start_dictation("standard")
            elif event.ev == "voice_stop":
                self.stop_dictation()
            elif event.ev == "error":
                self._write_worker_log(f"worker error: {event.msg}\n")
            elif event.ev == "commit":
                self._last_activity = time.monotonic()  # speech is flowing
                self._recent_words.add_text(event.text or "")
        # Idle auto-stop (mic privacy): no committed speech for idle_stop_s.
        idle_stop = self.config.ui.idle_stop_s
        if (
            self.is_dictating
            and idle_stop > 0
            and time.monotonic() - self._last_activity > idle_stop
        ):
            self.stop_dictation()
            notify("Dictation auto-stopped (idle)")

    def _on_worker_exit(self, exit_code: int) -> None:
        self._worker_ready = False
        self.worker_process = None
        if self._shutting_down:
            return
        if self._settings_restart:
            # We asked it to quit to apply new settings: respawn at once,
            # no crash backoff, no "worker died" toast.
            self._settings_restart = False
            self._write_worker_log("worker restarting to apply settings\n")
            QTimer.singleShot(0, self._restart_worker)
            return
        was_dictating = self.is_dictating
        if was_dictating:
            self._active_mode = None
            self.set_icon(False)
        # Killed by our own terminate/quit (negative signals) during normal
        # stop is fine; anything else during operation triggers a restart.
        if time.monotonic() - self._worker_spawned_at > _RESTART_STABLE_RESET_S:
            self._restart_attempts = 0
        backoff = min(
            _RESTART_BACKOFF_MAX_S,
            _RESTART_BACKOFF_BASE_S * (2**self._restart_attempts),
        )
        self._restart_attempts += 1
        self._write_worker_log(
            f"worker exited (code {exit_code}); restarting in {backoff:.0f}s\n"
        )
        if was_dictating or exit_code not in (0, -15):
            notify(f"Dictation worker died (code {exit_code}); restarting…")
        if not self._restart_pending:
            self._restart_pending = True
            QTimer.singleShot(int(backoff * 1000), self._restart_worker)

    def _restart_worker(self) -> None:
        self._restart_pending = False
        if self._shutting_down:
            return
        try:
            self._ensure_worker_process()
        except Exception as e:
            self._write_worker_log(f"worker restart failed: {e}\n")

    # ── Devices ──────────────────────────────────────────────────────────

    def restart_service(self) -> None:
        """Restart the user service; systemd relaunches the tray with fresh devices."""
        subprocess.Popen(
            ["systemctl", "--user", "restart", "wl-dictate.service"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def reload_devices(self) -> None:
        import sounddevice as sd

        self.device_menu.clear()
        try:
            devices = sd.query_devices()
        except Exception:
            action = self.device_menu.addAction("No audio devices available")
            action.setEnabled(False)
            return
        input_devices = [
            (idx, dev)
            for idx, dev in enumerate(devices)
            if dev["max_input_channels"] > 0
        ]
        if not input_devices:
            action = self.device_menu.addAction("No input devices found")
            action.setEnabled(False)
            return
        if self._device_group:
            self._device_group.deleteLater()
        self._device_group = QActionGroup(self.device_menu)
        for idx, dev in input_devices:
            sr = dev.get("default_samplerate")
            sr_str = f"{int(sr)}" if sr and sr > 0 else "??"
            action = self.device_menu.addAction(f"{idx}: {dev['name']} ({sr_str} Hz)")
            action.setCheckable(True)
            action.setChecked(idx == self.config.input_device)
            self._device_group.addAction(action)
            action.triggered.connect(lambda _, i=idx: self.set_input_device(i))
        self.device_menu.addSeparator()
        reload_action = self.device_menu.addAction("Reload Devices")
        reload_action.triggered.connect(self.restart_service)

    def _get_input_device_info(self, device_idx):
        import sounddevice as sd

        if not isinstance(device_idx, int):
            return None
        try:
            return sd.query_devices(device_idx, "input")
        except Exception:
            return None

    def _resolve_start_device(self):
        import sounddevice as sd

        # The saved *name* is authoritative: Pulse/PipeWire device indices
        # shift as streams appear and disappear, so a bare index can silently
        # point at a different microphone (or nothing) between sessions.
        idx = self.config.input_device
        name = self.config.input_device_name
        device_info = self._get_input_device_info(idx)
        if name and (device_info is None or device_info.get("name") != name):
            from .audio import resolve_device

            try:
                idx = resolve_device(name)
                device_info = self._get_input_device_info(idx)
            except Exception:
                device_info = None
        if device_info is not None:
            if idx != self.config.input_device or not name:
                self.config.input_device = idx
                self.config.input_device_name = device_info.get("name")
                self._save_config()
            return idx, device_info, None

        try:
            default_input, _ = sd.default.device
        except Exception:
            default_input = None
        default_info = self._get_input_device_info(default_input)
        if default_info is None:
            self.config.input_device = None
            self.config.input_device_name = None
            self._save_config()
            return None, None, "No working input device is available."
        self.config.input_device = int(default_input)
        self.config.input_device_name = default_info.get("name")
        self._save_config()
        return (
            self.config.input_device,
            default_info,
            "Saved microphone disappeared; switched to the default input.",
        )

    def set_input_device(self, device_idx: int) -> None:
        device_info = self._get_input_device_info(device_idx)
        if device_info is None:
            notify(f"Input device {device_idx} is unavailable")
            return
        self.config.input_device = device_idx
        self.config.input_device_name = device_info.get("name")
        self._save_config()
        self.set_icon(self.is_dictating)
        notify(f"Input device set to: {device_info.get('name', device_idx)}")

    def set_wake_word(self, enabled: bool) -> None:
        """Tray toggle: persist, then tell the running worker."""
        enabled = bool(enabled)
        self.apply_change("hands_free.wake_word", enabled)
        phrase = self.config.hands_free.wake_phrase
        notify(
            f"Wake word on: say \u201c{phrase}\u201d" if enabled else "Wake word off"
        )

    # ── Settings ─────────────────────────────────────────────────────────

    def open_settings(self) -> None:
        """Show the settings window (one instance; raised if already open)."""
        from .settings_ui import WINDOW_TITLE, SettingsWindow

        window = self._settings_window
        if window is None or not window.isVisible():
            window = SettingsWindow(self.config.to_dict())
            window.saved.connect(self.apply_settings)
            self._settings_window = window
            osd.float_rule(_SETTINGS_RULE, WINDOW_TITLE, 980, 700)
        window.show()
        window.raise_()
        window.activateWindow()

    def open_word_fix(self) -> None:
        """Dialog to add a Word fix, prefilled with the last dictated word."""
        from .wordfix_dialog import WordFixDialog

        dialog = WordFixDialog(
            self._recent_words.words(),
            self.config.word_fixes,
            lambda rules: self.apply_change("word_fixes", rules),
        )
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        self._word_fix_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def open_log(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(state_dir() / "worker.log")))

    def apply_change(self, path: str, value) -> None:
        """One setting changed from the tray menu."""
        before = self.config.to_dict()
        after = self.config.to_dict()
        set_path(after, path, value)
        self.apply_settings(before, after)

    def apply_settings(self, before: dict, after: dict) -> None:
        """Merge the paths that changed between ``before`` and ``after`` into
        the live config (other changes made meanwhile; a dragged OSD, a
        device pick; survive), save, and apply: live where possible, else
        by restarting the worker."""
        old = self.config.to_dict()
        merged = self.config.to_dict()
        for path in changed_paths(before, after):
            if path.startswith("contextual.profiles."):
                merged["contextual"]["profiles"] = after["contextual"]["profiles"]
            else:
                set_path(merged, path, get_path(after, path))
        new_cfg = Config.from_dict(merged)
        if new_cfg.input_device_name != self.config.input_device_name:
            new_cfg.input_device = None  # re-resolved by name at next start
        self.config = new_cfg
        self._save_config()
        new = self.config.to_dict()
        self._apply_live(old, new)
        if needs_worker_restart(old, new):
            self._restart_worker_for_settings()
        self.tray_menu.refresh()
        self.set_icon(self.is_dictating)

    def _apply_live(self, old: dict, new: dict) -> None:
        changed = changed_paths(old, new)
        if "ui.osd" in changed:
            if self.config.ui.osd and self._osd is None:
                self._osd = _StatusOsd()
                self._ensure_osd_rules()
            elif not self.config.ui.osd and self._osd is not None:
                self._osd.hide()
                self._osd.deleteLater()
                self._osd = None
        if "contextual.enabled" in changed and self.config.contextual.enabled:
            self._ensure_wayland_hotkey_binding()
        if "input_device_name" in changed:
            self.reload_devices()
        if "hands_free.wake_word" in changed and not needs_worker_restart(old, new):
            try:
                self._send_worker_command(
                    "wake_on" if self.config.hands_free.wake_word else "wake_off"
                )
            except RuntimeError:
                pass  # the worker reads the saved config when it (re)starts

    def _restart_worker_for_settings(self) -> None:
        self.stop_dictation()
        if not self.worker_process or self.worker_process.poll() is not None:
            self._ensure_worker_process()
            return
        self._settings_restart = True
        self._announce_ready = True
        notify("Applying settings. The dictation engine is restarting.")
        try:
            self._send_worker_command("quit")
        except RuntimeError:
            self._settings_restart = False
            self._ensure_worker_process()

    def status_text(self) -> str:
        if not self._worker_ready:
            return "wl-dictate: starting"
        if self._active_mode == "contextual":
            return "wl-dictate: dictating (contextual)"
        if self._active_mode:
            return "wl-dictate: dictating"
        if self.config.hands_free.wake_word:
            return f"wl-dictate: say \u201c{self.config.hands_free.wake_phrase}\u201d"
        return "wl-dictate: idle"

    def _save_config(self) -> None:
        try:
            self.config.save()
        except OSError as e:
            print(f"could not save config: {e}", file=sys.stderr)

    # ── Dictation control ────────────────────────────────────────────────

    @property
    def is_dictating(self) -> bool:
        return self._active_mode is not None

    def on_icon_click(self, reason) -> None:
        if reason == QSystemTrayIcon.Trigger:
            self.toggle_dictation("standard")

    def toggle_dictation(self, mode: str = "standard") -> None:
        if not isinstance(mode, str):  # defensive: Qt slots pass bools
            mode = "standard"
        if mode == "contextual" and not self.config.contextual.enabled:
            notify("Contextual dictation is disabled (contextual.enabled)")
            return
        if self._active_mode == mode:
            self.stop_dictation()
        elif self._active_mode is not None:
            # Other mode active: switch. The worker command loop processes the
            # stop (which joins the session thread) before the new start.
            self.stop_dictation()
            self.start_dictation(mode)
        else:
            self.start_dictation(mode)

    def hold_start(self, mode: str = "standard") -> None:
        """Push-to-talk press: start dictating (no-op if already active)."""
        if mode == "contextual" and not self.config.contextual.enabled:
            notify("Contextual dictation is disabled (contextual.enabled)")
            return
        if self._active_mode == mode:
            return  # already listening (e.g. toggle mode): key repeat etc.
        if self._active_mode is not None:
            self.stop_dictation()
        self.start_dictation(mode)
        self._hold_session = self.is_dictating

    def hold_stop(self) -> None:
        """Push-to-talk release: stop; the worker finalizes immediately;
        no 500ms silence wait, releasing the key IS the end signal."""
        if getattr(self, "_hold_session", False):
            self._hold_session = False
            self.stop_dictation()

    def start_dictation(self, mode: str = "standard") -> None:
        if self.is_dictating:
            return
        try:
            device_idx, device_info, notice = self._resolve_start_device()
            if device_info is None:
                notify(notice or "No working input device is available.")
                return
            self._write_worker_log(
                f"\n--- dictation started ({mode}) at {time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"(device {device_idx}: {device_info.get('name', 'unknown')}) ---\n"
            )
            was_ready = self._worker_ready
            self._ensure_worker_process()
            self._listening_notified = False
            self._send_worker_command(
                "start",
                device_idx,
                device_info.get("name") if device_info else None,
                mode=mode,
            )
            self._active_mode = mode
            self._last_activity = time.monotonic()
            self.set_icon(True)
            if self.config.ui.sound_cues:
                _play_cue("start")
            if notice:
                notify(notice)
            elif not was_ready:
                notify("Warming up dictation…")
        except Exception as e:
            notify(f"Failed to start dictation: {e}")

    def stop_dictation(self, during_cleanup: bool = False) -> None:
        if not self.is_dictating:
            return
        self._active_mode = None
        self._hold_session = False
        self._listening_notified = False
        if self.worker_process and self.worker_process.poll() is None:
            try:
                self._send_worker_command("stop")
            except Exception:
                pass
        self.set_icon(False)
        if not during_cleanup and not self._shutting_down:
            if self.config.ui.sound_cues:
                _play_cue("stop")
            notify("Dictation stopped")

    # ── Icons / resources ────────────────────────────────────────────────

    def _resource_path(self, filename: str) -> str:
        candidates = [
            os.path.join(self.script_dir, filename),
            os.path.join(self._binary_dir, filename),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]

    def set_icon(self, active: bool) -> None:
        self.tray_icon.setIcon(
            QIcon(self._resource_path("mic-on.png" if active else "mic-off.png"))
        )
        status = "ON" if active else "OFF"
        if active and self._active_mode == "contextual":
            status += " (contextual)"
        if not active and self.config.hands_free.wake_word:
            status += f" \u00b7 say \u201c{self.config.hands_free.wake_phrase}\u201d"
        device = (
            f" ({self.config.input_device})"
            if self.config.input_device is not None
            else ""
        )
        self.tray_icon.setToolTip(f"Dictation: {status}{device}")
        if self._osd is not None:
            if active:
                label = "🎤 Dictating"
                if self._active_mode == "contextual":
                    label += " · contextual"
                was_visible = self._osd.isVisible()
                self._osd.show_state(label)
                if not was_visible:
                    QTimer.singleShot(_OSD_PLACE_DELAY_MS, lambda: self._place_osd(0))
            else:
                self._remember_osd_position()
                self._osd.hide()

    def _place_osd(self, attempt: int) -> None:
        """Move the freshly mapped pill to the saved position (if any) and
        note where it ended up, so a later drag can be detected."""
        if self._osd is None or not self._osd.isVisible():
            return
        current = osd.window_position(OSD_TITLE)
        if current is None:
            if attempt < _OSD_PLACE_RETRIES:  # not mapped yet
                QTimer.singleShot(
                    _OSD_PLACE_DELAY_MS, lambda: self._place_osd(attempt + 1)
                )
            return
        ui = self.config.ui
        target = (ui.osd_x, ui.osd_y)
        if not (ui.osd_x >= 0 and ui.osd_y >= 0 and osd.on_some_monitor(*target)):
            # The map-time "move" rule can use a stale size on native
            # Wayland (seen: pill placed mid-screen), so place it here.
            target = osd.default_position(OSD_TITLE, _OSD_BOTTOM_GAP)
        if (
            target is not None
            and current != target
            and osd.move_window(OSD_TITLE, *target)
        ):
            current = target
        self._osd_placed_at = current

    def _remember_osd_position(self) -> None:
        """Persist the pill's position if the user dragged it."""
        if self._osd is None or not self._osd.isVisible():
            return
        current = osd.window_position(OSD_TITLE)
        if current is None or current == self._osd_placed_at:
            return
        if current[0] < 0 or current[1] < 0:
            return  # negative layout coords collide with the "unset" value
        self.config.ui.osd_x, self.config.ui.osd_y = current
        self._osd_placed_at = current
        self._save_config()

    # ── Logging ──────────────────────────────────────────────────────────

    def _open_log_file(self):
        log_dir = state_dir()
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / "worker.log"
        try:
            if log_path.exists() and log_path.stat().st_size > _LOG_ROTATE_BYTES:
                for i in range(2, 0, -1):
                    src = log_path.with_suffix(f".log.{i}")
                    dst = log_path.with_suffix(f".log.{i + 1}")
                    if src.exists():
                        os.rename(src, dst)
                os.rename(log_path, log_path.with_suffix(".log.1"))
        except OSError:
            pass
        return open(log_path, "a")

    def _write_worker_log(self, text: str) -> None:
        if not text:
            return
        with self._log_lock:
            if self._log_file is None:
                try:
                    self._log_file = self._open_log_file()
                except OSError:
                    return
            try:
                self._log_file.write(text)
                self._log_file.flush()
            except OSError:
                pass

    # ── Shutdown ─────────────────────────────────────────────────────────

    def cleanup(self) -> None:
        if self._cleaned:
            return
        self._cleaned = True
        self._shutting_down = True
        self._sig_timer.stop()
        self._event_timer.stop()
        if self._notifier:
            try:
                self._notifier.activated.disconnect()
            except Exception:
                pass
            self._notifier.setEnabled(False)
        if self._socket:
            self._socket.close()
        if os.path.exists(self._socket_path):
            try:
                os.unlink(self._socket_path)
            except OSError:
                pass
        self.stop_dictation(during_cleanup=True)
        if self._worker_monitor:
            self._worker_monitor.cancelled.set()
        if self.worker_process and self.worker_process.poll() is None:
            try:
                self._send_worker_command("quit")
                self.worker_process.wait(timeout=3.0)
            except Exception:
                try:
                    self.worker_process.kill()
                    self.worker_process.wait(timeout=2.0)
                except Exception:
                    pass
        self.worker_process = None
        if self._log_file:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def quit_app(self) -> None:
        self.cleanup()
        self.app.quit()

    def run(self) -> None:
        sys.exit(self.app.exec_())
