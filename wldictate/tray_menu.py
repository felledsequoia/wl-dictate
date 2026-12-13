"""The tray's right-click menu: dictation controls, quick settings, and the
entry to the full settings window.

The menu reads state from the tray app and sends every change through
``app.apply_change(path, value)``; the same path the settings window uses;
so a quick toggle and the window can never disagree.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QAction, QActionGroup, QMenu

from .settings_schema import ENGINE_CHOICES, get_path
from .settings_widgets import ensure_icon_theme

if TYPE_CHECKING:
    from .tray import DictationTrayApp

IDLE_UNLOAD_CHOICES = (
    (0.0, "Never"),
    (300.0, "After 5 minutes"),
    (900.0, "After 15 minutes"),
    (1800.0, "After 30 minutes"),
    (3600.0, "After 1 hour"),
)
TYPING_CHOICES = (
    ("correcting", "Live correcting"),
    ("commit", "Append only"),
)
TOGGLES = (
    ("ui.osd", "Show dictating pill"),
    ("ui.sound_cues", "Start/stop sounds"),
    ("audio.persistent_capture", "Keep microphone open"),
    ("streaming.enabled", "Type while I talk"),
)


def _icon(name: str) -> QIcon:
    return QIcon.fromTheme(name)


class TrayMenu:
    """Owns the QMenu; :meth:`refresh` syncs it to the app state."""

    def __init__(self, app: "DictationTrayApp") -> None:
        self.app = app
        ensure_icon_theme()
        self.menu = QMenu()
        self._radios: list[tuple[str, QActionGroup]] = []
        self._checks: list[tuple[str, QAction]] = []
        self.menu.aboutToShow.connect(self.refresh)
        self._build()

    # ── Construction ─────────────────────────────────────────────────────

    def _build(self) -> None:
        m, app = self.menu, self.app
        self.status = m.addAction("")
        self.status.setEnabled(False)
        m.addSeparator()
        self.toggle = m.addAction(_icon("media-record"), "Start Dictation")
        # Lambdas: QAction.triggered passes a bool that would land in `mode`.
        self.toggle.triggered.connect(lambda: app.toggle_dictation("standard"))
        self.contextual = m.addAction(
            _icon("accessories-text-editor"), "Start Contextual"
        )
        self.contextual.triggered.connect(lambda: app.toggle_dictation("contextual"))
        self.wake = m.addAction(_icon("audio-input-microphone-high"), "")
        self.wake.setCheckable(True)
        self.wake.triggered.connect(app.set_wake_word)
        m.addSeparator()
        self._build_quick(m.addMenu(_icon("preferences-system"), "Quick Settings"))
        app.device_menu = m.addMenu(_icon("audio-input-microphone"), "Input Device")
        m.addSeparator()
        settings = m.addAction(_icon("configure"), "Settings…")
        settings.triggered.connect(app.open_settings)
        fix = m.addAction(_icon("edit-find-replace"), "Add word fix…")
        fix.triggered.connect(app.open_word_fix)
        log = m.addAction(_icon("text-x-generic"), "Open Log")
        log.triggered.connect(app.open_log)
        restart = m.addAction(_icon("view-refresh"), "Restart wl-dictate")
        restart.triggered.connect(app.restart_service)
        m.addSeparator()
        quit_action = m.addAction(_icon("application-exit"), "Quit")
        quit_action.triggered.connect(app.quit_app)

    def _build_quick(self, quick: QMenu) -> None:
        engines = [(value, label.split(" (")[0]) for value, label in ENGINE_CHOICES]
        self._radio(quick.addMenu("Engine"), "engine", engines)
        self._radio(quick.addMenu("Typing"), "typing.mode", TYPING_CHOICES)
        self._radio(
            quick.addMenu("Unload Model When Idle"),
            "model_idle_unload_s",
            IDLE_UNLOAD_CHOICES,
        )
        quick.addSeparator()
        for path, label in TOGGLES:
            action = quick.addAction(label)
            action.setCheckable(True)
            action.triggered.connect(
                lambda checked, p=path: self.app.apply_change(p, checked)
            )
            self._checks.append((path, action))

    def _radio(self, sub: QMenu, path: str, choices) -> None:
        group = QActionGroup(sub)
        group.setExclusive(True)
        for value, label in choices:
            action = sub.addAction(label)
            action.setCheckable(True)
            action.setData(value)
            group.addAction(action)
            action.triggered.connect(
                lambda _, p=path, v=value: self.app.apply_change(p, v)
            )
        self._radios.append((path, group))

    # ── State ────────────────────────────────────────────────────────────

    def refresh(self) -> None:
        app, cfg = self.app, self.app.config
        self.status.setText(app.status_text())
        mode = app._active_mode
        self.toggle.setText(
            "Stop Dictation" if mode == "standard" else "Start Dictation"
        )
        self.contextual.setVisible(cfg.contextual.enabled)
        self.contextual.setText(
            "Stop Contextual" if mode == "contextual" else "Start Contextual"
        )
        self.wake.setText(f"Wake Word (\u201c{cfg.hands_free.wake_phrase}\u201d)")
        self.wake.setChecked(cfg.hands_free.wake_word)
        data = cfg.to_dict()
        for path, group in self._radios:
            current = get_path(data, path)
            for action in group.actions():
                action.setChecked(action.data() == current)
        for path, action in self._checks:
            action.setChecked(bool(get_path(data, path)))
