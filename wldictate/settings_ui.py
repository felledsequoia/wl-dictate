"""The settings window: sidebar of pages built from the settings schema.

Opened from the tray menu ("Settings…"). It edits a *copy* of the config as
a plain dict and emits :attr:`SettingsWindow.saved` with (original, edited);
the tray merges the changed paths into its live config, saves, and decides
whether the worker must restart. Native Wayland: it is an ordinary Qt
top-level window on the tray's ``wayland`` platform plugin.
"""

from __future__ import annotations

import copy
from typing import Any

from PyQt5.QtCore import QSize, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices, QIcon, QKeySequence
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QShortcut,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .config import Config, config_path, state_dir
from .settings_schema import (
    PAGES,
    Group,
    Page,
    Setting,
    changed_paths,
    get_path,
    needs_worker_restart,
    set_path,
    with_defaults,
)
from .settings_widgets import STYLESHEET, Editor, ensure_icon_theme, make_editor
from .settings_extras import CloudKeyCard, ProfileCard, card as _card

WINDOW_TITLE = "wl-dictate Settings"
APP_ID = "wl-dictate"
_WIDE_KINDS = ("text", "list", "map")


def _divider() -> QFrame:
    line = QFrame()
    line.setObjectName("Divider")
    return line


def _label_block(setting: Setting) -> QWidget:
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    lay.addWidget(QLabel(setting.label))
    if setting.help:
        help_label = QLabel(setting.help)
        help_label.setObjectName("Help")
        help_label.setWordWrap(True)
        lay.addWidget(help_label)
    return box


def _row(setting: Setting, editor: Editor) -> QWidget:
    row = QWidget()
    if setting.kind in _WIDE_KINDS:
        lay = QVBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(_label_block(setting))
        lay.addWidget(editor.widget)
        return row
    lay = QHBoxLayout(row)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(16)
    lay.addWidget(_label_block(setting), 1)
    lay.addWidget(editor.widget, 0, Qt.AlignRight | Qt.AlignVCenter)
    return row


def input_device_names() -> list[str]:
    """Names of the current input devices (deduplicated, in index order)."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
    except Exception:
        return []
    names: list[str] = []
    for dev in devices:
        if dev.get("max_input_channels", 0) > 0 and dev["name"] not in names:
            names.append(dev["name"])
    return names


class SettingsWindow(QWidget):
    """All settings, one page per schema :class:`Page`."""

    saved = pyqtSignal(dict, dict)  # (original, edited) Config.to_dict() copies

    def __init__(self, current: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        ensure_icon_theme()
        self._original = copy.deepcopy(current)
        self._defaults = Config().to_dict()
        self._editors: list[Editor] = []
        self._extras: list[Any] = []  # cards with their own collect()/load()
        self.setObjectName("SettingsRoot")
        self.setWindowTitle(WINDOW_TITLE)
        self.setWindowIcon(QIcon.fromTheme("audio-input-microphone"))
        self.setStyleSheet(STYLESHEET)
        self.resize(980, 700)
        self.setMinimumSize(760, 520)
        self._build()
        self._load(self._original)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save)
        QShortcut(QKeySequence("Escape"), self, activated=self.close)

    # ── Construction ─────────────────────────────────────────────────────

    def _build(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        main = QVBoxLayout()
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        self._stack = QStackedWidget()
        for page in PAGES:
            self._stack.addWidget(self._build_page(page))
        self._stack.addWidget(self._build_about())
        main.addWidget(self._stack, 1)
        main.addWidget(self._build_footer())
        root.addLayout(main, 1)
        self._nav.currentRowChanged.connect(self._stack.setCurrentIndex)
        self._nav.setCurrentRow(0)

    def _build_sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("Sidebar")
        side.setFixedWidth(220)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(12, 18, 12, 12)
        brand = QLabel("wl-dictate")
        brand.setObjectName("Brand")
        lay.addWidget(brand)
        self._nav = QListWidget()
        self._nav.setObjectName("Nav")
        self._nav.setFocusPolicy(Qt.NoFocus)
        self._nav.setIconSize(QSize(20, 20))
        for page in PAGES:
            QListWidgetItem(QIcon.fromTheme(page.icon), page.title, self._nav)
        QListWidgetItem(QIcon.fromTheme("help-about"), "About", self._nav)
        lay.addWidget(self._nav, 1)
        version = QLabel(f"v{__version__}")
        version.setObjectName("Help")
        lay.addWidget(version)
        return side

    def _scroll_page(
        self, title: str, subtitle: str
    ) -> tuple[QScrollArea, QVBoxLayout]:
        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(16)
        heading = QLabel(title)
        heading.setObjectName("PageTitle")
        sub = QLabel(subtitle)
        sub.setObjectName("PageSubtitle")
        lay.addWidget(heading)
        lay.addWidget(sub)
        lay.addSpacing(6)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        return scroll, lay

    def _build_page(self, page: Page) -> QWidget:
        scroll, lay = self._scroll_page(page.title, page.subtitle)
        for group in page.groups:
            lay.addWidget(self._build_group(group))
        if page.key == "contextual":
            self._profiles = ProfileCard(self._mark_dirty)
            self._profiles.on_added = self._profile_added
            self._extras.append(self._profiles)
            lay.addWidget(self._profiles.widget)
        if page.key == "cloud":
            self._cloud_key = CloudKeyCard(self._current)
            lay.addWidget(self._cloud_key.widget)
        lay.addStretch(1)
        return scroll

    def _build_group(self, group: Group) -> QFrame:
        card, lay = _card(group.title)
        for i, setting in enumerate(group.settings):
            if i:
                lay.addWidget(_divider())
            editor = make_editor(setting, self._dynamic_choices(setting))
            editor.changed.connect(self._mark_dirty)
            self._editors.append(editor)
            lay.addWidget(_row(setting, editor))
        return card

    def _dynamic_choices(self, setting: Setting) -> list[tuple[Any, str]] | None:
        if setting.kind == "device":
            names = input_device_names()
            saved = self._original.get("input_device_name")
            if saved and saved not in names:
                names.append(saved)  # unplugged now; keep the choice visible
            return [(None, "System default")] + [(n, n) for n in names]
        if setting.kind == "gpu":
            from .gpus import list_gpus

            return [("", "Automatic")] + [(g.pci, g.label) for g in list_gpus()]
        if setting.kind == "profile":
            profiles = self._original["contextual"]["profiles"]
            return [
                (name, f"{name}: {p.get('model') or p.get('base_url')}")
                for name, p in profiles.items()
            ]
        return None

    def _profile_added(self, name: str, _profile: dict[str, str]) -> None:
        for editor in self._editors:
            if editor.setting.kind == "profile":
                editor.widget.addItem(name, name)

    def _build_about(self) -> QWidget:
        scroll, lay = self._scroll_page("About", "Files and diagnostics")
        card, inner = _card("Files")
        for label, path in (
            ("Config file", str(config_path())),
            ("Worker log", str(state_dir() / "worker.log")),
        ):
            row = QHBoxLayout()
            text = QLabel(f"{label}<br><span style='color:#9aa1b1'>{path}</span>")
            text.setTextInteractionFlags(Qt.TextSelectableByMouse)
            row.addWidget(text, 1)
            button = QPushButton("Open")
            button.clicked.connect(
                lambda _, p=path: QDesktopServices.openUrl(QUrl.fromLocalFile(p))
            )
            row.addWidget(button)
            inner.addLayout(row)
        lay.addWidget(card)
        lay.addStretch(1)
        return scroll

    def _build_footer(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("Footer")
        bar.setAttribute(Qt.WA_StyledBackground, True)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(24, 12, 24, 16)
        self._status = QLabel("")
        self._status.setObjectName("Status")
        self._status.setWordWrap(True)
        lay.addWidget(self._status, 1)
        reset = QPushButton("Reset page")
        reset.setObjectName("Flat")
        reset.clicked.connect(self._reset_page)
        lay.addWidget(reset)
        cancel = QPushButton("Close")
        cancel.clicked.connect(self.close)
        lay.addWidget(cancel)
        self._save_button = QPushButton("Save")
        self._save_button.setObjectName("Primary")
        self._save_button.clicked.connect(self._save)
        lay.addWidget(self._save_button)
        return bar

    # ── Data ─────────────────────────────────────────────────────────────

    def _load(self, data: dict[str, Any]) -> None:
        for editor in self._editors:
            editor.set_value(get_path(data, editor.setting.path))
        for extra in self._extras:
            extra.load(data)
        self._mark_dirty()

    def _current(self) -> dict[str, Any]:
        data = copy.deepcopy(self._original)
        for extra in self._extras:
            extra.collect(data)
        for editor in self._editors:
            set_path(data, editor.setting.path, editor.value())
        return data

    def _reset_page(self) -> None:
        row = self._nav.currentRow()
        if row >= len(PAGES):
            return
        self._load(with_defaults(PAGES[row], self._current(), self._defaults))

    def _mark_dirty(self, *_args) -> None:
        if not hasattr(self, "_save_button"):
            return  # still building
        data = self._current()
        changed = changed_paths(self._original, data)
        self._save_button.setEnabled(bool(changed))
        if not changed:
            self._set_status("No unsaved changes.")
        elif needs_worker_restart(self._original, data):
            self._set_status(
                f"{len(changed)} unsaved change(s). Saving restarts"
                " the dictation engine (a few seconds)."
            )
        else:
            self._set_status(f"{len(changed)} unsaved change(s). Applied instantly.")

    def _set_status(self, text: str, error: bool = False) -> None:
        self._status.setText(text)
        self._status.setProperty("error", error)
        self._status.style().unpolish(self._status)
        self._status.style().polish(self._status)

    def _save(self) -> None:
        data = self._current()
        if not changed_paths(self._original, data):
            return
        problems = [
            w
            for w in Config.from_dict(data).warnings
            if not w.startswith("unknown config key")
        ]
        if problems:
            self._set_status("Not saved: " + "; ".join(problems), error=True)
            return
        original = self._original
        self._original = copy.deepcopy(data)
        self.saved.emit(original, data)
        self._mark_dirty()
        self._set_status("Saved.")

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt API)
        if hasattr(self, "_cloud_key"):
            self._cloud_key.key_input.clear()  # never keep a typed secret around
        super().closeEvent(event)
