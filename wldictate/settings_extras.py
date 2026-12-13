"""Settings cards that don't map to one config value each.

* :class:`ProfileCard` edits the contextual LLM endpoints (a dict of
  profiles) one profile at a time.
* :class:`CloudKeyCard` stores the cloud transcription API key in its key
  file (mode 0600) — the key itself never enters config.json.
"""

from __future__ import annotations

import copy
import os
from typing import Any, Callable

from PyQt5.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from .config import ContextualProfile
from .settings_widgets import FIELD_WIDTH

PROFILE_FIELDS = (
    ("base_url", "Base URL", "http://127.0.0.1:8890/v1"),
    ("model", "Model", "model id"),
    ("api_key_env", "Key environment variable", "OPENAI_API_KEY"),
    ("api_key_file", "Key file", "~/.config/wl-dictate/provider.key"),
)
KEY_FILE_MODE = 0o600
KEY_DIR_MODE = 0o700


def card(title: str) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("Card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(18, 14, 18, 14)
    lay.setSpacing(10)
    head = QLabel(title.upper())
    head.setObjectName("CardTitle")
    lay.addWidget(head)
    return card, lay


def _row(label: str, widget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.addWidget(QLabel(label), 1)
    row.addWidget(widget)
    return row


class ProfileCard:
    """Edit the endpoints behind contextual.profile."""

    def __init__(self, on_change: Callable[[], None]) -> None:
        self._on_change = on_change
        self._profiles: dict[str, dict[str, str]] = {}
        self._shown: str | None = None
        self.on_added: Callable[[str, dict[str, str]], None] | None = None
        self.widget, lay = card("LLM endpoints")
        hint = QLabel("Edit any endpoint; the one used is chosen above.")
        hint.setObjectName("Help")
        lay.addWidget(hint)
        top = QHBoxLayout()
        self._picker = QComboBox()
        self._picker.currentTextChanged.connect(self._show)
        top.addWidget(self._picker, 1)
        add = QPushButton("Add endpoint")
        add.clicked.connect(self._add)
        top.addWidget(add)
        lay.addLayout(top)
        self._backend = QComboBox()
        self._backend.addItem("OpenAI-compatible", "openai")
        self._backend.addItem("Anthropic", "anthropic")
        self._backend.currentIndexChanged.connect(lambda _: self._edited())
        lay.addLayout(_row("API type", self._backend))
        self._fields: dict[str, QLineEdit] = {}
        for key, label, placeholder in PROFILE_FIELDS:
            edit = QLineEdit()
            edit.setPlaceholderText(placeholder)
            edit.setFixedWidth(FIELD_WIDTH)
            edit.textChanged.connect(lambda _: self._edited())
            self._fields[key] = edit
            lay.addLayout(_row(label, edit))

    def load(self, data: dict[str, Any]) -> None:
        self._profiles = copy.deepcopy(data["contextual"]["profiles"])
        self._shown = None
        self._picker.blockSignals(True)
        self._picker.clear()
        self._picker.addItems(list(self._profiles))
        self._picker.blockSignals(False)
        selected = data["contextual"].get("profile")
        self._picker.setCurrentText(selected if selected in self._profiles else "")
        self._show(self._picker.currentText())

    def collect(self, data: dict[str, Any]) -> None:
        self._store()
        data["contextual"]["profiles"] = copy.deepcopy(self._profiles)

    def _store(self) -> None:
        if self._shown not in self._profiles:
            return
        profile = self._profiles[self._shown]
        profile["backend"] = self._backend.currentData()
        for key, edit in self._fields.items():
            profile[key] = edit.text().strip()

    def _show(self, name: str) -> None:
        self._store()
        self._shown = None  # suppress _edited while filling
        profile = self._profiles.get(name)
        if profile is None:
            return
        self._backend.setCurrentIndex(
            max(0, self._backend.findData(profile.get("backend")))
        )
        for key, edit in self._fields.items():
            edit.setText(profile.get(key, ""))
        self._shown = name

    def _edited(self) -> None:
        if self._shown is not None:
            self._store()
            self._on_change()

    def _add(self) -> None:
        name, ok = QInputDialog.getText(self.widget, "Add endpoint", "Endpoint name:")
        name = name.strip()
        if not ok or not name or name in self._profiles:
            return
        self._profiles[name] = dict(vars(ContextualProfile()))
        self._picker.addItem(name)
        self._picker.setCurrentText(name)
        if self.on_added is not None:
            self.on_added(name, self._profiles[name])
        self._on_change()


def write_key_file(path: str, key: str) -> str:
    """Write ``key`` to ``path`` (``~`` expanded) readable by the owner only.
    Returns the expanded path."""
    full = os.path.expanduser(path)
    os.makedirs(os.path.dirname(full) or ".", mode=KEY_DIR_MODE, exist_ok=True)
    fd = os.open(full, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, KEY_FILE_MODE)
    with os.fdopen(fd, "w") as f:
        f.write(key.strip() + "\n")
    os.chmod(full, KEY_FILE_MODE)  # an existing file keeps its old mode otherwise
    return full


def key_status(cloud: dict[str, Any]) -> str:
    """Human description of where the cloud key would come from."""
    path = os.path.expanduser(cloud.get("api_key_file") or "")
    try:
        if path and open(path).read().strip():
            return f"Key found in {cloud['api_key_file']}."
    except OSError:
        pass
    env = cloud.get("api_key_env") or ""
    if env and os.environ.get(env, "").strip():
        return f"Key found in ${env}."
    return "No key: the cloud fallback stays off."


class CloudKeyCard:
    """Store the cloud API key in the configured key file."""

    def __init__(self, current: Callable[[], dict[str, Any]]) -> None:
        self._current = current
        self.widget, lay = card("Store API key")
        self._status = QLabel("")
        self._status.setObjectName("Help")
        lay.addWidget(self._status)
        row = QHBoxLayout()
        self.key_input = QLineEdit()
        self.key_input.setEchoMode(QLineEdit.Password)
        self.key_input.setPlaceholderText(
            "Paste API key (saved to the key file, mode 600)"
        )
        row.addWidget(self.key_input, 1)
        save = QPushButton("Store key")
        save.clicked.connect(self._store)
        row.addWidget(save)
        lay.addLayout(row)
        self.refresh()

    def refresh(self) -> None:
        self._status.setText(key_status(self._current()["cloud"]))

    def _store(self) -> None:
        key = self.key_input.text().strip()
        cloud = self._current()["cloud"]
        if not key or not cloud.get("api_key_file"):
            self._status.setText("Enter a key and a key file path first.")
            return
        try:
            write_key_file(cloud["api_key_file"], key)
        except OSError as e:
            self._status.setText(f"Could not write the key file: {e.strerror}")
            return
        self.key_input.clear()
        self._status.setText(key_status(cloud) + " Restart applies it.")
