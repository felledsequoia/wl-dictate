"""Small dialog behind the tray's "Add word fix…" item."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .settings_widgets import STYLESHEET
from .wordfix_recent import existing_rule, merge_rule

TITLE = "Add word fix"


class WordFixDialog(QDialog):
    """Pick a heard word, type what it should be, save.

    ``rules`` is the current rule set; ``on_save`` gets the merged dict.
    """

    def __init__(
        self,
        recent: list[str],
        rules: Mapping[str, str],
        on_save: Callable[[dict[str, str]], None],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._rules = dict(rules)
        self._on_save = on_save
        self.setWindowTitle(TITLE)
        self.setObjectName("SettingsRoot")  # dark background from STYLESHEET
        self.setStyleSheet(STYLESHEET)
        self.setMinimumWidth(380)
        self.heard = QComboBox()
        self.heard.setEditable(True)
        self.heard.addItems(recent)
        self.heard.setCurrentText(recent[0] if recent else "")
        self.wanted = QLineEdit()
        self.wanted.setPlaceholderText("What it should say")
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self._build()
        self.heard.currentTextChanged.connect(self._heard_changed)
        self._heard_changed(self.heard.currentText())

    def _build(self) -> None:
        form = QFormLayout()
        form.addRow("Heard", self.heard)
        form.addRow("Should be", self.wanted)
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("Primary")
        self.save_button.setDefault(True)
        self.save_button.clicked.connect(self._save)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(self.save_button)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(12)
        lay.addLayout(form)
        lay.addWidget(self.note)
        lay.addLayout(buttons)

    def _heard_changed(self, text: str) -> None:
        current = existing_rule(self._rules, text)
        if current is None:
            self.note.setText("")
            return
        self.wanted.setText(current)
        self.note.setText(
            f"There is already a fix for this word. Saving replaces it ({current})."
        )

    def _save(self) -> None:
        try:
            merged = merge_rule(
                self._rules, self.heard.currentText(), self.wanted.text()
            )
        except ValueError as e:
            self.note.setText(str(e))
            return
        self._on_save(merged)
        self.accept()
