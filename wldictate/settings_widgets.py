"""Qt building blocks for the settings window: theme, switch, field editors.

Each editor wraps one :class:`~wldictate.settings_schema.Setting` and exposes
``value()`` / ``set_value()`` in the config's plain-JSON types, plus a
``changed`` signal. The window never needs to know a widget's Qt type.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from PyQt5.QtCore import (
    QEasingCurve,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    pyqtProperty,
)
from PyQt5.QtGui import QColor, QIcon, QPainter
from PyQt5.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QDoubleSpinBox,
    QLineEdit,
    QPlainTextEdit,
    QSpinBox,
    QWidget,
)

from .settings_schema import Setting, format_map, parse_list, parse_map
from .wordfix import format_rules, parse_rules

ACCENT = "#8ab4ff"
ACCENT_DIM = "#5b7fc7"
BG = "#16181d"
SURFACE = "#1e2128"
SURFACE_HI = "#262a33"
BORDER = "#2f3440"
TEXT = "#e6e8ee"
TEXT_DIM = "#9aa1b1"
DANGER = "#ff8a8a"

STYLESHEET = f"""
QWidget#SettingsRoot {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-size: 10.5pt; }}
QLabel#PageTitle {{ font-size: 17pt; font-weight: 600; }}
QLabel#PageSubtitle {{ color: {TEXT_DIM}; }}
QLabel#Help {{ color: {TEXT_DIM}; font-size: 9pt; }}
QLabel#Status {{ color: {TEXT_DIM}; }}
QLabel#Status[error="true"] {{ color: {DANGER}; }}
QLabel#Brand {{ font-size: 13pt; font-weight: 600; padding: 4px 10px 12px 10px; }}
QFrame#Card {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px;
}}
QLabel#CardTitle {{
    color: {ACCENT}; font-weight: 600; font-size: 9.5pt; letter-spacing: 1px;
}}
QFrame#Divider {{ background: {BORDER}; max-height: 1px; min-height: 1px; border: none; }}
QListWidget#Nav {{
    background: transparent; border: none; outline: none; padding: 4px;
}}
QListWidget#Nav::item {{
    padding: 9px 12px; border-radius: 9px; margin: 2px 0; color: {TEXT_DIM};
}}
QListWidget#Nav::item:hover {{ background: {SURFACE}; color: {TEXT}; }}
QListWidget#Nav::item:selected {{ background: {SURFACE_HI}; color: {TEXT}; }}
QWidget#Footer {{ border-top: 1px solid {BORDER}; background: {BG}; }}
QWidget#Sidebar {{ background: #12141a; border-right: 1px solid {BORDER}; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: #3d4352; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QLineEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {BG}; border: 1px solid {BORDER}; border-radius: 8px;
    padding: 6px 9px; selection-background-color: {ACCENT_DIM};
}}
QLineEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QComboBox:focus {{ border: 1px solid {ACCENT}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {TEXT_DIM}; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox QAbstractItemView {{
    background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 8px;
    selection-background-color: {SURFACE_HI}; padding: 4px; outline: none;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QPushButton {{
    background: {SURFACE_HI}; border: 1px solid {BORDER}; border-radius: 9px;
    padding: 7px 16px;
}}
QPushButton:hover {{ border-color: {ACCENT_DIM}; }}
QPushButton:pressed {{ background: {SURFACE}; }}
QPushButton#Primary {{ background: {ACCENT}; color: #0d1220; border: none; font-weight: 600; }}
QPushButton#Primary:hover {{ background: #a6c5ff; }}
QPushButton#Primary:disabled {{ background: {ACCENT_DIM}; color: #26324a; }}
QPushButton#Flat {{ background: transparent; border: none; color: {TEXT_DIM}; }}
QPushButton#Flat:hover {{ color: {TEXT}; }}
QToolTip {{ background: {SURFACE_HI}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px; }}
"""


#: Icon themes tried when Qt has none configured (common without a Qt5
#: platform theme plugin, e.g. QT_QPA_PLATFORMTHEME=qt6ct under PyQt5).
DARK_ICON_THEMES = ("Papirus-Dark", "breeze-dark", "Adwaita")
_ICON_PROBE = "audio-input-microphone"


def ensure_icon_theme() -> None:
    """Pick a dark-friendly icon theme if the current one has no icons."""
    if QIcon.themeName() and not QIcon.fromTheme(_ICON_PROBE).isNull():
        return
    for theme in DARK_ICON_THEMES:
        QIcon.setThemeName(theme)
        if not QIcon.fromTheme(_ICON_PROBE).isNull():
            return


class Switch(QAbstractButton):
    """Animated on/off switch (QCheckBox semantics, nicer look)."""

    _TRACK_W, _TRACK_H = 40, 22

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self._pos = 0.0
        self._anim = QPropertyAnimation(self, b"knob", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self.toggled.connect(self._animate)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt API)
        return QSize(self._TRACK_W + 4, self._TRACK_H + 4)

    def _get_knob(self) -> float:
        return self._pos

    def _set_knob(self, value: float) -> None:
        self._pos = value
        self.update()

    knob = pyqtProperty(float, _get_knob, _set_knob)

    def _animate(self, checked: bool) -> None:
        self._anim.stop()
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def setChecked(self, checked: bool) -> None:  # noqa: N802 (Qt API)
        super().setChecked(checked)
        self._anim.stop()
        self._set_knob(1.0 if checked else 0.0)  # no animation on load

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt API)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        track = QRectF(2, 2, self._TRACK_W, self._TRACK_H)
        off, on = QColor(BORDER), QColor(ACCENT)
        t = self._pos
        color = QColor(
            int(off.red() + (on.red() - off.red()) * t),
            int(off.green() + (on.green() - off.green()) * t),
            int(off.blue() + (on.blue() - off.blue()) * t),
        )
        if not self.isEnabled():
            color.setAlpha(110)
        p.setBrush(color)
        p.drawRoundedRect(track, self._TRACK_H / 2, self._TRACK_H / 2)
        d = self._TRACK_H - 6
        x = track.left() + 3 + t * (self._TRACK_W - d - 6)
        p.setBrush(QColor("#0d1220") if t > 0.5 else QColor(TEXT))
        p.drawEllipse(QRectF(x, track.top() + 3, d, d))


class Editor:
    """Adapter: one Setting <-> one widget."""

    def __init__(self, setting: Setting, widget: QWidget, get, put, signal) -> None:
        self.setting = setting
        self.widget = widget
        self._get = get
        self._put = put
        self.changed = signal

    def value(self) -> Any:
        return self._get()

    def set_value(self, value: Any) -> None:
        blocker = self.widget.blockSignals(True)
        try:
            self._put(value)
        finally:
            self.widget.blockSignals(blocker)


#: Right-column widths keep every row's control edge aligned.
FIELD_WIDTH = 300
NUMBER_WIDTH = 160


def _combo(setting: Setting, editable: bool) -> Editor:
    w = QComboBox()
    w.setEditable(editable)
    w.setFixedWidth(FIELD_WIDTH)
    for value, label in setting.choices:
        w.addItem(label, value)

    def get() -> Any:
        if editable:
            text = w.currentText().strip()
            idx = w.findText(text)
            return w.itemData(idx) if idx >= 0 else text
        return w.currentData()

    def put(value: Any) -> None:
        idx = w.findData(value)
        if idx < 0:
            if editable:
                w.setEditText(str(value))
                return
            w.addItem(str(value), value)  # unknown saved value: keep it visible
            idx = w.count() - 1
        w.setCurrentIndex(idx)

    signal = w.editTextChanged if editable else w.currentIndexChanged
    return Editor(setting, w, get, put, signal)


def _spin(setting: Setting) -> Editor:
    if setting.kind == "int":
        w: QSpinBox | QDoubleSpinBox = QSpinBox()
        w.setRange(int(setting.minimum), int(setting.maximum))
        w.setSingleStep(int(setting.step))
        get = w.value
        put = lambda v: w.setValue(int(round(v or 0)))  # noqa: E731
    else:
        w = QDoubleSpinBox()
        w.setDecimals(setting.decimals)
        w.setRange(setting.minimum, setting.maximum)
        w.setSingleStep(setting.step)
        get = lambda: float(w.value())  # noqa: E731
        put = lambda v: w.setValue(float(v or 0))  # noqa: E731
    w.setSuffix(setting.suffix)
    if setting.special_zero and setting.minimum == 0:
        w.setSpecialValueText(setting.special_zero)
    w.setFixedWidth(NUMBER_WIDTH)
    w.setAlignment(Qt.AlignRight)
    return Editor(setting, w, get, put, w.valueChanged)


def _text(setting: Setting) -> Editor:
    w = QPlainTextEdit()
    w.setPlaceholderText(setting.placeholder)
    w.setFixedHeight(96)
    w.setTabChangesFocus(True)
    if setting.kind == "list":
        get = lambda: parse_list(w.toPlainText())  # noqa: E731
        put = lambda v: w.setPlainText("\n".join(v or []))  # noqa: E731
    elif setting.kind == "fixes":
        get = lambda: parse_rules(w.toPlainText())  # noqa: E731
        put = lambda v: w.setPlainText(format_rules(v or {}))  # noqa: E731
    elif setting.kind == "map":
        get = lambda: parse_map(w.toPlainText())  # noqa: E731
        put = lambda v: w.setPlainText(format_map(v or {}))  # noqa: E731
    else:
        get = w.toPlainText
        put = lambda v: w.setPlainText(v or "")  # noqa: E731
    return Editor(setting, w, get, put, w.textChanged)


def _line(setting: Setting) -> Editor:
    w = QLineEdit()
    w.setPlaceholderText(setting.placeholder)
    w.setClearButtonEnabled(True)
    w.setFixedWidth(FIELD_WIDTH)
    return Editor(
        setting,
        w,
        lambda: w.text().strip(),
        lambda v: w.setText(v or ""),
        w.textChanged,
    )


def _switch(setting: Setting) -> Editor:
    w = Switch()
    return Editor(setting, w, w.isChecked, lambda v: w.setChecked(bool(v)), w.toggled)


def make_editor(
    setting: Setting, choices: list[tuple[Any, str]] | None = None
) -> Editor:
    """Build the editor for ``setting``. ``choices`` feeds the dynamic kinds
    (device, profile) whose options are only known at runtime."""
    if choices is not None:
        setting = replace(setting, choices=tuple(choices))
    kind = setting.kind
    if kind == "bool":
        return _switch(setting)
    if kind in ("int", "float"):
        return _spin(setting)
    if kind in ("text", "list", "map", "fixes"):
        return _text(setting)
    if kind in ("choice", "device", "profile", "gpu"):
        return _combo(setting, editable=False)
    if kind == "combo":
        return _combo(setting, editable=True)
    return _line(setting)
