"""Tray Qt platform choice: native Wayland first (no Qt app needed)."""

import sys

import pytest

pytest.importorskip("PyQt5.QtWidgets")

from wldictate import tray  # noqa: E402


def test_wayland_session_prefers_native_wayland(monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    assert tray._qt_argv() == [*sys.argv, "-platform", "wayland;xcb"]


def test_explicit_platform_wins(monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.setenv("QT_QPA_PLATFORM", "xcb")
    assert tray._qt_argv() == list(sys.argv)


def test_x11_session_untouched(monkeypatch):
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    assert tray._qt_argv() == list(sys.argv)
