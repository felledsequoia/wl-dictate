"""The native toggle client is preferred for Hyprland binds when present."""

from __future__ import annotations

import os

from wldictate import toggle


def _make_exe(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_next_to_binary_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    exe = _make_exe(tmp_path / "bin" / toggle.FAST_TOOL)
    _make_exe(tmp_path / "src" / toggle._CARGO_BUILD)
    assert toggle.fast_tool(tmp_path / "bin", tmp_path / "src") == str(exe)


def test_cargo_build_in_source_tree(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    exe = _make_exe(tmp_path / "src" / toggle._CARGO_BUILD)
    assert toggle.fast_tool(tmp_path / "bin", tmp_path / "src") == str(exe)


def test_path_then_none(tmp_path, monkeypatch):
    on_path = _make_exe(tmp_path / "p" / toggle.FAST_TOOL)
    monkeypatch.setenv("PATH", str(on_path.parent))
    assert toggle.fast_tool(tmp_path / "x", tmp_path / "y") == str(on_path)
    monkeypatch.setenv("PATH", "")
    assert toggle.fast_tool(tmp_path / "x", tmp_path / "y") is None


def test_not_executable_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    exe = _make_exe(tmp_path / "bin" / toggle.FAST_TOOL)
    os.chmod(exe, 0o644)
    assert toggle.fast_tool(tmp_path / "bin", tmp_path / "src") is None
