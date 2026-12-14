"""Parity for single_instance (docs/rust-port-harness.md): the Rust lock
and the Python reference see each other's locks across processes, and
odd paths fail with the same OSError subclasses."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.py_reference import single_instance as ref
from wldictate import single_instance as new

ROOT = str(Path(__file__).resolve().parents[1])
HOLD = (
    "import sys, time; sys.path.insert(0, {root!r});"
    "from {mod} import already_running;"
    "print(already_running({path!r}), flush=True); time.sleep(30)"
)


@pytest.mark.parametrize(
    ("holder_mod", "checker"),
    [("wldictate.single_instance", ref), ("tests.py_reference.single_instance", new)],
)
def test_locks_are_shared_across_implementations(tmp_path, holder_mod, checker):
    path = str(tmp_path / "deep" / "wl-dictate.lock")
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLD.format(root=ROOT, mod=holder_mod, path=path)],
        stdout=subprocess.PIPE,
        text=True,
        cwd=ROOT,
    )
    try:
        assert holder.stdout.readline().strip() == "False"
        assert checker.already_running(path) is True
    finally:
        holder.kill()
        holder.wait()
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"


def _outcome(mod, path):
    try:
        return ("ok", mod.already_running(path))
    except OSError as e:
        return (type(e).__name__, e.errno)


def _cases(base: Path) -> list[str]:
    """The same odd layout under ``base`` (one per implementation, since a
    lock taken in this process would be seen by the other)."""
    base.mkdir()
    (base / "file").write_text("x")
    (base / "dir.lock").mkdir()
    (base / "ro").mkdir()
    (base / "ro").chmod(0o500)
    return [
        "rel.lock",
        str(base / "file" / "x.lock"),
        str(base / "dir.lock"),
        str(base / "trail" / "x.lock/"),
        str(base / "ro" / "sub" / "x.lock"),
        str(base / "ro" / "x.lock"),
        str(base / "a//b" / "x.lock"),
        str(base / "ok.lock"),
    ]


def test_odd_paths_match_reference(tmp_path, monkeypatch):
    got, want = [], []
    try:
        for mod, out in ((new, got), (ref, want)):
            cases = _cases(tmp_path / mod.__name__)
            monkeypatch.chdir(tmp_path / mod.__name__)
            out.extend(_outcome(mod, p) for p in cases)
    finally:
        for d in tmp_path.iterdir():
            (d / "ro").chmod(0o700)
    assert got == want
    assert ("ok", False) in got and len(set(got)) > 3
