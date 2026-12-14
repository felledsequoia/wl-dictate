"""Parity for config paths, load and save (docs/rust-port-harness.md):
Rust wldictate-io::config_file vs the Python reference."""

from __future__ import annotations

import json
import os
import random

import pytest

from tests.py_reference import config as ref
from wldictate import config as new

_VALUES = [
    {"engine": "whisper"},
    {"engine": 3, "typing": {"mode": "bogus"}},
    {"vad": {"onset": 0.9, "min_silence_ms": 1e16}, "word_fixes": {"é": "x"}},
    {"contextual": {"vocabulary": ["Hyprland", "ünï"], "timeout_s": float("inf")}},
    {
        "streaming": {"infer_interval_s": 1e-5},
        "model_idle_unload_s": 123456789012345678901234567890,
    },
    {},
]


def _contents(rng):
    k = rng.random()
    if k < 0.55:
        return json.dumps(rng.choice(_VALUES)).encode()
    return rng.choice(
        [
            b"{broken",
            b"[1, 2]",
            b'"text"',
            b"null",
            b"\xff\xfe{}",
            b"\xef\xbb\xbf{}",
            b'{"engine": NaN}',
            b'{"a": 1, "a": {"x": 2}}',
            b"",
        ]
    )


def _place(path, rng):
    k = rng.random()
    if k < 0.15:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if k < 0.2:
        path.mkdir()
    elif k < 0.25:
        path.symlink_to(path.parent / "dangling")
    else:
        path.write_bytes(_contents(rng))


def _snapshot(root):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(filenames + dirnames):
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                out[rel] = "link"
            elif os.path.isfile(p):
                out[rel] = open(p, "rb").read()
            else:
                out[rel] = "dir"
    return out


def _load(mod, root, seed, monkeypatch):
    rng = random.Random(seed)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "xdg"))
    legacy = [root / "bin" / "config.json", root / "src" / "config.json"]
    monkeypatch.setattr(mod, "_legacy_config_paths", lambda: legacy)
    _place(root / "xdg" / "wl-dictate" / "config.json", rng)
    for p in legacy:
        _place(p, rng)
    if rng.random() < 0.15:
        (root / "xdg").mkdir(parents=True, exist_ok=True)
        (root / "xdg").chmod(0o500)  # migration write fails
    try:
        cfg = mod.Config.load()
        result = (cfg.to_dict(), [w.replace(str(root), "<R>") for w in cfg.warnings])
    finally:
        if (root / "xdg").exists():
            (root / "xdg").chmod(0o700)
    return repr(result), _snapshot(root)


@pytest.mark.parametrize("chunk", range(4))
def test_load_matches_reference(tmp_path, monkeypatch, chunk):
    for i in range(150):
        seed = chunk * 1000 + i
        want = _load(ref, tmp_path / f"r{seed}", seed, monkeypatch)
        got = _load(new, tmp_path / f"n{seed}", seed, monkeypatch)
        assert got == want, seed


def _save(mod, root, seed, monkeypatch):
    rng = random.Random(seed)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "xdg"))
    cfg = mod.Config.from_dict(rng.choice(_VALUES))
    k = rng.random()
    target = root / "xdg" / "wl-dictate"
    if k < 0.15:
        root.mkdir(parents=True, exist_ok=True)
        (root / "xdg").write_text("file in the way")
    elif k < 0.3:
        (target / "config.json").mkdir(parents=True)
    elif k < 0.4:
        target.mkdir(parents=True)
        target.chmod(0o500)
    try:
        mod.Config.save(cfg)
        err = None
    except OSError as e:
        err = (type(e).__name__, e.errno, str(e).replace(str(root), "<R>"))
    finally:
        if target.is_dir():
            target.chmod(0o700)
    return err, _snapshot(root)


def test_save_matches_reference(tmp_path, monkeypatch):
    kinds = set()
    for seed in range(300):
        want = _save(ref, tmp_path / f"r{seed}", seed, monkeypatch)
        got = _save(new, tmp_path / f"n{seed}", seed, monkeypatch)
        assert got == want, seed
        kinds.add(want[0] and want[0][0])
    assert kinds == {None, "NotADirectoryError", "IsADirectoryError", "PermissionError"}


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"HOME": ""},
        {"HOME": "/"},
        {"HOME": "/home/x///"},
        {"XDG_CONFIG_HOME": "", "XDG_STATE_HOME": ""},
        {
            "XDG_CONFIG_HOME": "/c",
            "XDG_STATE_HOME": "/s",
            "XDG_RUNTIME_DIR": "/nonexistent",
        },
        {"XDG_RUNTIME_DIR": ""},
        {"XDG_RUNTIME_DIR": "/tmp"},
    ],
)
def test_paths_match_reference(monkeypatch, env):
    for k in ("XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    for fn in ("config_dir", "config_path", "state_dir", "runtime_dir", "socket_path"):
        assert getattr(new, fn)() == getattr(ref, fn)(), fn
