"""Rust `wl-dictate --worker` boot vs the Python worker
(docs/rust-port-harness.md): same config, same stdin, same event lines
(timings masked). Needs the release binary and the Parakeet model in the
local Hugging Face cache; skipped otherwise."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUST = ROOT / "rust" / "target" / "release" / "wl-dictate"
TIMING = re.compile(r"\d+\.\d\ds")

CONFIGS = {
    "cpu": {"device": "cpu", "audio": {"persistent_capture": False}},
    "cuda-pinned-missing-gpu": {
        "gpu": "0000:ff:00.0",
        "audio": {"persistent_capture": False},
    },
    "cloud-no-key": {
        "engine": "cloud",
        "device": "cpu",
        "cloud": {"api_key_env": "WLD_TEST_NO_SUCH_KEY", "api_key_file": ""},
        "audio": {"persistent_capture": False},
    },
}
STDIN = 'garbage\n{"cmd": "start", "mode": "contextual"}\n{"cmd": "stop"}\n{"cmd": "quit"}\n'


def _model_cached() -> bool:
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    code = "import wldictate_native as n; n.parakeet_model_files('nemo-parakeet-tdt-0.6b-v2')"
    return (
        subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True
        ).returncode
        == 0
    )


pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not RUST.exists(), reason="build rust/wl-dictate (release) first"
    ),
    pytest.mark.skipif(not _model_cached(), reason="Parakeet model not cached"),
]


def _events(cmd: list[str], home: Path) -> list[dict]:
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(home / "config"),
        "HF_HUB_OFFLINE": "1",
        "WL_DICTATE_NO_AUTOSELECT": "1",
    }
    out = subprocess.run(
        cmd, input=STDIN, env=env, capture_output=True, text=True, timeout=240
    )
    assert out.returncode == 0, out.stderr[-2000:]
    events = [
        json.loads(line) for line in out.stdout.splitlines() if line.startswith("{")
    ]
    for e in events:
        if "msg" in e:
            e["msg"] = TIMING.sub("<t>", e["msg"])
    return events


@pytest.mark.parametrize("name", CONFIGS)
def test_boot_events_match(tmp_path, name):
    cfg_dir = tmp_path / "config" / "wl-dictate"
    cfg_dir.mkdir(parents=True)
    cfg = {
        "hands_free": {"wake_word": False},
        "contextual": {"enabled": False},
        **CONFIGS[name],
    }
    (cfg_dir / "config.json").write_text(json.dumps(cfg))
    py = _events([sys.executable, str(ROOT / "wl_dictate.py"), "--worker"], tmp_path)
    rs = _events([str(RUST), "--worker"], tmp_path)
    # The one documented difference: a start command (sessions not ported).
    assert [
        e
        for e in rs
        if e.get("msg") != "dictation sessions are not available in the Rust worker yet"
    ] == py
