"""Fixture for the Rust settings save round trip.

Writes rust/wl-dictate/tests/fixtures/config_roundtrip_{in,out}.json: a
hand-written config.json and what Python's ``Config.load()`` then
``Config.save()`` writes for it (under a temp XDG_CONFIG_HOME, never the
real config). The Rust test loads ``in``, saves, and requires ``out`` byte
for byte.

Run: ``cd <repo> && uv run --no-sync python utils/dump_config_roundtrip.py``
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIX = ROOT / "rust/wl-dictate/tests/fixtures"

SAMPLE = {
    "engine": "whisper",
    "model": "distil-small.en",
    "model_idle_unload_s": 90,  # int where the schema has a float
    "input_device": 2,
    "input_device_name": "Blue Yeti – Mono",
    "word_fixes": {"wild dictate": "wl-dictate", "harvester": "harvestr"},
    "vad": {"min_silence_ms": 1200, "onset": 0.55, "bogus": 1},
    "typing": {"electron_app_classes": ["vesktop", "slack"], "wtype_delay_ms": 9},
    "hands_free": {"wake_word": True, "wake_phrase": "okay computer"},
    "ui": {"osd_x": 120, "osd_y": 40, "idle_stop_s": 30},
    "cloud": {"language": "en", "timeout_s": 12},
    "contextual": {
        "enabled": True,
        "persona": "I'm Taz. Casual: ünïcode ok.",
        "vocabulary": ["Hyprland", "harvestr"],
        "app_hints": {"vesktop": "very casual"},
        "profile": "mine",
        "profiles": {
            "mine": {
                "backend": "anthropic",
                "base_url": "",
                "model": "claude-haiku-4-5",
                "api_key_env": "ANTHROPIC_API_KEY",
                "api_key_file": "",
            }
        },
    },
    "not_a_key": True,
}


def main() -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["XDG_CONFIG_HOME"] = tmp
        from wldictate.config import Config, config_path

        path = config_path()
        path.parent.mkdir(parents=True)
        text = json.dumps(SAMPLE, indent=2, ensure_ascii=False) + "\n"
        path.write_text(text, encoding="utf-8")
        Config.load().save()
        (FIX / "config_roundtrip_in.json").write_text(text, encoding="utf-8")
        (FIX / "config_roundtrip_out.json").write_text(
            path.read_text(encoding="utf-8"), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
