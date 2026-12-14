"""Run the Python worker with the Anthropic endpoint pointed at a local
stub (test hook mirroring the Rust worker's ``WL_DICTATE_ANTHROPIC_URL``).

    uv run python utils/py_worker_stub_url.py      # = wl_dictate.py --worker

``WL_DICTATE_ANTHROPIC_URL`` is honoured only for loopback ``http://`` URLs,
so a key can never be redirected off the machine.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    sys.path.insert(0, str(ROOT))
    url = os.environ.get("WL_DICTATE_ANTHROPIC_URL", "")
    if url.startswith(("http://127.", "http://localhost")):
        from wldictate import transform

        transform.AnthropicBackend.URL = url
    os.environ["_WL_DICTATE_REEXEC"] = "1"  # keep this wrapper across a re-exec
    sys.argv = [str(ROOT / "wl_dictate.py"), "--worker"]
    runpy.run_path(str(ROOT / "wl_dictate.py"), run_name="__main__")


if __name__ == "__main__":
    main()
