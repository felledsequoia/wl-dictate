"""PATH shims for screen-context parity runs: ``hyprctl``, ``wl-paste`` and
``grim`` that log how they were called (argv, the Wayland/Hyprland
environment) and answer deterministically, so two workers' capture code can
be compared byte for byte without touching the real screen.

    uv run python utils/ctx_shims.py DIR LOG     # create the shims in DIR

``grim`` writes a fixed pseudo-PNG of ``SHIM_GRIM_BYTES`` bytes (default 3 MB,
to exercise large-stdout handling); a nonzero ``SHIM_GRIM_FAIL`` makes it fail.
"""

from __future__ import annotations

import sys
from pathlib import Path

SHIM = """#!{python}
import json, os, sys
name = os.path.basename(sys.argv[0])
env = {{k: os.environ.get(k) for k in (
    "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", "HYPRLAND_INSTANCE_SIGNATURE", "DISPLAY")}}
line = {{"cmd": name, "argv": sys.argv[1:], "env": env}}
with open({log!r}, "a") as f:
    f.write(json.dumps(line, sort_keys=True) + "\\n")
args = sys.argv[1:]
if name == "hyprctl":
    out = {{"at": [10, 20], "size": [2240, 1000], "class": "kitty", "title": "shim title"}}
    sys.stdout.write(json.dumps(out))
elif name == "wl-paste":
    sys.stdout.write("SEL" if "--primary" in args else "CLIP")
elif name == "grim":
    if os.environ.get("SHIM_GRIM_FAIL"):
        sys.exit(1)
    n = int(os.environ.get("SHIM_GRIM_BYTES", "3000000"))
    png = b"\\x89PNG\\r\\n\\x1a\\n" + bytes(i % 251 for i in range(256)) * (n // 256 + 1)
    sys.stdout.buffer.write(png[:n])
"""


def make_shims(directory: Path, log: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("hyprctl", "wl-paste", "grim"):
        path = directory / name
        path.write_text(SHIM.format(python=sys.executable, log=str(log)))
        path.chmod(0o755)


if __name__ == "__main__":
    make_shims(Path(sys.argv[1]), Path(sys.argv[2]))
