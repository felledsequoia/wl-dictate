#!/usr/bin/env bash
# Build wl-dictate into one single-file binary with PyInstaller.
#
#   ./build-pyinstaller.sh        # -> dist/wl-dictate (+ .sha256)
#
# One binary serves every machine. The CUDA provider (NVIDIA only) and the
# Whisper engine are downloaded on first use (wldictate/addons.py). The
# build uses the project's .venv (versions pinned in uv.lock), not the
# system Python, so it is reproducible. What goes in the binary is decided
# in scripts/wl-dictate.spec.
set -euo pipefail

cd "$(dirname "$0")"

VENV="${VENV:-.venv}"
PY="$VENV/bin/python"
NAME=wl-dictate

if [[ ! -x "$PY" ]]; then
    echo "ERROR: $PY not found. Create the venv first: uv sync" >&2
    exit 1
fi
if ! "$PY" -c "import PyInstaller" 2>/dev/null; then
    echo "==> Installing PyInstaller into $VENV"
    uv pip install --python "$PY" pyinstaller
fi
echo "==> Building from: $("$PY" --version) ($PY)"

# PyInstaller's Qt hook can miss Qt's plugin tree (seen on Python 3.14), so
# the spec bundles the plugin groups it needs from here.
QT_PLUGINS="$("$PY" -c "import os, PyQt5; print(os.path.join(os.path.dirname(PyQt5.__file__), 'Qt5', 'plugins'))")"
if [[ ! -d "$QT_PLUGINS/platforms" ]]; then
    echo "ERROR: Qt platform plugins not found at $QT_PLUGINS" >&2
    exit 1
fi
export WL_DICTATE_QT_PLUGINS="$QT_PLUGINS"
# The plugins' own deps (libQt5WaylandClient, libQt5DBus, ...) must come from
# PyQt5's Qt, not the system qt5-base. A system copy at the bundle root wins
# over the plugin RUNPATH and fails against PyQt5's QtGui ("undefined symbol
# ... Qt_5_PRIVATE_API"), and then no platform plugin loads.
QT_LIB="$(dirname "$QT_PLUGINS")/lib"
export LD_LIBRARY_PATH="$QT_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

rm -rf build/ "dist/$NAME" "dist/$NAME.sha256" dist/wl-dictate-cpu dist/wl-dictate-cpu.sha256
mkdir -p dist

echo "==> Building $NAME"
"$PY" -m PyInstaller --noconfirm --clean --distpath dist --workpath build scripts/wl-dictate.spec

# Guards: no system Qt at the bundle root, nothing the add-ons provide, no
# CUDA toolkit, no package we meant to leave out.
"$PY" - "dist/$NAME" <<'EOF'
import sys
from PyInstaller.archive.readers import CArchiveReader

path = sys.argv[1]
arc = CArchiveReader(path)
toc = arc.toc
# typecode "n" = symlink into PyQt5/Qt5/lib (fine); only real files are stray.
stray = sorted(n for n, e in toc.items() if n.startswith("libQt5") and e[-1] != "n")
if stray:
    sys.exit(f"ERROR: system Qt libs bundled at the root: {stray}")
banned_libs = ("libcublas", "libcudnn", "libcurand", "libcudart",
               "libonnxruntime_providers_cuda", "libctranslate2", "libQt5Quick", "libQt5Qml")
libs = sorted(n for n in toc if n.split("/")[-1].startswith(banned_libs))
if libs:
    sys.exit(f"ERROR: libraries that must stay out were bundled: {libs}")
pyz = arc.open_embedded_archive("PYZ.pyz")
banned_mods = ("scipy", "faster_whisper", "ctranslate2", "cryptography", "pygments", "aiohttp", "mcp")
mods = sorted({m.split(".")[0] for m in pyz.toc if m.split(".")[0] in banned_mods})
if mods:
    sys.exit(f"ERROR: excluded Python packages bundled: {mods}")
import onnxruntime
ort_lib = f"onnxruntime/capi/libonnxruntime.so.{onnxruntime.__version__}"
if ort_lib not in toc:
    sys.exit(f"ERROR: {ort_lib} missing (the Rust VAD loads it)")
stale = sorted(n for n in toc if "libonnxruntime.so.1." in n and n != ort_lib)
if stale:
    sys.exit(f"ERROR: stale ONNX Runtime libraries bundled: {stale}")
if "libportaudio.so.2" not in toc:
    sys.exit("ERROR: libportaudio.so.2 missing (the Rust audio capture loads it)")
if "wldictate/assets/silero_vad_v6.onnx" not in toc:
    sys.exit("ERROR: silero VAD model missing from the bundle")
# Rust core (rust/, module wldictate_native). Missing means the Python
# fallbacks silently ran: build from a venv made with plain `uv sync`.
if not any(n.startswith("wldictate_native/") and n.endswith(".so") for n in toc):
    sys.exit("ERROR: wldictate_native (Rust) missing from the bundle: run uv sync with cargo installed")
print(f"==> {path}: checks passed")
EOF
(cd dist && sha256sum "$NAME" > "$NAME.sha256")
ls -lh "dist/$NAME"

# Native toggle client (rust/wl-dictate-toggle): key presses reach the tray
# in ~1 ms instead of unpacking the one-file binary (~1.4 s). The tray uses
# it for Hyprland binds when it sits next to wl-dictate. Optional: skipped
# without cargo.
TOGGLE=wl-dictate-toggle
if command -v cargo >/dev/null; then
    echo "==> building $TOGGLE"
    cargo build --release --locked --quiet --manifest-path "rust/$TOGGLE/Cargo.toml"
    cp "rust/$TOGGLE/target/release/$TOGGLE" "dist/$TOGGLE"
    (cd dist && sha256sum "$TOGGLE" > "$TOGGLE.sha256")
    ls -lh "dist/$TOGGLE"
else
    echo "==> cargo not found: skipping $TOGGLE (wl-dictate --toggle still works)"
fi

echo ""
echo "Install with:  sudo cp dist/wl-dictate dist/$TOGGLE /usr/local/bin/"
