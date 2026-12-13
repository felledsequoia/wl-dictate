#!/usr/bin/env bash
# Build wl-dictate into a single binary using PyInstaller.
#
# Much faster to build than Nuitka (bundles bytecode + shared libs instead of
# compiling everything to C), and fast enough at startup for a long-lived tray
# app.
#
# IMPORTANT: this builds from the project's .venv (versions pinned in uv.lock) —
# NOT the system Python, so the bundle is reproducible. The venv carries
# onnxruntime-gpu (Parakeet on CUDA); without CUDA 12+/cuDNN 9 on the target
# machine it falls back to CPU by itself.
set -euo pipefail

cd "$(dirname "$0")"

VENV="${VENV:-.venv}"
PY="$VENV/bin/python"

# --- Preflight -------------------------------------------------------------
if [[ ! -x "$PY" ]]; then
    echo "ERROR: $PY not found. Create the venv first:" >&2
    echo "         uv sync" >&2
    exit 1
fi

if ! "$PY" -c "import PyInstaller" 2>/dev/null; then
    echo "==> PyInstaller not in $VENV; installing it..."
    uv pip install --python "$PY" pyinstaller
fi

echo "==> Building from: $("$PY" --version) ($PY)"

# PyInstaller's Qt hook can silently fail to collect Qt's plugin tree (seen on
# Python 3.14: libs + translations bundled, plugins/ missing -> "Could not find
# the Qt platform plugin ... in ''" at startup). Bundle it explicitly.
QT_PLUGINS="$("$PY" -c "import os, PyQt5; print(os.path.join(os.path.dirname(PyQt5.__file__), 'Qt5', 'plugins'))")"
if [[ ! -d "$QT_PLUGINS/platforms" ]]; then
    echo "ERROR: Qt platform plugins not found at $QT_PLUGINS" >&2
    exit 1
fi
# The plugins' own deps (libQt5XcbQpa, libQt5WaylandClient, libQt5DBus, ...)
# must resolve to PyQt5's bundled Qt, not the system qt5-base: a system copy
# lands at the bundle root, wins over the plugin RUNPATH via the bootloader's
# LD_LIBRARY_PATH, and fails against PyQt5's QtGui ("undefined symbol ...
# Qt_5_PRIVATE_API") so no platform plugin loads.
QT_LIB="$(dirname "$QT_PLUGINS")/lib"
export LD_LIBRARY_PATH="$QT_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "==> Cleaning previous build..."
rm -rf build/ dist/ wl-dictate.spec

echo "==> Building with PyInstaller..."
# Run PyInstaller as a module of the venv interpreter so it bundles the venv's
# site-packages (the pinned, CPU-only deps), not whatever is on PATH.
"$PY" -m PyInstaller \
    --onefile \
    --noconfirm \
    --name wl-dictate \
    --add-data "mic-on.png:." \
    --add-data "mic-off.png:." \
    --add-data "$QT_PLUGINS:PyQt5/Qt5/plugins" \
    --collect-all faster_whisper \
    --collect-all ctranslate2 \
    --collect-all onnxruntime \
    --collect-all onnx_asr \
    --collect-all sherpa_onnx \
    --collect-all sentencepiece \
    --collect-submodules tokenizers \
    --collect-submodules huggingface_hub \
    --collect-data sounddevice \
    --hidden-import scipy.signal \
    --exclude-module torch \
    --exclude-module cv2 \
    --exclude-module PIL \
    --exclude-module matplotlib \
    --exclude-module PyQt6 \
    --exclude-module pytest \
    --exclude-module tkinter \
    wl_dictate.py

echo ""
echo "==> Build complete!"
ls -lh dist/wl-dictate

# Guard: no Qt library may come from the system (see LD_LIBRARY_PATH above).
"$PY" - <<'EOF'
import sys
from PyInstaller.archive.readers import CArchiveReader

toc = CArchiveReader("dist/wl-dictate").toc
# typecode "n" = symlink into PyQt5/Qt5/lib (fine); only real files are stray.
stray = sorted(n for n, e in toc.items() if n.startswith("libQt5") and e[-1] != "n")
if stray:
    sys.exit(f"ERROR: system Qt libs bundled at the root: {stray}")
print("==> Qt libs all from PyQt5 (no system Qt at bundle root)")
EOF
(cd dist && sha256sum wl-dictate > wl-dictate.sha256)
echo ""
echo "Install with:"
echo "  sudo cp dist/wl-dictate /usr/local/bin/"
echo "  # or just run: ./dist/wl-dictate"
