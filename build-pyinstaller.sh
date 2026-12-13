#!/usr/bin/env bash
# Build wl-dictate into single-file binaries with PyInstaller.
#
#   ./build-pyinstaller.sh          # both: dist/wl-dictate (GPU) and dist/wl-dictate-cpu
#   ./build-pyinstaller.sh gpu      # only the GPU binary
#   ./build-pyinstaller.sh cpu      # only the CPU binary
#
# The build uses the project's .venv (versions pinned in uv.lock), not the
# system Python, so it is reproducible. What goes in each binary is decided
# in scripts/wl-dictate.spec.
set -euo pipefail

cd "$(dirname "$0")"

VENV="${VENV:-.venv}"
PY="$VENV/bin/python"
if [[ $# -eq 0 ]]; then FLAVORS=(gpu cpu); else FLAVORS=("$@"); fi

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

rm -rf build/
mkdir -p dist

for flavor in "${FLAVORS[@]}"; do
    case "$flavor" in
        gpu) name=wl-dictate ;;
        cpu) name=wl-dictate-cpu ;;
        *) echo "ERROR: unknown flavor '$flavor' (use gpu or cpu)" >&2; exit 1 ;;
    esac
    echo "==> Building $name ($flavor)"
    rm -f "dist/$name" "dist/$name.sha256"
    WL_DICTATE_FLAVOR="$flavor" "$PY" -m PyInstaller --noconfirm --clean \
        --distpath dist --workpath "build/$flavor" scripts/wl-dictate.spec

    # Guards: no system Qt at the bundle root, no CUDA toolkit libraries,
    # and the CUDA provider only in the GPU build.
    "$PY" - "dist/$name" "$flavor" <<'EOF'
import sys
from PyInstaller.archive.readers import CArchiveReader

path, flavor = sys.argv[1], sys.argv[2]
toc = CArchiveReader(path).toc
# typecode "n" = symlink into PyQt5/Qt5/lib (fine); only real files are stray.
stray = sorted(n for n, e in toc.items() if n.startswith("libQt5") and e[-1] != "n")
if stray:
    sys.exit(f"ERROR: system Qt libs bundled at the root: {stray}")
cuda_prefixes = ("libcublas", "libcudnn", "libcurand", "libcudart")
cuda = sorted(n for n in toc if n.split("/")[-1].startswith(cuda_prefixes))
if cuda:
    sys.exit(f"ERROR: CUDA toolkit libraries bundled: {cuda}")
has_cuda_ep = any(n.endswith("libonnxruntime_providers_cuda.so") for n in toc)
if has_cuda_ep != (flavor == "gpu"):
    sys.exit(f"ERROR: CUDA provider present={has_cuda_ep} in a {flavor} build")
print(f"==> {path}: checks passed")
EOF
    (cd dist && sha256sum "$name" > "$name.sha256")
    ls -lh "dist/$name"
done

echo ""
echo "Install with:  sudo cp dist/wl-dictate /usr/local/bin/   (or dist/wl-dictate-cpu)"
