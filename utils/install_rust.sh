#!/usr/bin/env bash
# Install dist/wl-dictate (from utils/build_rust.sh). No sudo.
#
#   utils/install_rust.sh                 # -> ~/.local/bin/wl-dictate
#   PREFIX=/opt/wl utils/install_rust.sh  # -> /opt/wl/bin/wl-dictate
#
# Does not touch systemd units. Service: see README "Rust build (preview)".
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:-$ROOT/dist/wl-dictate}"
PREFIX="${PREFIX:-$HOME/.local}"
DEST="$PREFIX/bin"

[[ -x $SRC ]] || { echo "ERROR: $SRC not found: run utils/build_rust.sh" >&2; exit 1; }
if [[ -f $SRC.sha256 ]]; then
    (cd "$(dirname "$SRC")" && sha256sum -c --quiet "$(basename "$SRC").sha256") \
        || { echo "ERROR: $SRC does not match its .sha256" >&2; exit 1; }
fi
mkdir -p "$DEST"
# Install via temp + rename: replacing a running binary in place fails (ETXTBSY).
install -m 0755 "$SRC" "$DEST/.wl-dictate.new"
mv -f "$DEST/.wl-dictate.new" "$DEST/wl-dictate"
echo "installed $DEST/wl-dictate"
case ":$PATH:" in *":$DEST:"*) ;; *) echo "note: $DEST is not on PATH" ;; esac
