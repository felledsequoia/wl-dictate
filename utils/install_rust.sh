#!/usr/bin/env bash
# Install dist/wl-dictate and dist/wl-dictate-toggle (from utils/build_rust.sh). No sudo.
#
#   utils/install_rust.sh                 # -> ~/.local/bin/wl-dictate
#   PREFIX=/opt/wl utils/install_rust.sh  # -> /opt/wl/bin/wl-dictate
#
# If the systemd user unit is already installed, it is refreshed from
# systemd/wl-dictate.service (old copy kept as .bak; drop-ins untouched) and
# re-enabled so its WantedBy target follows the repo. The service is not
# restarted. No unit installed: nothing to do (see README "Run as a service").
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
TOGGLE="$(dirname "$SRC")/wl-dictate-toggle"
if [[ -x $TOGGLE ]]; then
    install -m 0755 "$TOGGLE" "$DEST/.wl-dictate-toggle.new"
    mv -f "$DEST/.wl-dictate-toggle.new" "$DEST/wl-dictate-toggle"
    echo "installed $DEST/wl-dictate-toggle"
fi
case ":$PATH:" in *":$DEST:"*) ;; *) echo "note: $DEST is not on PATH" ;; esac

# --- systemd user unit -------------------------------------------------------
UNIT_SRC="$ROOT/systemd/wl-dictate.service"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT="$UNIT_DIR/wl-dictate.service"
refresh_unit() {
    [[ -f $UNIT && -f $UNIT_SRC ]] || return 0
    if cmp -s "$UNIT_SRC" "$UNIT"; then
        echo "service unit up to date"
        return 0
    fi
    cp -f "$UNIT" "$UNIT.bak"
    install -m 0644 "$UNIT_SRC" "$UNIT"
    echo "refreshed $UNIT (old copy: $UNIT.bak)"
    command -v systemctl >/dev/null && systemctl --user daemon-reload 2>/dev/null || {
        echo "note: run 'systemctl --user daemon-reload'"
        return 0
    }
    # Re-enable: moves the WantedBy link (old units used default.target, which
    # starts before the compositor exists).
    if systemctl --user is-enabled -q wl-dictate.service 2>/dev/null; then
        systemctl --user reenable -q wl-dictate.service
        echo "re-enabled wl-dictate.service"
    fi
    [[ $DEST == "$HOME/.local/bin" ]] \
        || echo "note: the unit runs ~/.local/bin/wl-dictate; override ExecStart with 'systemctl --user edit wl-dictate.service'"
}
refresh_unit
