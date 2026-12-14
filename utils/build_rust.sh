#!/usr/bin/env bash
# Build the Rust wl-dictate binary (release profile, stripped) into dist/.
#
#   utils/build_rust.sh            # -> dist/wl-dictate (+ .sha256)
#
# build.rs embeds ONNX Runtime 1.32.0 (GPU build) from a `capi/` directory
# (WLD_ORT_CAPI). Lookup order, no Python venv required:
#   1. $WLD_ORT_CAPI, if set
#   2. cache: ${XDG_CACHE_HOME:-~/.cache}/wl-dictate/onnxruntime-gpu-1.32.0/capi
#   3. download the pinned onnxruntime-gpu wheel from PyPI, verify sha256,
#      extract the two libraries build.rs needs into the cache.
# Also builds dist/wl-dictate-toggle (std-only key-bind client, rust/wl-dictate-toggle).
# Env: CARGO_TARGET_DIR (default rust/target), WLD_MAX_MB (size cap, default 90),
#      WLD_SKIP_SMOKE=1 (skip running the binary).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ORT_VERSION=1.32.0
WHEEL=onnxruntime_gpu-1.32.0-cp312-cp312-manylinux_2_28_x86_64.whl
WHEEL_URL=https://files.pythonhosted.org/packages/ce/8b/c48e90baf9b9389c4c709dae202938e03a01c7ffc792888bafcf60e9a6b6/$WHEEL
WHEEL_SHA256=09637f3e38a1addc308dec5ef825a36eeb786e9615f45ec76aa29909df5cdd36
ORT_FILES=("libonnxruntime.so.$ORT_VERSION" libonnxruntime_providers_shared.so)
NAME=wl-dictate
MAX_MB="${WLD_MAX_MB:-90}"

die() { echo "ERROR: $*" >&2; exit 1; }
have_ort() { local d=$1 f; for f in "${ORT_FILES[@]}"; do [[ -f $d/$f ]] || return 1; done; }

command -v cargo >/dev/null || die "cargo not found (install rust)"

fetch_ort() {
    local cache="${XDG_CACHE_HOME:-$HOME/.cache}/wl-dictate/onnxruntime-gpu-$ORT_VERSION"
    if have_ort "$cache/capi"; then echo "$cache/capi"; return; fi
    command -v curl >/dev/null || die "curl needed to fetch $WHEEL"
    command -v unzip >/dev/null || die "unzip needed to extract $WHEEL"
    mkdir -p "$cache"
    local tmp; tmp="$(mktemp -d "$cache/dl.XXXXXX")"
    echo "==> downloading $WHEEL (~240 MB, once)" >&2
    curl -fL --retry 3 --connect-timeout 15 -o "$tmp/$WHEEL" "$WHEEL_URL" >&2
    echo "$WHEEL_SHA256  $tmp/$WHEEL" | sha256sum -c --quiet - || die "sha256 mismatch for $WHEEL"
    mkdir -p "$tmp/capi"
    local f
    for f in "${ORT_FILES[@]}"; do
        unzip -q -j "$tmp/$WHEEL" "onnxruntime/capi/$f" -d "$tmp/capi"
    done
    rm -rf "$cache/capi"; mv "$tmp/capi" "$cache/capi"; rm -rf "$tmp"
    echo "$cache/capi"
}

if [[ -n "${WLD_ORT_CAPI:-}" ]]; then
    have_ort "$WLD_ORT_CAPI" || die "WLD_ORT_CAPI=$WLD_ORT_CAPI lacks ${ORT_FILES[*]}"
else
    WLD_ORT_CAPI="$(fetch_ort)"
fi
export WLD_ORT_CAPI
echo "==> ONNX Runtime capi: $WLD_ORT_CAPI"

# Reproducibility: pinned lockfile, no embedded build paths.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/rust/target}"
export RUSTFLAGS="${RUSTFLAGS:-} --remap-path-prefix=$ROOT=. --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo"
echo "==> cargo build --release --locked -p wl-dictate"
start=$SECONDS
cargo build --release --locked --manifest-path rust/Cargo.toml -p wl-dictate
echo "==> built in $((SECONDS - start)) s"

BIN="$CARGO_TARGET_DIR/release/$NAME"
[[ -x $BIN ]] || die "$BIN missing"
mkdir -p dist
rm -f "dist/$NAME" "dist/$NAME.sha256"
cp "$BIN" "dist/$NAME"
strip --strip-unneeded "dist/$NAME" 2>/dev/null || true   # profile already strips

# Guards: size cap, no leaked paths/venv, ORT embedded.
bytes=$(stat -c %s "dist/$NAME")
(( bytes <= MAX_MB * 1024 * 1024 )) || die "dist/$NAME is $((bytes / 1048576)) MB, over the ${MAX_MB} MB cap (WLD_MAX_MB)"
(( bytes >= 10 * 1024 * 1024 )) || die "dist/$NAME is only $((bytes / 1048576)) MB: ONNX Runtime not embedded?"
if grep -aqF "$ROOT" "dist/$NAME"; then die "build path $ROOT leaked into the binary"; fi
if ldd "dist/$NAME" | grep -qE 'libonnxruntime|libQt5|libpython'; then
    die "binary links libonnxruntime/Qt/Python dynamically"
fi

if [[ -z "${WLD_SKIP_SMOKE:-}" ]]; then
    echo "==> smoke: --help"
    "dist/$NAME" --help >/dev/null || die "--help failed"
    echo "==> smoke: --check-models --json"
    out="$(HOME="$(mktemp -d)" "dist/$NAME" --check-models --json)" || true
    [[ $out == \{*\} ]] || die "--check-models --json did not print a JSON object: $out"
    echo "==> smoke: --devices"
    "dist/$NAME" --devices >/dev/null || die "--devices failed"
fi

echo "==> cargo build --release --locked -p wl-dictate-toggle"
cargo build --release --locked --manifest-path rust/wl-dictate-toggle/Cargo.toml \
    --target-dir "$CARGO_TARGET_DIR/toggle"
rm -f "dist/wl-dictate-toggle"
cp "$CARGO_TARGET_DIR/toggle/release/wl-dictate-toggle" "dist/wl-dictate-toggle"

(cd dist && sha256sum "$NAME" > "$NAME.sha256" && sha256sum wl-dictate-toggle > wl-dictate-toggle.sha256)
ls -lh "dist/$NAME" "dist/wl-dictate-toggle"
echo "==> $ROOT/dist/$NAME: checks passed"
echo "Install with:  utils/install_rust.sh"
