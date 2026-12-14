#!/usr/bin/env bash
# Reproducible build of the Whisper add-on library (libwlwhisper.so):
# whisper.cpp + rust/wldictate-engines/whisper-shim, one shared object
# with ggml linked in statically, CUDA or CPU only.
#
#   utils/build_whisper_addon.sh [--cpu] [--out DIR]
#
# Environment:
#   WHISPER_SRC    whisper.cpp checkout        (default: <repo>/whisper.cpp)
#   CUDA_ARCHS     CMAKE_CUDA_ARCHITECTURES    (default: 75;80;86;89;90;120)
#   BUILD_DIR      cmake build tree            (default: $TMPDIR/wld-whisper-addon-<kind>)
#   JOBS           parallel jobs               (default: nproc)
#   ALLOW_OTHER_REV=1  build a whisper.cpp commit other than the pinned one
#
# Output (in --out, default <repo>/dist/whisper-addon):
#   whisper-cpp-<rev>-<cuda13|cpu>-linux-x86_64.tar.gz   (libwlwhisper.so at the root)
#   <same>.pin   version / archive_sha256 / lib_sha256 / sizes, read by the installer
#                (WLD_WHISPER_ADDON_ARCHIVE, rust/wldictate-engines/src/whisper_addon.rs)
#
# The CUDA build links libcudart/libcublas/libcublasLt dynamically
# (CUDA 13 runtime) and needs libcuda at load time. The CPU build needs
# no GPU libraries; it assumes AVX2 + FMA + F16C (x86-64-v3 CPUs).
# This script builds and packs only. It never uploads anything.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHIM="$ROOT/rust/wldictate-engines/whisper-shim"
# whisper.cpp commit the shim and the Rust parser were written and measured
# against (v1.7.6-162-gf7502dca).
PINNED_REV="f7502dca"
KIND=cuda
OUT="$ROOT/dist/whisper-addon"

while [ $# -gt 0 ]; do
    case "$1" in
        --cpu) KIND=cpu ;;
        --out) OUT="$2"; shift ;;
        -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

WHISPER_SRC="${WHISPER_SRC:-$ROOT/whisper.cpp}"
CUDA_ARCHS="${CUDA_ARCHS:-75;80;86;89;90;120}"
JOBS="${JOBS:-$(nproc)}"
BUILD_DIR="${BUILD_DIR:-${TMPDIR:-/tmp}/wld-whisper-addon-$KIND}"

die() { echo "error: $*" >&2; exit 1; }
command -v cmake >/dev/null || die "cmake not found"
[ -f "$WHISPER_SRC/include/whisper.h" ] || die "WHISPER_SRC=$WHISPER_SRC is not a whisper.cpp checkout"

REV="$(git -C "$WHISPER_SRC" rev-parse --short=8 HEAD 2>/dev/null || echo unknown)"
case "$REV" in
    "$PINNED_REV"*) ;;
    *) [ "${ALLOW_OTHER_REV:-0}" = 1 ] || die "whisper.cpp is at $REV, pinned is $PINNED_REV (ALLOW_OTHER_REV=1 to override)" ;;
esac

ARGS=(-DWHISPER_SRC="$WHISPER_SRC" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF)
if [ "$KIND" = cuda ]; then
    command -v nvcc >/dev/null || die "nvcc not found (CUDA 13 toolkit; or use --cpu)"
    CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')"
    # Fail early on an architecture this nvcc cannot target.
    for a in ${CUDA_ARCHS//;/ }; do
        nvcc --list-gpu-arch | grep -qx "compute_${a%%-*}" || die "nvcc cannot target sm_$a (have: $(nvcc --list-gpu-arch | tr '\n' ' '))"
    done
    ARGS+=(-DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCHS")
    TAG="cuda${CUDA_VER}"
else
    ARGS+=(-DGGML_CUDA=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=OFF)
    TAG=cpu
fi

echo ">> whisper.cpp $REV, $TAG${CUDA_ARCHS:+ (archs: $CUDA_ARCHS)}, build dir $BUILD_DIR"
cmake -S "$SHIM" -B "$BUILD_DIR" "${ARGS[@]}"
cmake --build "$BUILD_DIR" --target wlwhisper -j "$JOBS"

LIB="$BUILD_DIR/libwlwhisper.so"
[ -f "$LIB" ] || die "build produced no $LIB"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp "$LIB" "$STAGE/libwlwhisper.so"
strip --strip-unneeded "$STAGE/libwlwhisper.so"
chmod 755 "$STAGE/libwlwhisper.so"

NAME="whisper-cpp-${REV}-${TAG}-linux-x86_64"
mkdir -p "$OUT"
tar -C "$STAGE" --owner=0 --group=0 --numeric-owner --sort=name --mtime=@0 \
    -cf - libwlwhisper.so | gzip -n -9 > "$OUT/$NAME.tar.gz"
{
    echo "name=$NAME"
    echo "version=${REV}-${TAG}"
    echo "archive_sha256=$(sha256sum "$OUT/$NAME.tar.gz" | cut -d' ' -f1)"
    echo "archive_size=$(stat -c %s "$OUT/$NAME.tar.gz")"
    echo "lib_sha256=$(sha256sum "$STAGE/libwlwhisper.so" | cut -d' ' -f1)"
    echo "lib_size=$(stat -c %s "$STAGE/libwlwhisper.so")"
} > "$OUT/$NAME.tar.gz.pin"

NEEDED="$(readelf -d "$STAGE/libwlwhisper.so" | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p')"
# whisper.cpp and ggml must be inside the one library, not next to it.
if grep -Eq '^lib(whisper|ggml)' <<<"$NEEDED"; then
    die "libwlwhisper.so depends on separate whisper/ggml libraries: $(tr '\n' ' ' <<<"$NEEDED")"
fi
echo ">> needed libraries: $(tr '\n' ' ' <<<"$NEEDED")"
echo ">> wrote $OUT/$NAME.tar.gz"
cat "$OUT/$NAME.tar.gz.pin"
