#!/usr/bin/env bash
# Fast debug builds with the Cranelift codegen backend (nightly, opt-in).
#
# Usage: utils/cargo_cranelift.sh build -p wl-dictate      (any cargo subcommand)
#
# The system (Arch) stable toolchain stays the default. This uses a separate
# rustup install (RUSTUP_HOME below) with nightly + rustc-codegen-cranelift-preview:
#   RUSTUP_HOME=~/.local/share/rustup CARGO_HOME=~/.local/share/rustup-cargo \
#     sh rustup-init.sh -y --no-modify-path --profile minimal \
#     --default-toolchain nightly -c rustc-codegen-cranelift-preview
# Dev profile only: Cranelift output is slower at run time; never ship it.
# Builds go to rust/target-cranelift so they do not evict the LLVM artifacts. [PA]
set -euo pipefail

RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.local/share/rustup}"
TOOLCHAIN="$RUSTUP_HOME/toolchains/nightly-x86_64-unknown-linux-gnu/bin"
RUST_DIR="$(cd "$(dirname "$0")/../rust" && pwd)"

if [[ ! -x "$TOOLCHAIN/cargo" ]]; then
    echo "cargo_cranelift: no nightly toolchain at $TOOLCHAIN (see header for install)" >&2
    exit 2
fi

# Call the toolchain binaries directly: the PATH rustc is the system stable one.
export RUSTC="$TOOLCHAIN/rustc" RUSTDOC="$TOOLCHAIN/rustdoc"
export CARGO_PROFILE_DEV_CODEGEN_BACKEND=cranelift
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$RUST_DIR/target-cranelift}"
cd "$RUST_DIR"
exec "$TOOLCHAIN/cargo" -Zcodegen-backend "$@"
