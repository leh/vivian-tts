#!/bin/sh
set -eu
arch=${1:-x86_64}
. ./tools/linux-target.sh
case "$arch" in
    x86_64) export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$PWD/tools/link-linux" ;;
    aarch64) export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$PWD/tools/link-linux" ;;
    armv6) export CARGO_TARGET_ARM_UNKNOWN_LINUX_GNUEABIHF_LINKER="$PWD/tools/link-linux" ;;
esac
export VIVIAN_LINUX_ARCH="$arch"
export ZIG="${ZIG:-$PWD/.cross/ziglang/zig}"
export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-$PWD/.zig-cache}"
case "${2:-standard}" in
    standard) manifest=Cargo.toml; weights=assets/model.bin ;;
    nano-single)
        # Keep the second model in its own Cargo target directory.
        build=target/nano-single-release
        mkdir -p "$build/assets"
        cp Cargo.toml Cargo.lock "$build/"
        cp -R src "$build/"
        cp assets/noise.bin assets/nano-single/meta.json assets/nano-single/model.bin "$build/assets/"
        manifest="$build/Cargo.toml"
        weights=assets/nano-single/model.bin ;;
    *) echo "Unknown model: $2" >&2; exit 2 ;;
esac
out=$(dirname "$manifest")/target
cargo build --manifest-path "$manifest" --target-dir "$out" --release --locked --offline --target "$target"
python3 - "$out/$target/release/vivian" "$weights" <<'PYTHON'
import sys
from pathlib import Path
binary, weights = map(Path, sys.argv[1:])
if weights.read_bytes() not in binary.read_bytes():
    raise SystemExit(f"{binary} does not contain {weights}")
PYTHON
