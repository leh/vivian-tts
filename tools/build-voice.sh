#!/bin/sh
# Compile a trained voice separately, without changing the shipped model or binary.
set -eu
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ] || [ ! -d "$1/assets" ]; then
    echo "Usage: sh tools/build-voice.sh RUN_DIRECTORY [armv6]" >&2
    exit 2
fi
run=$(cd "$1" && pwd)
if [ -e "$run/vivian" ]; then
    echo "$run/vivian already exists." >&2
    exit 1
fi
mkdir -p target
stage=$(mktemp -d "$PWD/target/voice.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/assets"
cp "$run"/assets/meta.json "$run"/assets/model.bin "$run"/assets/noise.bin "$stage/assets/"
cp -R src Cargo.toml Cargo.lock "$stage/"
if [ "${2:-}" = armv6 ]; then
    export VIVIAN_LINUX_ARCH=armv6
    export ZIG="${ZIG:-$PWD/.cross/ziglang/zig}"
    export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-$PWD/.zig-cache}"
    export CARGO_TARGET_ARM_UNKNOWN_LINUX_GNUEABIHF_LINKER="$PWD/tools/link-linux"
    export CARGO_BUILD_TARGET=arm-unknown-linux-gnueabihf
elif [ "$#" -eq 2 ]; then
    echo "Unsupported target: $2" >&2
    exit 2
fi
cargo build --manifest-path "$stage/Cargo.toml" --target-dir "$stage/target" --release --locked
cp -n "$stage/target/${CARGO_BUILD_TARGET:+$CARGO_BUILD_TARGET/}release/vivian" "$run/vivian"
echo "Built $run/vivian"
