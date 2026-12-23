#!/bin/sh
# Compile a trained voice separately, without changing the shipped model or binary.
set -eu
if [ "$#" -ne 1 ] || [ ! -d "$1/assets" ]; then
    echo "Usage: sh tools/build-voice.sh RUN_DIRECTORY" >&2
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
cargo build --manifest-path "$stage/Cargo.toml" --target-dir "$stage/target" --release --locked
cp -n "$stage/target/release/vivian" "$run/vivian"
echo "Built $run/vivian"
