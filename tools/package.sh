#!/bin/sh
# Package the Linux binary. Release CI verifies the contents.
set -eu
mkdir -p target
stage=$(mktemp -d target/paket.XXXXXX)
trap 'rm -rf "$stage"' EXIT
cp "$1" "$stage/vivian"
cp docs/installation.md "$stage/README.md"
cp tools/pruefen.sh tools/bench-device.py LICENSE LICENSE-Paradee NOTICE "$stage/"
arch=${3:-x86_64}
python3 tools/licenses.py "$stage/LIZENZEN.txt" "$arch-unknown-linux-gnu"
archive=${2:-dist/Vivian-Linux-$arch.tar.gz}
mkdir -p "$(dirname "$archive")"
python3 tools/pack.py "$stage" "$archive"
cd "$(dirname "$archive")"
name=$(basename "$archive")
if command -v sha256sum >/dev/null; then sha256sum "$name"; else shasum -a 256 "$name"; fi > "$name.sha256"
