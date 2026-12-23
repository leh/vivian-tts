#!/bin/sh
# Package the Linux binary. Release CI verifies the contents.
set -eu
mkdir -p target
stage=$(mktemp -d target/paket.XXXXXX)
trap 'rm -rf "$stage"' EXIT
cp "$1" "$stage/vivian"
cp docs/installation.md "$stage/README.md"
cp tools/pruefen.sh LICENSE LICENSE-Paradee NOTICE "$stage/"
python3 tools/licenses.py "$stage/LIZENZEN.txt"
archive=${2:-dist/Vivian-Linux-x86_64.tar.gz}
mkdir -p "$(dirname "$archive")"
python3 tools/pack.py "$stage" "$archive"
cd "$(dirname "$archive")"
name=$(basename "$archive")
if command -v sha256sum >/dev/null; then sha256sum "$name"; else shasum -a 256 "$name"; fi > "$name.sha256"
