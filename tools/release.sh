#!/bin/sh
# Run in a clean Git checkout on x86-64 Linux.
set -eu
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml","rb"))["package"]["version"])')
if [ "${1:-}" != "v$version" ]; then
    echo "Tag does not match Cargo.toml. Expected v$version." >&2
    exit 1
fi
test "$(uname -s)-$(uname -m)" = Linux-x86_64
git diff --exit-code HEAD -- .
mkdir -p target dist
stage=$(mktemp -d "$PWD/target/release.XXXXXX")
trap 'rm -rf "$stage"' EXIT
name=Vivian-$version
src="$stage/$name"
mkdir -p "$src" "$stage/out" "$stage/test"

# Archive committed files only. Exclude local settings and CI credentials.
git archive --format=tar --output="$stage/checkout.tar" HEAD
tar -xf "$stage/checkout.tar" -C "$src"
(
    cd "$src"
    mkdir -p .cargo
    cargo vendor --locked --versioned-dirs vendor > .cargo/sources.toml
    mv .cargo/sources.toml .cargo/config.toml
)
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
    -czf "$stage/out/$name-Source.tar.gz" -C "$stage" "$name"

# Build from the source distribution with an empty Cargo cache.
tar -xzf "$stage/out/$name-Source.tar.gz" -C "$stage/test"
export ZIG="$PWD/.cross/ziglang/zig"
export ZIG_GLOBAL_CACHE_DIR="$PWD/.zig-cache"
export CARGO_HOME="$stage/empty-cargo"
check_model() (
set -eu
model=$1
suffix=$2
build=$3
testdir="$stage/test/$model"
mkdir "$testdir"
for arch in armv6 aarch64 x86_64; do
    archive="$name$suffix-Linux-$arch.tar.gz"
    (
        cd "$stage/test/$name"
        . ./tools/linux-target.sh
        sh tools/linux.sh "$arch" "$model"
        sh tools/package.sh "$build/$target/release/vivian" "$stage/out/$archive" "$arch"
    )
    (cd "$stage/out" && sha256sum -c "$archive.sha256")
    mkdir "$testdir/$arch"
    tar -xzf "$stage/out/$archive" -C "$testdir/$arch"
    for file in vivian LICENSE LICENSE-Paradee NOTICE LIZENZEN.txt README.md pruefen.sh bench-device.py; do
        test -s "$testdir/$arch/Vivian/$file"
    done
done
zero="$testdir/armv6/Vivian/vivian"
LC_ALL=C readelf -h "$zero" | grep -q 'Machine:.*ARM'
LC_ALL=C readelf -l "$zero" | grep -q '/lib/ld-linux-armhf.so.3'
LC_ALL=C readelf -A "$zero" | grep -q 'Tag_CPU_arch: v6$'
arm="$testdir/aarch64/Vivian/vivian"
LC_ALL=C readelf -h "$arm" | grep -q AArch64
# Check the load segments on systems with 16 KiB pages.
readelf -lW "$arm" | awk '/^  LOAD / {print $NF}' | python3 -c '
import sys
alignments = [int(value, 16) for value in sys.stdin]
assert alignments and min(alignments) >= 16384, alignments
'
bin="$testdir/x86_64/Vivian/vivian"
test "$("$bin" --version)" = "vivian $version"
sh "$testdir/x86_64/Vivian/pruefen.sh"
# Check the server with the system library and a separate Wyoming client.
PYTHONPATH="$PWD/referenz/Vivian-HA" PYTHONDONTWRITEBYTECODE=1 \
    "${PYTHON:-.venv/bin/python}" tools/bench.py "$bin" 2 check
)
check_model standard "" target
check_model nano-single "-Nano-Single" target/nano-single-release/target
(
    cd "$stage/out"
    sha256sum "$name-Source.tar.gz" > "$name-Source.tar.gz.sha256"
    sha256sum -c "$name-Source.tar.gz.sha256"
)
mkdir -p "dist/v$version"
cp "$stage/out/"* "dist/v$version/"
