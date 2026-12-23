#!/bin/sh
set -eu
arch=${1:-x86_64}
case "$arch" in
    x86_64) export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$PWD/tools/link-linux" ;;
    aarch64) export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER="$PWD/tools/link-linux" ;;
    *) echo "Unsupported target: $arch" >&2; exit 1 ;;
esac
export VIVIAN_LINUX_ARCH="$arch"
cargo build --release --locked --offline --target "$arch-unknown-linux-gnu"
