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
cargo build --release --locked --offline --target "$target"
