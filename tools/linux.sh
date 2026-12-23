#!/bin/sh
set -eu
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$PWD/tools/link-linux"
cargo build --release --locked --offline --target x86_64-unknown-linux-gnu
