#!/bin/sh
# Run only in a disposable Debian CI container.
set -eu
test "$(uname -m)" = x86_64
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    git gcc libc6-dev python3-venv libespeak-ng1 espeak-ng-data libsndfile1 libgomp1
rustup component add clippy rustfmt
rustup target add aarch64-unknown-linux-gnu arm-unknown-linux-gnueabihf
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: numpy==2.4.6 -r referenz/Vivian-HA/requirements.txt
.venv/bin/python -m pip install --only-binary=:all: --target .cross ziglang==0.13.0
sh trainer/install.sh
