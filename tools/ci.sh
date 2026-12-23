#!/bin/sh
# GitLab and GitHub share this test and release script.
set -eu
cargo fmt --all --check
cargo clippy --locked --release --all-targets -- -D warnings
sh tools/check.sh
if [ -x .venv-trainer/bin/python ]; then
    .venv-trainer/bin/python -B -m unittest -v trainer.test_trainer
fi
if [ -n "${1:-}" ]; then
    sh tools/release.sh "$1"
fi
