#!/bin/sh
set -eu
. ./tools/env.sh
"$PYTHON" tools/export.py --check
printf '%s\n' 'The bathroom window is still open.' | "$PYTHON" tools/inventar.py en-us --json > target/inventar.json
"$PYTHON" -c 'import json; missing = json.load(open("target/inventar.json"))["missing"]; assert "θ" in missing and "ð" in missing'
cargo test --locked --release -- --include-ignored
cargo build --locked --release
bin=target/release/vivian
"$PYTHON" tools/features.py "$bin"
"$PYTHON" tools/bench.py "$bin" 2 check
"$PYTHON" tools/compare.py "$bin" target/hoerproben
