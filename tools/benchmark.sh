#!/bin/sh
set -eu
. ./tools/env.sh
bin=${1:-target/release/vivian}
for k in 1 2; do
  for b in "$bin" python; do
    nice -n 15 taskset -c "0-$((k-1))" "$PYTHON" tools/bench.py "$b" "$k"
  done
done
