#!/bin/sh
# For Python reference tests. The Rust runtime uses system eSpeak NG by default.
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD/referenz/Vivian-HA"
if [ -z "${PYTHON:-}" ]; then
    if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; else PYTHON=python3; fi
fi
VIVIAN_ESPEAK=$("$PYTHON" -c 'import espeakng_loader as e; print(e.get_library_path())')
VIVIAN_DATA=$("$PYTHON" -c 'import espeakng_loader as e; print(e.get_data_path())')
export VIVIAN_ESPEAK VIVIAN_DATA
