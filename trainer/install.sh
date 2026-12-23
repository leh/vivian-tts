#!/bin/sh
# Install training dependencies in their own environment. Run from the repository root.
set -eu
python3 -m venv .venv-trainer
py=.venv-trainer/bin/python
if [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ]; then
    # Select the CPU builds explicitly. Resolve other dependencies from PyPI.
    "$py" -m pip install --only-binary=:all: --no-deps \
        --index-url https://download.pytorch.org/whl/cpu \
        torch==2.9.1 torchaudio==2.9.1
fi
"$py" -m pip install --only-binary=:all: -r trainer/requirements.txt
"$py" -m pip check
