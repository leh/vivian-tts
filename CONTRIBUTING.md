# Contributing to Vivian

Small, reproducible examples are especially helpful. For a pronunciation issue, include the text you typed and the pronunciation you expected. Mention your operating system, CPU, Vivian version and eSpeak NG version. Replace real names, addresses and appointments with fictional examples.

## Run the Rust tests

Use a current stable Rust toolchain with Cargo, rustfmt and Clippy, plus a C linker. Synthesis also needs eSpeak NG and its German data. See the [installation guide](docs/installation.md) for system packages.

```sh
cargo fmt --all --check
cargo clippy --locked --release --all-targets -- -D warnings
cargo test --locked --release
cargo build --locked --release
./target/release/vivian -o test.wav 'Soll ich die Markise einfahren?'
```

Two numerical tests are skipped here. The full reference check below generates their input vectors.

## Compare with the Python reference

Use Python 3.11 or later with `venv`. Run these commands from the project root.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r referenz/Vivian-HA/requirements.txt
sh tools/ci.sh
```

Set `PYTHON` to select an existing reference interpreter. The script checks the exported assets, generates layer vectors, compares phoneme features and full WAV outputs, and starts a temporary Wyoming server on a free loopback port. It needs no running Home Assistant installation and never plays audio. Comparison files go to `target/hoerproben/`.

## Test the optional trainer

Use Python 3.11 or 3.12. The [training guide](docs/training.md) lists system packages and explains the corpus format.

```sh
sh trainer/install.sh
.venv-trainer/bin/python -B -m unittest -v trainer.test_trainer
```

The tests create a small synthetic corpus, train and export a voice, build a separate Rust binary and check its audio against Python. Once `.venv-trainer` is installed, `sh tools/ci.sh` also runs these tests. The hosted CI configuration installs both Python environments.

## Find the right code

| Task | Starting point |
| --- | --- |
| Numbers and pronunciation | [src/text.rs](src/text.rs) and the rules in [assets/meta.json](assets/meta.json) |
| Durations, pitch, adapter and audio head | [src/model.rs](src/model.rs) |
| Excitation, FFT, loudness and PCM | [src/audio.rs](src/audio.rs) |
| Wyoming and voice selection | [src/server.rs](src/server.rs) |
| WAV, CLI and parallel synthesis | [src/main.rs](src/main.rs) |
| Corpus loading and alignment | [trainer/data.py](trainer/data.py) and [trainer/alignment.py](trainer/alignment.py) |
| Training and quantization | [trainer/train.py](trainer/train.py) and [trainer/checkpoint.py](trainer/checkpoint.py) |

The [reference directory](referenz/) contains the Python implementation, the current Alltag model and the original text lists. Keep this baseline intact when investigating a failing test. The exporter reads its dictionaries and model. Run `.venv/bin/python tools/export.py --check` to verify the assets byte for byte. Running the exporter without `--check` replaces the files in `assets/` with the reference export.

For a new voice, use a separate run directory. Document the source of the data, permissions and expected differences. See [Porting to another language](docs/language-porting.md) for the model interfaces.

## Before opening a pull or merge request

- Add a small test for the changed behavior. Use training and development texts while tuning. Save the held-out texts for the final evaluation.
- When changing sound, compare the same message before and after the change. Describe any intended changes in pronunciation or level.
- For optimizations, include the [benchmark procedure](docs/benchmark.md), CPU, memory use and before-and-after results.
- Review your file list. Keep private recordings, manifests, checkpoints, environments and release packages out of the contribution. The short Alltag sample in `examples/` is intentionally versioned.

By contributing, you agree to share your work under the [license applicable to that component](NOTICE). Only submit material you have the right to redistribute.
