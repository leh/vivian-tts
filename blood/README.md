# Vivian in Blood

This experimental CLI speaks short German announcements offline. It produces mono
16-bit PCM WAV files at 24 kHz. Inference, source generation, FFT, overlap-add
and loudness normalization run in Blood. A small C adapter calls eSpeak NG for
pronunciation. The CLI runs independently of Rust and Python.

## Build and speak

Install [Blood](https://github.com/anomalyco/blood) 0.0.25, a C compiler and
eSpeak NG with German voice data. On Debian the runtime packages are
`libespeak-ng1` and `espeak-ng-data`. On macOS use `brew install espeak-ng`.
If the library is outside the loader search path, set `VIVIAN_ESPEAK` to the
absolute path of the shared library and `VIVIAN_DATA` to the parent directory
of `espeak-ng-data`. The repository's `tools/env.sh` also works with the
Python reference environment when sourced from the repository root.

From the repository root run

```sh
cd blood
blood check
blood test
blood lint
blood build -o vivian
./vivian -o ansage.wav 'Guten Morgen. Draußen sind es −3,5 °C.'
```

Choose a fresh output filename. The first build fetches the locked Blood audio
package. The CLI reads `meta.json`, `model.bin` and `noise.bin` from
`assets` or `../assets` relative to the working directory. Set
`VIVIAN_ASSETS` to use another trusted Vivian model directory. Standard and
Nano models with one or two spectra per frame are detected from their weights.
Only the standard model is included. The INT8 weights expand to FP32 on load.
Dense projections use four-lane SIMD with a scalar tail.

## Compare with Rust

Build the Rust CLI from the repository root and use Python 3 for the comparison.

```sh
cargo build --locked --release
python3 blood/compare.py
```

For Nano, set `VIVIAN_ASSETS` and pass a matching Rust executable as the first
argument. Rust embeds its own weights at build time. Use the same eSpeak NG
library and data for both programs.

The check covers 24 reference sentences and six additional announcements.
It checks format, length and non-silent output, then compares the energy of
the Rust FP32 signal to the energy of the sample differences. A signal-to-error
ratio below 40 dB fails this regression check. This threshold is a numerical
guard, not a listening test. Each measurement includes startup and WAV output.
The median covers different sentences and is unsuitable for estimating warm
server latency.

## Scope

The CLI accepts up to 4,800 input bytes, 32 sentences and 250 phoneme and
separator tokens per sentence. It handles common decimal values, percentages,
temperatures and HH:MM times. Spell out dates, ordinals and other units.
Long clauses need manual splitting. Wyoming, streaming and the optimized
Rust INT8 kernels are outside this prototype.

Tested on macOS ARM64. Blood 0.0.25 lists Linux ARM64 as a target. The original
ARMv6 Raspberry Pi Zero W is unsupported.

See [NOTICE](../NOTICE), [code license](../LICENSE) and
[model license](../LICENSE-Paradee).
