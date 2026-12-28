# Changelog

## 1.3.0 (2026-12-28)

- Offer Standard and Nano Single separately for Linux ARMv6, ARM64 and x86-64. Both use the Alltag Wyoming voice ID.
- Reduce median latency on the original Raspberry Pi Zero W from 1,421 ms with Standard to 411 ms with Nano Single in a [short battery announcement test](docs/benchmark.md#rust-performance-across-devices).
- Enable SMLAD automatically on ARM32 hard-float. Use `--fp32` to compare with floating-point synthesis.
- Build each variant separately and verify its embedded weights before packaging.

## 1.2.0 (2026-12-26)

- Add an experimental ARMv6 hard-float package for the original Raspberry Pi Zero W running 32-bit Raspberry Pi OS.
- Use packed 4×4 FP32 projections and prefetch weights and inputs on ARMv6. In ten warm requests on a Pi Zero W, median latency dropped from 2.57 s to 1.94 s compared with the first ARMv6 build. See the [benchmark](docs/benchmark.md) for limitations.
- Report throughput to three decimal places in `bench-device.py` so measurements near real time are easier to compare.
- Ship three Linux binaries, vendored sources and matching checksums.

## 1.1.0 (2026-12-24)

### Speech and pronunciation

- Prevent clicks when voicing stops, including in “Der Filter wurde am Sonntag gewechselt.” This changes the waveform in all precision modes.
- Read German thousands separators, dates without a year and times with seconds.
- Keep ordinal expressions such as “im 1. Stock” together and expand € and CO₂ before phonetic transcription.

### Raspberry Pi and ARM64

- Select the INT8 audio head automatically on ARM64 with NEON and dot product support. Other CPUs use FP32. Use `--fp32` for floating-point synthesis or `--int8` to require hardware support.
- Add experimental `--int8-decoder` for six acoustic decoder projections alongside the INT8 audio head. Both benchmark tools accept all three flags.
- Package a Linux ARM64 build for 64-bit Raspberry Pi OS with a standalone latency benchmark.
- Pack ARM64 projection weights at startup and add the bias inside the NEON kernel.
- Use ARM64 NEON to interpolate spectral gains and mix four frequency bins at a time.

### Performance and benchmarks

- Speed up individual announcements with `--kerne 2`, precompute overlap normalization and reuse the fixed noise prefix in segments longer than four seconds.
- Schedule longer segments first with `--kerne 2` and share acoustic decoding when the second thread becomes available.
- Bound pitch-dependent buffers, reuse synthesis threads across both FFT stages and handle reflected edges for one-frame signals.
- Parallelize LayerNorm reductions and select AVX2/FMA kernels at runtime on supported x86-64 CPUs.
- Speed up spectral synthesis with batched gains and vectorized harmonic excitation. Small rounding differences can change individual PCM samples.
- Cache noise spectra in the Wyoming server to reduce warm response time. The cache uses up to about 4.7 MB of spectrum data.
- Report first audio and complete response latency for different sentence counts in the benchmark.
## 1.0.0

First public release of Vivian TTS.

- Generate German WAV files offline or serve Home Assistant over Wyoming with the embedded Alltag voice.
- Synthesize two segments in parallel and use SIMD where the CPU supports it.
- Expand German numbers, times, temperatures and percentages before phonetic transcription.
- Include a model fine-tuned on 1,998 synthetic recordings and an adapted Paradee audio head.
- Train the acoustic network and adapter on the CPU, export INT8 weights and build a separate Rust executable.
- Compare outputs with the Python reference and inspect phoneme inventories for other languages.
- Build a Linux x86-64 package and a source archive with vendored Rust dependencies and SHA-256 checksums.

### Migrating from development builds

Remove `--hauch` from scripts. In Home Assistant, omit the voice option or replace `de_DE-vivian-hauch` with `de_DE-vivian-alltag`. The trainer accepts only Alltag recordings and single-voice initial weights.
