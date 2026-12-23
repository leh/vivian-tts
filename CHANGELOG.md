# Changelog

## 1.0.0

First Rust release of Vivian, using the German voice model from Vivian-HA 1.2.

- Generate speech in two styles, Alltag and lightly voiced Hauch, with a shared loudness target.
- Write WAV files offline or serve Home Assistant over Wyoming.
- Synthesize two segments in parallel and use SIMD where the CPU supports it.
- Train the acoustic network and adapter on the CPU, export INT8 weights and build a separate Rust voice.
- Compare outputs with the Python reference and inspect phoneme inventories for other languages.
- Build a Linux x86-64 package and a source archive with vendored Rust dependencies and SHA-256 checksums.
