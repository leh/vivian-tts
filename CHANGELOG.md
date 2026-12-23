# Changelog

## Unreleased

- Update the embedded Alltag voice and Python reference with weights fine-tuned on 1,998 synthetic recordings, including an adapted Paradee audio head. Refresh the WAV example.
- Correct German compound boundaries, vowels and stress for Esstisch, Wohnungstür, Viertelstunde, Terrassentür, Südseite and Ladestand. Retain the preferred original pronunciations of Haltestelle and Spülmaschine.
- Recover the German vowel in words such as “durch” when eSpeak NG 1.51 returns a placeholder in IPA and identifies the sound as UR in its native format.
- Keep Alltag as the only voice in the CLI, Wyoming, Python reference, trainer and model assets. Remove the second voice embedding and its adapter input.
- Remove `--hauch` from existing scripts. In Home Assistant, omit the voice option or replace `de_DE-vivian-hauch` with `de_DE-vivian-alltag`. Requests for the old voice now fail.
- Train on Alltag recordings only. The optional `style` field defaults to `alltag`. Initial weights must use the single-voice layout.

## 1.0.0

First Rust release of Vivian, using the German voice model from Vivian-HA 1.2.

- Generate speech in two styles, Alltag and lightly voiced Hauch, with a shared loudness target.
- Write WAV files offline or serve Home Assistant over Wyoming.
- Synthesize two segments in parallel and use SIMD where the CPU supports it.
- Train the acoustic network and adapter on the CPU, export INT8 weights and build a separate Rust voice.
- Compare outputs with the Python reference and inspect phoneme inventories for other languages.
- Build a Linux x86-64 package and a source archive with vendored Rust dependencies and SHA-256 checksums.
