# Adapt Vivian to another language

Vivian currently speaks **German**. Alltag and Hauch are two styles of the same model. To build an English voice, for example, you need English transcripts, matching recordings and weights that map English phonemes to sound and duration. Changing the eSpeak NG voice only changes the transcription.

Start with a separate executable per language. This keeps the protocol and audio interfaces simple and leaves the German voice available for comparison. The [training guide](training.md) walks through a complete German run. Use it to verify the tools before changing the language.

## 1. Find missing phonemes

Set up the [reference environment](../CONTRIBUTING.md) and run this command from the project root.

```sh
printf '%s\n' 'The bathroom window is still open.' |
  .venv/bin/python tools/inventar.py en-us
```

With the eSpeak NG version bundled in `espeakng-loader 0.2.4`, this sentence produced six phonemes missing from the German vocabulary.

```text
ð ə | b ˈæ θ ɹ uː m | w ˈɪ n d oʊ | ɪ z | s t ˈɪ l | ˈoʊ p ə n .
```

“The” needs `ð`. “Bathroom” adds `æ`, `θ` and `ɹ`. “Window” adds `w` and `oʊ`. The German dictionary approximates some English sounds in loanwords. Test each substitution by ear before carrying it over. For example, replacing every `θ` with `s` would erase the distinction between the first sounds in “thin” and “sin”.

To count phonemes across a corpus, put **one fully written-out sentence per line** in `sentences.txt`.

```sh
.venv/bin/python tools/inventar.py en-us --json < sentences.txt > inventory.json
```

The [inventory tool](../tools/inventar.py) calls the reference tokenizer before German pronunciation corrections. It produces counts and a `missing` map without synthesizing audio. Use the same eSpeak NG version and voice during training and inference. Check sentence boundaries explicitly if the target language uses different punctuation.

## 2. Define what the frontend produces

| Area | Decisions | Where to start |
| --- | --- | --- |
| Text normalization | Time, dates, numbers, units, abbreviations and sentence boundaries | `normalize` and `split` in [text.rs](../src/text.rs) |
| Pronunciation | eSpeak voice, IPA tokenization, dictionary corrections and acceptable approximations | `Frontend::new` and `encode` in [text.rs](../src/text.rs) |
| Training input | Vocabulary, stress, word boundaries and pitch extraction | [data.py](../trainer/data.py) and the reference encoder used by [the trainer](../trainer/__main__.py) |
| Model | Embedding rows, duration, prosody, adapter and output shapes | [models.py](../trainer/models.py), [model.rs](../src/model.rs) and [the exporter](../tools/export.py) |
| Wyoming | Language code, accepted requests, voice IDs and warm-up sentence | [server.rs](../src/server.rs) and [main.rs](../src/main.rs) |

Write a few expected input/output pairs before coding. For `en_US`, decide how to expand `1 minute` and `2 minutes` and how to read `07:05`, for example “seven oh five”. Add cases for decimal points, negative temperatures and ambiguous dates.

The German runtime exposes the model inputs for inspection. Build the binary and install system eSpeak NG first.

```sh
printf '%s\n' 'Ist das Licht an?' | ./target/release/vivian --features
```

Each input line produces a JSON list of segments. Each segment contains one row per phoneme, including start and end markers. Each row has seven integers in this order.

1. Phoneme ID
2. Stress, with `0` for none, `1` for primary and `2` for secondary
3. Boundary on the left
4. Boundary on the right
5. Comma on the left
6. Comma on the right
7. Question mark in this segment

The last five values are binary. Word and sentence separators contribute to these flags. IDs 0–3 are reserved for `<pad>`, `<unk>`, `<start>` and `<ende>`. The current runtime rejects unknown phonemes. The German vocabulary has 55 entries including special symbols.

Build the new vocabulary from the training split, then inspect unknowns in development data. Keep embedding rows aligned with IDs. When reusing trained weights, copy rows by phoneme symbol and initialize new rows explicitly. The current `--scratch` option reinitializes the text network and adapter while keeping the supplied vocabulary. You must still update the encoder and vocabulary for a new language.

If lexical tone or other prosodic features need a separate representation, change both the training inputs and inference code. Today `text.stress.weight` has three rows and `text.other.weight` expects five context features.

## 3. Prepare recordings and train the network

Use recordings with clear permission for the intended use. Keep the transcript and style for every recording. Split by topic before recording, keeping all renditions of a sentence together. The German [model card](model-card.md) describes the 1,220 everyday and 623 breathier training recordings. The [text lists](../referenz/) are included.

Check the transcript, stress, tempo and level. Reserve difficult phoneme pairs, questions and unusual household terms for listening tests. Hauch needs some measurable fundamental frequency. The current pitch extractor searches between 110 and 500 Hz.

The [trainer](../trainer/) implements three stages.

1. **Align phonemes.** The CTC network uses 100-band log-mel spectra with a 256-sample hop. At 24 kHz, the synthesis model uses 300 samples per frame, or 12.5 ms. Round cumulative alignment boundaries onto this grid. Durations must sum to the recording's frame count.
2. **Fit the adapter.** Start from measured spectra and pitch with the Paradee head frozen. The acoustic targets use 80 mel bands, an FFT size of 1,024, a hop of 300 and a magnitude spectrum. Pad the recording to a whole number of frames, then add 362 samples on each side with automatic centering disabled. Normalize as `(ln(max(mel, 0.0003)) + 3) / 3`. Compare reconstructed and recorded speech using log-mel losses at multiple window sizes. If the reconstruction is already unclear, inspect the adapter, frame grid and training audio first.
3. **Fit the acoustic model.** Train on phoneme durations, spectra, changes between frames, voicing and pitch. Use measured durations during training. Also listen to validation examples with predicted durations to catch timing errors.

### Interfaces in the German model

| Stage | Representation |
| --- | --- |
| Phoneme to time | Hidden width 112, duration target `ln(1 + frames)`, cumulative rounding |
| Time to acoustics | 82 values per frame comprising 80 spectral values, one voicing logit and one pitch prediction |
| Pitch | When the voicing logit is positive, `F0 = 200 × exp(clamp(logf, −2.5, 2.5) / 5)`. Otherwise F0 is zero. |
| Adapter | 80 spectral values, a voicing flag, masked log pitch and a style ID give 83 inputs. Two 144-channel convolutions and a projection produce 128 outputs. |
| Audio head | 128 controls and F0 per frame. [audio.rs](../src/audio.rs) combines the resulting filter coefficients with harmonic and noise excitation. |

The pitch range is tailored to Vivian. For a lower voice, even the lower inference bound of about 121 Hz may be too high. Adjust the training target, normalization and clipping in the trainer and both inference implementations together. Check early that the frozen audio head can reproduce the target sounds with a new adapter.

## 4. Export the weights and test the service

1. Keep a separate reference implementation and corpus for the new language. The current [exporter](../tools/export.py) imports German number words and pronunciation rules. Change those sources together with the training encoder and comparison tools.
2. The [quantizer](../trainer/checkpoint.py) writes groups named `text.*`, `adapter.*` and `kopf.*`. See [meta.json](../assets/meta.json) for names and shapes. The NPZ key `vocab` contains a JSON mapping. The two-style model sets `night` to `hauch`. Vectors use Float16. Matrices and filters use INT8 with one Float16 scale per output row stored under `<name>.scale`. The scale is `max(1e-8, max(abs(row))) / 127`. Divide by the scale, round and clip to [−127, 127].
3. The exporter writes layers in archive order. Each layer contains little-endian Float32 vectors or scales followed, for quantized tensors, by INT8 values. Convolution axes change from output/input/time to output/time/input. `noise.bin` contains two reproducible noise sequences. The build embeds these assets.
4. Choose a Wyoming language code such as `en_US` and unique voice IDs. The eSpeak NG name `en-us` selects the transcription voice. Update request validation, the startup sentence, CLI help, tests and audio samples.
5. Compare text features against the new reference, then intermediate tensors and audio with identical noise. Ask native speakers to assess loudness, intelligibility, word stress and sentence endings in both styles. Finish with the held-out texts, concurrent clients and a run on the target CPU.

A high signal-to-noise ratio indicates numerical agreement with the reference. Listening tests establish how well the voice speaks the new language.
