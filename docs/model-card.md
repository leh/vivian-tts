# Model card for Vivian German

Vivian synthesizes short German home announcements using the **Alltag** voice. It runs locally on a CPU. The model uses a single speaker and has no controls for reference audio, emotional expression or multilingual speech.

## Origin and data

The audio head comes from Sahil Mahendrakar's [Paradee 8M v1.2](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.2/tree/ed2934d4df8a4fd891e29584c5e1104649409765). The German acoustic network and adapter learned from synthetic speech. [Qwen3-TTS CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) supplied the Vivian voice reference. [Qwen3-TTS Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) generated the training examples. Vivian runs independently of both Qwen models.

These figures describe the joint training run that produced the original weights. This build retains only the Alltag voice. The trainer now accepts only Alltag recordings.

| Split | Texts | Original use |
| --- | ---: | --- |
| [Training](../referenz/train.txt) | 1,220 | 1,220 Alltag and 623 Hauch recordings, about 93 minutes in total |
| [Development](../referenz/dev.txt) | 12 | 12 Alltag and 11 Hauch recordings for model selection and validation |
| [Test](../referenz/test.txt) | 12 | Held out for the final comparison |

The current model builds on the original Alltag weights. Fine-tuning used 1,998 synthetic Alltag recordings (1 h 42 min 39 s), including the original 1,220 and 778 additional recordings. A separate run adapted the audio head while keeping the acoustic network and adapter fixed. Step 1,300 of 1,400 had the lowest combined loss on the 12 development examples. The bundled trainer keeps the resulting head frozen.

The test texts stayed outside weight training. The subsequent listening test used two of them to choose pronunciation rules for Viertelstunde and Haltestelle. Use fresh sentences for an independent assessment of these rules.

The corpus focuses on household messages. It includes a small sample of appointments and traffic updates. Performance on unrestricted prose is unknown. Names, compounds and loanwords can be hard to understand. Check the actual message before relying on spoken numbers or important alerts.

## From text to speech

1. The [text frontend](../src/text.rs) expands numbers and units, splits long messages and calls eSpeak NG. Word corrections, stress and the phonetic transcription determine the input features.
2. The [acoustic network](../src/model.rs) predicts phoneme durations, mel spectra, voicing and pitch. The adapter converts these predictions into controls for the Paradee head.
3. The [audio stage](../src/audio.rs) combines harmonics and noise. The complete message is normalized to a target of −21 LUFS with peak limiting.
4. The [CLI](../src/main.rs) writes a WAV file or the [server](../src/server.rs) sends PCM over Wyoming. Both share the same synthesizer.

## Weights and reproducibility

The [quantized model](../referenz/Vivian-HA/vivian-int8.npz) has 1,749,589 parameters. The executable embeds the following [assets](../assets/) at compile time.

| File | Contents |
| --- | --- |
| `meta.json` | Vocabulary, stress and pronunciation corrections, number words, tensor order and shapes |
| `model.bin` | 1,815,444 bytes of INT8 weights, Float32 scales and vectors |
| `noise.bin` | Two four-second white noise sequences of 96,000 Float32 samples each, using seeds 19 and 20 |

The [export check](../tools/export.py) rebuilds the assets in a temporary directory for a byte-for-byte comparison. See [Contributing](../CONTRIBUTING.md) to run it and [Benchmarks](benchmark.md) to interpret numerical agreement with the Python reference.

The [optional trainer](training.md) supports new experiments using your own recordings. The historical recordings and intermediate training checkpoints are outside this repository. An export from the bundled weights is reproducible. A new training run will learn different weights.

The model and language data, including the Paradee components, use [Apache-2.0](../LICENSE-Paradee). [NOTICE](../NOTICE) describes the sources and modifications.
