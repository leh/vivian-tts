# Train and export a Vivian voice

The [optional PyTorch trainer](../trainer/) runs on a CPU. It learns phoneme durations, spectral features and pitch from German recordings in the Alltag and Hauch styles. It also trains the adapter that drives the frozen Paradee audio head.

**For ordinary speech synthesis, use the [installation guide](installation.md).** The release binary already has a trained voice. Training is a separate workflow and writes to a new directory. You can compare the result with the original without replacing any shipped files.

## Set up the training environment

Run all commands from the repository root. Use Python 3.11 or 3.12 with `venv`, a current stable Rust toolchain with Cargo, a C linker and eSpeak NG with German data. On Debian 12, install the system packages and create the dedicated environment.

```sh
sudo apt install python3-venv build-essential libsndfile1 libgomp1 libespeak-ng1 espeak-ng-data
sh trainer/install.sh
.venv-trainer/bin/python -m trainer --help
```

The [installer](../trainer/install.sh) selects matching CPU wheels for Torch and TorchAudio on x86-64 Linux. The other [Python dependencies](../trainer/requirements.txt) provide audio I/O, pitch analysis, numerical operations and the same eSpeak NG library as the reference. Installation needs internet access. The trainer itself reads local files. The Rust executable has no Python dependency.

## Try a complete run in a few commands

The demo synthesizes two short German sentences in both styles using the bundled reference model. One pair goes into training and the other into validation. This exercises the full pipeline with four temporary examples. The resulting voice is only useful for checking the tools.

```sh
.venv-trainer/bin/python -m trainer.demo target/demo-corpus
.venv-trainer/bin/python -m trainer target/demo-corpus \
  --output target/demo-run --align-epochs 1 --adapter-steps 1 --epochs 1
sh tools/build-voice.sh target/demo-run
./target/demo-run/vivian -o target/demo-run/day.wav 'Ist das Licht an?'
./target/demo-run/vivian --hauch -o target/demo-run/night.wav 'Ist das Licht an?'
```

Choose fresh paths when repeating these commands. The demo, trainer, build helper and WAV writer refuse to overwrite existing results. The [build helper](../tools/build-voice.sh) compiles the current Rust sources in a temporary directory with the new assets. It writes the resulting native executable to the run directory and leaves the standard release build alone.

## Prepare a corpus

Use recordings you have permission to train on. Start with short clips with accurate transcripts, consistent speaker identity and minimal background noise. Listen for clipped consonants, missing words and unintended emphasis. Keep Hauch lightly voiced so the pitch extractor can track some of its vowels.

Make two UTF-8 JSON Lines files in a corpus directory, with one JSON object per recording. Each file needs examples of both styles. The paths in `wav` are relative to the corpus directory.

**`corpus/train.jsonl`**

```jsonl
{"text":"Das Licht ist an.","style":"alltag","wav":"train/day-001.wav"}
{"text":"Das Licht ist an.","style":"hauch","wav":"train/night-001.wav"}
```

**`corpus/dev.jsonl`**

```jsonl
{"text":"Der Akku ist voll.","style":"alltag","wav":"dev/day-002.wav"}
{"text":"Der Akku ist voll.","style":"hauch","wav":"dev/night-002.wav"}
```

- Supply mono WAV files at **24,000 Hz** with at least **0.4 seconds** of finite, non-silent audio in the range [−1, 1]. Each clip should contain a single short utterance.
- Use German plain text that matches the recording. The encoder uses the [reference pronunciation rules](../referenz/Vivian-HA/vivian_lautung.py) and the model vocabulary. Spell out ambiguous quantities.
- Split texts by topic before recording. Keep every rendition of a sentence in the same split. The loader rejects duplicate audio and overlapping transcripts. It checks optional `sha256` and `split` fields when present.
- Reserve a separate set of test sentences for final listening. Training reads only `train.jsonl` and `dev.jsonl`. The [original text lists](../referenz/) are examples of the split. The historical recordings, Qwen models and intermediate checkpoints are outside this repository.
- Keep local material in `corpus/` and runs in `target/` or `runs/`. These directories are ignored by Git. Check the files you intend to publish separately.

## Train on your recordings

```sh
.venv-trainer/bin/python -m trainer corpus --output runs/voice-01 --threads 2
sh tools/build-voice.sh runs/voice-01
./runs/voice-01/vivian -o runs/voice-01/sample.wav 'Die Wäsche ist jetzt trocken.'
```

The default run starts the acoustic network and adapter from the bundled INT8 model. It trains a fresh CTC aligner. Audio and features are held in memory, so memory use grows with corpus duration. Use `--threads` to control CPU parallelism.

| Option | Default | Effect |
| --- | --- | --- |
| `--align-epochs` | 32 | Fit the CTC recognizer that locates phonemes in recordings. |
| `--adapter-steps` | 720 | Optimize the adapter on 32-frame crops. |
| `--epochs` | 14 | Fit the acoustic model using aligned durations. |
| `--threads` | 2 | Set the PyTorch CPU thread count. |
| `--initial-model PATH` | Bundled NPZ | Start a new run from a compatible two-style Vivian INT8 model. Optimizer state starts fresh. |
| `--scratch` | Off | Randomly initialize the acoustic network and adapter. The vocabulary and frozen head still come from Vivian. Mutually exclusive with `--initial-model`. |
| `--decoder PATH` | Head from the NPZ | Load the original full-precision audio head from [Paradee 8M v1.2](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.2/tree/ed2934d4df8a4fd891e29584c5e1104649409765). |

The optional `decoder.pt` must have SHA-256 `f829c4c8fd191ea0cbadd41fdb27737a85f819669dcb9d0b666eea001c24d25c`. The trainer checks the file before loading its weights. No external decoder is needed for the default run.

## Understand the stages and outputs

1. [Feature extraction](../trainer/data.py) computes 100-band log-mel spectra with a 256-sample hop for alignment. It also measures pitch with Praat and builds 80-band acoustic targets with a 300-sample hop. Both styles retain pitch.
2. [Alignment](../trainer/alignment.py) trains a CTC recognizer on the training split and selects the checkpoint with the lowest validation loss. A constrained path assigns frames to the known phoneme sequence. The trainer maps cumulative boundaries to the 300-sample grid.
3. [Adapter training](../trainer/train.py) passes measured spectra and pitch through the adapter and the [frozen Paradee head](../trainer/head.py). Two log-mel losses compare the reconstructed audio with the recording. Validation reuses fixed crops and noise.
4. [Acoustic training](../trainer/models.py) predicts duration, mel spectra, voicing and pitch. The loss also compares the change in spectra between successive frames. Measured durations keep the predictions aligned with the targets during training.
5. [Quantization](../trainer/checkpoint.py) packs the best acoustic model, best adapter and fixed head into one NPZ. The [Rust exporter](../tools/export.py) converts that archive into the three files embedded by the binary.

| Output in each run | Use |
| --- | --- |
| `aligner.pt`, `adapter.pt`, `voice.pt` | Best validation checkpoints, including the selected step and development loss |
| `vivian-int8.npz` | Quantized model for the Python reference or a subsequent `--initial-model` run |
| `assets/meta.json`, `assets/model.bin`, `assets/noise.bin` | Inputs for a separate Rust build |
| `vivian` | Native binary created by `sh tools/build-voice.sh` |

The released voice grew out of several training stages, including an earlier pilot and a transition to lightly voiced Hauch. The repository provides the training algorithms and the final quantized model. New data, initialization, alignment and numerical differences will change the result. See the [model card](model-card.md) for the historical corpus and the [language guide](language-porting.md) before changing the phoneme inventory.

## Check the result

Run the trainer tests with the training environment and Cargo available.

```sh
.venv-trainer/bin/python -B -m unittest -v trainer.test_trainer
```

The tests cover data validation, repeated phonemes, cumulative timing, weight conversion and an end-to-end Rust build. They compare both styles of the newly trained model with Python. Use the same sentences, speaker and volume for listening tests, including questions, numbers and difficult names. Judge both styles on held-out recordings before using a new voice for announcements.
