# Vivian TTS

[![CI](https://github.com/leh/vivian-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/leh/vivian-tts/actions/workflows/ci.yml) [![Code license](https://img.shields.io/badge/code-GPL--3.0--or--later-blue)](LICENSE) [![Model license](https://img.shields.io/badge/model-Apache--2.0-blue)](LICENSE-Paradee)

**Offline German text-to-speech for Home Assistant.** Vivian turns a message into a WAV file or serves speech over the Wyoming protocol. The Rust executable includes the voice model and runs on a CPU. It uses a local copy of eSpeak NG for pronunciation. Your text and audio stay on your machine or your home network.

## Listen to Alltag

| German announcement | Audio |
| --- | --- |
| Es ist 06:42 Uhr. Draußen sind es −3,5 °C. | [Time and temperature](examples/alltag.wav) |
| Der Akku ist zu 78 % geladen. | [Battery level](examples/battery.wav) |
| Das Fenster im Bad ist noch offen. | [Window reminder](examples/window.wav) |

The voice is **Alltag**. Its Wyoming ID is `de_DE-vivian-alltag` and its target loudness is −21 LUFS.

## Make your first announcement

On **64-bit Raspberry Pi OS (aarch64)** or **Linux x86-64**, [install the prebuilt package](docs/installation.md) from [GitHub Releases](https://github.com/leh/vivian-tts/releases) when available, or use a version tag’s CI artifacts. Look for **Actions → Vivian → Artifacts** on GitHub or **release-linux → Job artifacts** on GitLab.

For Raspberry Pi 4 or 5 use the ARM64 package from build 1.0.1 onwards. Run `sh pruefen.sh` and `python3 bench-device.py` in the unpacked directory to check synthesis and compare one and two threads.

To build from source, install a current stable [Rust toolchain](https://rustup.rs/) with Cargo and a C linker. On Debian or Ubuntu, run these commands from the project root.

```sh
sudo apt install build-essential libespeak-ng1 espeak-ng-data
cargo build --release --locked
./target/release/vivian -o battery.wav 'Der Akku ist zu 78 % geladen.'
./target/release/vivian -o window.wav 'Das Fenster im Bad ist noch offen.'
```

Vivian writes 24 kHz, 16-bit mono PCM. It leaves existing files untouched and never starts playback. Synthesis needs no Python, GPU or cloud service.

## Connect Home Assistant

```sh
./target/release/vivian --server --kerne 2
```

The server listens on `127.0.0.1:10201` by default. In Home Assistant, open **Settings → Devices & services → Add integration → Wyoming Protocol** and enter the host and port.

If Home Assistant runs on another device or in a separate container, pass `--host` with a reachable LAN address on the Vivian machine. Limit access to a trusted network. The server has no authentication or encryption.

The [installation guide](docs/installation.md) covers voice selection, a complete `tts.speak` example and troubleshooting.

## What to expect

Vivian was trained on short German messages about the home. It expands numbers, times, temperatures and percentages before converting the text to phonemes. Names, loanwords and ambiguous numbers can sound unexpected. It accepts up to 1,200 characters of plain German text in at most 32 segments. SSML and streaming text input are unsupported.

On an Apple M3 Pro with two synthesis threads, the median time to receive and check a complete two-sentence announcement was **14.4 ms** across 100 local Wyoming requests. See [benchmarks](docs/benchmark.md) for the workload, hardware and historical Linux results.

## Train a voice or contribute

- [Training guide](docs/training.md) — run the optional CPU trainer on your own recordings, export INT8 weights and build a separate Rust executable.
- [Porting to another language](docs/language-porting.md) — identify missing phonemes, adapt the text pipeline and validate a new voice.
- [Model card](docs/model-card.md) — inspect the German training data, architecture and limitations.
- [Contributing](CONTRIBUTING.md) — run tests and compare Rust with the Python reference.
- [Release guide](docs/releases.md) — build Linux packages with GitLab CI or GitHub Actions and compile the source archive offline.
- [Changelog](CHANGELOG.md) — see what ships in each version.

## Credits and licensing

Vivian uses the audio head from [Paradee](https://github.com/sahilmahendrakar/paradee) by Sahil Mahendrakar. The German acoustic network and adapter learned from synthetic speech generated with [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base). [eSpeak NG](https://github.com/espeak-ng/espeak-ng) provides phonetic transcriptions.

Vivian's original code, training tools and documentation are licensed under [GPL-3.0-or-later](LICENSE). The bundled model data, speech samples and adapted Paradee training head use [Apache-2.0](LICENSE-Paradee). See [NOTICE](NOTICE) for attribution and the scope of each license.
