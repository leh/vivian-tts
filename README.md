# Vivian TTS

[![CI](https://github.com/leh/vivian-tts/actions/workflows/ci.yml/badge.svg)](https://github.com/leh/vivian-tts/actions/workflows/ci.yml) [![Code license](https://img.shields.io/badge/code-GPL--3.0--or--later-blue)](LICENSE) [![Model license](https://img.shields.io/badge/model-Apache--2.0-blue)](LICENSE-Paradee)

**Offline German text-to-speech for Home Assistant.** Vivian turns a message into a WAV file or serves speech over the Wyoming protocol. The Rust executable includes the voice model and runs on a CPU. It uses a local copy of eSpeak NG for pronunciation. Your text and audio stay on your machine or your home network.

## Listen to Alltag

| German announcement | Audio |
| --- | --- |
| Es ist 06:42 Uhr. Draußen sind es −3,5 °C. | [Time and temperature](examples/alltag.wav) |
| Der Akku ist zu 78 % geladen. | [Battery level](examples/battery.wav) |
| Das Fenster im Bad ist noch offen. | [Window reminder](examples/window.wav) |

These samples were generated with Vivian 1.1.0 in FP32 mode. The voice is **Alltag**. Its Wyoming ID is `de_DE-vivian-alltag` and its target loudness is −21 LUFS.

## Make your first announcement

Download the archive for your Linux machine from [Vivian 1.3.0](https://github.com/leh/vivian-tts/releases/tag/v1.3.0) along with its matching `.sha256` file.

| System | Archive |
| --- | --- |
| Original [Pi Zero W](docs/pi-zero.md) with 32-bit Raspberry Pi OS | `Vivian-1.3.0-Linux-armv6.tar.gz` |
| Raspberry Pi 4 or 5 with 64-bit Raspberry Pi OS | `Vivian-1.3.0-Linux-aarch64.tar.gz` |
| 64-bit Intel or AMD Linux PC | `Vivian-1.3.0-Linux-x86_64.tar.gz` |

The table lists **Standard**. For **Nano Single**, insert `-Nano-Single` before `-Linux`, for example `Vivian-1.3.0-Nano-Single-Linux-armv6.tar.gz`. Both packages use the same commands and Wyoming voice ID. Extract them in separate directories. Nano Single uses a smaller decoder and may sound different. On the original Pi Zero W its [median synthesis time](docs/benchmark.md#rust-performance-across-devices) was 411 ms versus 1,421 ms for Standard on short battery announcements.

For the original Pi Zero W, follow the [ARMv6 guide](docs/pi-zero.md) and start with one thread. Current ARMv6 source builds use SMLAD by default and accept `--fp32` for floating-point synthesis. For ARM64 and x86-64, follow the [installation guide](docs/installation.md) to verify the checksum, install eSpeak NG and unpack the archive. From the extracted `Vivian` directory, run the smoke test and create a WAV file.

```sh
sh pruefen.sh
./vivian -o battery.wav 'Der Akku ist zu 78 % geladen.'
```

On ARM64, Vivian uses INT8 automatically when the CPU supports NEON dot products. Otherwise it uses FP32. The [precision options](docs/installation.md#arm64-precision-selection) include `--fp32` for comparisons and an experimental `--int8-decoder` mode. Run `python3 bench-device.py` to compare one and two threads on your hardware.

### Build from source

To build from source, install a current stable [Rust toolchain](https://rustup.rs/) with Cargo and a C linker. On Debian or Ubuntu, run these commands from the project root.

```sh
sudo apt install build-essential libespeak-ng1 espeak-ng-data
cargo build --release --locked
./target/release/vivian -o battery.wav 'Der Akku ist zu 78 % geladen.'
./target/release/vivian -o window.wav 'Das Fenster im Bad ist noch offen.'
```

Vivian writes 24 kHz, 16-bit mono PCM. It leaves existing files untouched and never starts playback. Synthesis needs no Python, GPU or cloud service.

## Connect Home Assistant

In the extracted package, start the server as follows. For a source build, replace `./vivian` with `./target/release/vivian`.

```sh
./vivian --server --kerne 2
```

The server listens on `127.0.0.1:10201` by default. In Home Assistant, open **Settings → Devices & services → Add integration → Wyoming Protocol** and enter the host and port.

If Home Assistant runs on another device or in a separate container, pass `--host` with a reachable LAN address on the Vivian machine. Limit access to a trusted network. The server has no authentication or encryption.

The [installation guide](docs/installation.md) covers voice selection, a complete `tts.speak` example and troubleshooting.

## What to expect

Vivian was trained on short German messages about the home. It expands numbers, times, temperatures and percentages before converting the text to phonemes. Names, loanwords and ambiguous numbers can sound unexpected. It accepts up to 1,200 characters of plain German text in at most 32 segments. SSML and streaming text input are unsupported.

On an Intel Core i5-8250U Linux home server with two synthesis threads, the median time to receive a complete two-sentence announcement fell from **26.20 ms** in 1.0.0 to **20.09 ms** in 1.1.0. Each version handled 100 warm requests in each of three runs. See the [benchmark results](docs/benchmark.md) for P95, memory use and test conditions. The separate [experimental ARMv6 build](docs/pi-zero.md) exceeded real time on an original Raspberry Pi Zero W for short battery announcements. Physical Pi 4 and 5 measurements are still pending.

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
