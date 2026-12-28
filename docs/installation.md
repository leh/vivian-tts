# Install Vivian for Home Assistant

This guide covers ARM64 and x86-64. For the original Raspberry Pi Zero W on 32-bit Raspberry Pi OS, use the [ARMv6 guide](https://github.com/leh/vivian-tts/blob/v1.3.0/docs/pi-zero.md).

Vivian turns German messages into speech on the CPU. The Linux package includes the executable with its embedded voice model, a smoke test and license texts. It requires 64-bit Linux on x86-64 or ARM64 with glibc 2.28 or later and eSpeak NG with German language data. By default, the server listens only on the local loopback interface.

## Verify and unpack the package

Download the Linux archive and its matching `.sha256` file from [GitHub Releases](https://github.com/leh/vivian-tts/releases/tag/v1.3.0) or the same CI artifact. Unzip the outer download first if it contains both files. Open a terminal in the download directory.

### Raspberry Pi 4 and 5

Use 64-bit Raspberry Pi OS. `uname -m` should print `aarch64` and `getconf LONG_BIT` should print `64`. The 32-bit armhf userland cannot run it. On a Pi running Home Assistant OS, use a separate Linux host for these shell instructions.

### Installation on Debian-based systems

Use a fresh directory to keep earlier installations intact. The commands below select Standard. For Nano Single, set `archive="Vivian-1.3.0-Nano-Single-Linux-$(uname -m).tar.gz"` instead. Both builds use the same Wyoming voice ID. Extract them in separate directories.

```sh
archive="Vivian-1.3.0-Linux-$(uname -m).tar.gz"
sha256sum -c "$archive.sha256"
sudo apt install libespeak-ng1 espeak-ng-data
mkdir vivian-1.3.0
tar -xzf "$archive" -C vivian-1.3.0
cd vivian-1.3.0/Vivian
./vivian --version
sh pruefen.sh
```

The smoke test checks Alltag synthesis, segment order and overwrite protection. It creates temporary WAV files without playing them. Run Vivian as an ordinary user. The package does not install a background service.

### Upgrade from 1.0.0 or 1.1.0

Test the new package in its own directory first. Stop the old server before
starting the new one on the same address and port. Keep your existing
Wyoming host, port and voice ID. If you use a service manager, update the
executable path and restart that service. Keep the old directory for rollback.

Since 1.1.0 all precision modes fade the periodic signal at the end of voiced
sounds to prevent clicks. WAV checksums can therefore change even with
`--fp32`. To compare the two installations, generate a fresh file in each
directory with the same text, for example “Der Filter wurde am Sonntag gewechselt.”

## Generate a WAV file

```sh
./vivian -o morning.wav 'Es ist 06:42 Uhr. Draußen sind es −3,5 °C.'
./vivian -o hallway.wav 'Soll ich das Licht im Flur ausschalten?'
./vivian -o temperature.wav -- '-3 °C'
```

The output is 24 kHz, 16-bit mono PCM. Each output path must be a new `.wav` file. Use `--` before input that starts with a minus sign.

The command-line options retain their German names. `-o` or `--ausgabe` selects the output file and `--kerne 2` allows two synthesis threads. For announcements with several segments, the threads start with the longest estimated segments and preserve playback order. When only one segment remains, they can share acoustic decoding from 1.6 seconds of predicted speech and audio generation from one second. The default is one thread.

Short sentences work best. Spell out ambiguous abbreviations and large numbers when necessary. Vivian handles up to six digits before the decimal separator and four after it. Use German date and time formats such as `22.12.2026` and `07:15 Uhr`. From 1.1.0, Vivian also accepts `22.12.` and `07:15:30 Uhr`. A dot followed by three digits in `1.500 W` marks thousands. Use a comma for decimals, for example `1,500 W`.

## Measure latency on your device

For a Pi shared with Home Assistant, start with two synthesis threads and keep the server running between requests. Choose one thread if CPU contention outweighs the latency improvement. The optional benchmark needs Python 3.10 or later and no third-party packages. It starts temporary loopback servers, times 30 single-sentence requests per setting after warm-up and verifies identical PCM. The second command simulates pauses between announcements.

```sh
python3 bench-device.py
python3 bench-device.py --runs 5 --pause 5
```

### ARM64 precision selection

Vivian automatically uses the two-pass INT8 audio head on ARM64 processors
with NEON and the dot product extension. Other processors use FP32.
Use `--fp32` to force floating-point synthesis. Explicit `--int8` requires
hardware support and exits with an error if it is missing.

`--int8-decoder` enables the INT8 head and six additional projections in
the acoustic decoder. This experimental option requires the same hardware.
It can change the output level slightly. Compare speed and sound on your
device before enabling it. Both WAV output and server mode accept these
options. Use `--fp32` separately from either INT8 flag.

```sh
python3 bench-device.py --fp32
python3 bench-device.py
python3 bench-device.py --int8-decoder
./vivian --server --kerne 2 --int8-decoder
```

## Start the Wyoming server

If Vivian and Home Assistant share a network namespace, use the default address `127.0.0.1` and port `10201`.

```sh
./vivian --server --kerne 2
```

When Home Assistant runs on another machine or in a separate container, its loopback address points back to itself. Bind Vivian to a reachable address on the **Vivian host**. Replace the example address with your own.

```sh
./vivian --server --host 192.168.1.42 --port 10201 --kerne 2
```

Keep the terminal open. Press Ctrl+C to stop the server. Wyoming connections to Vivian use plain TCP without authentication or TLS. Restrict access to Home Assistant on a trusted network and keep this port off the public internet.

## Play a message in Home Assistant

1. Open **Settings → Devices & services → Add integration** and choose [Wyoming Protocol](https://www.home-assistant.io/integrations/wyoming/). Enter the address and port you chose.
2. Find the new TTS entity and the target media player. Substitute both entity IDs in the example below.
3. Open **Developer tools → Actions** and run [tts.speak](https://www.home-assistant.io/integrations/tts/). This plays the message on the selected speaker.

```yaml
action: tts.speak
target:
  entity_id: tts.vivian
data:
  media_player_entity_id: media_player.bedroom
  message: "Das Fenster im Bad ist noch offen."
  language: de_DE
  options:
    voice: de_DE-vivian-alltag
```

The example says “The bathroom window is still open.” Alltag is the only voice. You may omit `options`. Update any automations that still request the old voice, as the server rejects unknown IDs. Vivian targets −21 LUFS with a peak limit of 0.89.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Vivian cannot load eSpeak NG | Install `libespeak-ng.so.1` and the German data. For a custom installation, set `VIVIAN_ESPEAK` to the absolute library path and `VIVIAN_DATA` to the `espeak-ng-data` directory. |
| Connection refused | Compare the address in the startup message with the host and port configured in Home Assistant. Check the network namespace and firewall. |
| Message rejected | Use plain German text without SSML. Limits are 1,200 input characters, 2,400 after expansion, 32 segments and 250 phonetic tokens per segment. Very long words can prevent splitting. |
| Unexpected pronunciation | Try spelling the word out. The installed version of eSpeak NG can affect pronunciation. |
| Slow response | The default is one synthesis thread. Try `--kerne 2` for longer sentences and multi-sentence announcements. |

The server accepts up to 16 simultaneous connections and synthesizes one request at a time. Once the full message is ready, it sends audio in chunks of at most 100 ms. Longer messages use more memory. Run `./vivian --help` to see all options.
