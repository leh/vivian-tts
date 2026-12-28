# Vivian on the original Raspberry Pi Zero W

This experimental build targets 32-bit Raspberry Pi OS on the ARM1176
(ARMv6, hard-float ABI, VFPv2). Both Standard and Nano Single use SMLAD by default on ARMv6. Download the ARMv6 archive and its matching checksum
from [Vivian 1.3.0](https://github.com/leh/vivian-tts/releases/tag/v1.3.0).
The ARM64 archive cannot run on this CPU. Vivian uses 4×4 FP32
tiles and prefetches weights and inputs on this CPU.

## Install and test

On the Pi, check that `uname -m` prints `armv6l` and `getconf LONG_BIT`
prints `32`. The example selects Nano Single for lower latency. For Standard, remove
`-Nano-Single` from the filename. Use a fresh directory for each build.

```sh
archive=Vivian-1.3.0-Nano-Single-Linux-armv6.tar.gz
sha256sum -c "$archive.sha256"
tar -xzf "$archive"
cd Vivian
sudo apt install libespeak-ng1 espeak-ng-data
./vivian --version
sh pruefen.sh
./vivian -o probe.wav 'Der Filter wurde am Sonntag gewechselt.'
python3 bench-device.py --runs 10
```

The benchmark needs Python 3.10 or later. It starts temporary local
servers and reports response times and generated audio seconds per
second of wall time. Above 1× means faster than real time. Compare
the two thread counts, but start with one worker on this single-core CPU.
On an original Pi Zero W the optimized single-threaded build exceeded
real time on short battery announcements. Vivian still generates a full
message before returning audio, so allow time for synthesis. The tests
write audio without playing it.

## Serve speech

Run `./vivian --server` as a regular user. The default address is
`127.0.0.1:10201`. For Home Assistant on another machine, specify
`--host` with the Pi's LAN address. Restrict access to trusted clients.
Wyoming uses unencrypted TCP without authentication. Select the Wyoming
Protocol integration in Home Assistant and use the voice `de_DE-vivian-alltag`.

## Cross-compile from the repository

On the build host, install Zig 0.13.0 and set `ZIG` to its absolute
executable path, or use the repository's local `.cross/ziglang/zig`.

```sh
rustup target add arm-unknown-linux-gnueabihf
cargo fetch --locked --target arm-unknown-linux-gnueabihf
sh tools/linux.sh armv6
sh tools/package.sh target/arm-unknown-linux-gnueabihf/release/vivian dist/Vivian-1.3.0-Linux-armv6.tar.gz armv6
```

## Precision

Current ARMv6 builds use SMLAD by default for the audio head and adapter.
Compare both modes with the same sentence and one thread.

```sh
./vivian --fp32 -o float.wav 'Der Akku ist zu 5 % geladen.'
./vivian --smlad -o integer.wav 'Der Akku ist zu 5 % geladen.'
```

For Wyoming, use `./vivian --server` for SMLAD or `./vivian --server --fp32`
for floating-point synthesis. See the [complete synthesis measurements](armv6-experiments.md#complete-synthesis-on-the-pi-zero-w)
for timings and limitations.
