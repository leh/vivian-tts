# Vivian on the original Raspberry Pi Zero W

This experimental build targets 32-bit Raspberry Pi OS on the ARM1176
(ARMv6, hard-float ABI, VFPv2). It runs the embedded Alltag voice in
FP32 without NEON. Download the ARMv6 archive and its matching checksum
from [Vivian 1.2.0](https://github.com/leh/vivian-tts/releases/tag/v1.2.0).
The ARM64 archive cannot run on this CPU. Vivian uses 4×4 FP32
tiles and prefetches weights and inputs on this CPU.

## Install and test

On the Pi, check that `uname -m` prints `armv6l` and `getconf LONG_BIT`
prints `32`. Put the archive and checksum in a fresh directory, then run

```sh
sha256sum -c Vivian-1.2.0-Linux-armv6.tar.gz.sha256
tar -xzf Vivian-1.2.0-Linux-armv6.tar.gz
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
sh tools/package.sh target/arm-unknown-linux-gnueabihf/release/vivian dist/Vivian-1.2.0-Linux-armv6.tar.gz armv6
```

## Try the experimental integer kernel

Build from the current source for this experiment. The 1.2.0 download
predates `--smlad`. Compare the same sentence with one thread on the Pi.

```sh
./vivian --fp32 -o float.wav 'Der Akku ist zu 5 % geladen.'
./vivian --smlad -o integer.wav 'Der Akku ist zu 5 % geladen.'
```

For Wyoming, use `./vivian --server --smlad`. Omit the flag to return to
FP32. See the [complete synthesis measurements](armv6-experiments.md#complete-synthesis-on-the-pi-zero-w)
for timings and limitations.
