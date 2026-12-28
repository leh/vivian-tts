# Performance and audio comparison

## Rust performance across devices

On 28 December 2026 we tested Rust release builds from [de5e398](https://github.com/leh/vivian-tts/commit/de5e39870e314957b636f00c7cc623c0997a4cf8).
For short battery announcements, the Nano Single model cut
median latency relative to Standard by a factor of **2.19** on the Apple M3 Pro
and **2.09** on the Intel Core i5-8250U home server with two threads.
On the original Raspberry Pi Zero W Rev 1.1 with one thread the factor was
**3.46**. A second thread gave little benefit for either Nano model on the Pi.

| Device | Rust model | Threads | Median (ms) | P95 (ms) | Audio seconds per wall second |
| --- | --- | ---: | ---: | ---: | ---: |
| M3 Pro | Standard | 1 | 7.77 | 8.35 | 306.548 |
| M3 Pro | Standard | 2 | 4.90 | 5.25 | 487.009 |
| M3 Pro | Nano | 1 | 4.18 | 4.62 | 562.943 |
| M3 Pro | Nano | 2 | 3.04 | 3.38 | 774.213 |
| M3 Pro | Nano Single | 1 | 2.86 | 3.09 | 827.838 |
| M3 Pro | Nano Single | 2 | 2.24 | 2.43 | 1062.063 |
| i5-8250U | Standard | 1 | 17.33 | 18.21 | 138.459 |
| i5-8250U | Standard | 2 | 11.60 | 12.30 | 206.339 |
| i5-8250U | Nano | 1 | 9.27 | 10.03 | 259.515 |
| i5-8250U | Nano | 2 | 8.33 | 8.82 | 291.008 |
| i5-8250U | Nano Single | 1 | 6.65 | 7.41 | 359.303 |
| i5-8250U | Nano Single | 2 | 5.55 | 5.90 | 433.427 |
| Pi Zero W | Standard | 1 | 1420.53 | 1567.37 | 1.665 |
| Pi Zero W | Standard | 2 | 1591.97 | 2117.89 | 1.444 |
| Pi Zero W | Nano | 1 | 552.74 | 1101.76 | 3.655 |
| Pi Zero W | Nano | 2 | 549.75 | 591.03 | 4.324 |
| Pi Zero W | Nano Single | 1 | 411.00 | 439.88 | 5.824 |
| Pi Zero W | Nano Single | 2 | 411.82 | 439.46 | 5.840 |

Each [run](rust-device-runs.csv) used a fresh local Wyoming server, one
warm-up (“Guten Morgen.”) and 20 sequential requests for “Der Akku ist zu
0 % geladen.” through “Der Akku ist zu 19 % geladen.” The timer starts
after connecting and ends at audio-stop. It includes receiving the full
audio and excludes process startup. Throughput divides total audio duration
by total elapsed request time. P95 is the 19th fastest request of 20.

For the Mac and home server each column shows the median of five run-level
statistics. The Pi had one run per configuration. Home server latency varied
considerably. For example, Nano Single with two threads had run-level P95s
from 5.71 to 36.16 ms. The Pi results give less evidence about variability.
PCM was byte-identical across thread counts for each model on each device.
This check does not compare voice quality across models.

### Repeating the Rust measurements

Place [bench-device.py](../tools/bench-device.py) beside each release
executable named `vivian`. Run the following in each directory with eSpeak NG
available. The script tests one and two synthesis threads.

```sh
# Mac and Linux home server, default precision, five rounds per model
python3 bench-device.py --runs 20

# Pi Zero W, ARMv6 hard-float, one round per model
python3 bench-device.py --runs 20 --smlad
```

Standard uses the repository weights. Nano Single uses the weights in `assets/nano-single`. The intermediate Nano model is experimental and omitted from both release packages. Build each model with a separate Cargo target
directory to avoid reusing embedded weights. We checked the embedded model
bytes in all nine builds. The SHA-256 digests identify the tested model.bin files.

| Model | SHA-256 |
| --- | --- |
| Standard | `17a5d6684642fc943646eabb8fac90afb994b295bcfab12923251e07a950f4ab` |
| Nano | `ff91f28f741ad6fadb6e0034173e9ae1ec24dac4a10bcdc28bd06616f21245e3` |
| Nano Single | `289b6de8f710b7d39fc477cc998edb84d7d8062d49d7bdd6244f4cc1b48c2418` |

## Original Raspberry Pi Zero W Rev 1.1

See the [ARMv6 experiments](armv6-experiments.md) for separate SMLAD measurements and architecture review findings after 1.2.0.

The [experimental ARMv6 build](pi-zero.md) runs on the single-core
32-bit Pi Zero W with VFPv2, without NEON. Each measurement used ten
warm requests for battery announcements with changing percentages after
one warm-up. Times cover the local Wyoming request through audio-stop.
P95 is the slowest of ten requests. Throughput divides total audio duration
by total response time. Earlier builds printed it to one decimal place.

| FP32 variant | Threads | Median (ms) | P95 (ms) | Real time |
| --- | ---: | ---: | ---: | ---: |
| Original ARMv6 build | 1 | 2573.87 | 2606.59 | 0.9× |
| Original ARMv6 build | 2 | 2964.74 | 4331.24 | 0.8× |
| Packed 4×4, aligned outputs only | 1 | 2246.88 | 2463.96 | 1.0× |
| Packed 4×4, aligned outputs only | 2 | 2591.88 | 2698.75 | 0.9× |
| Packed 4×4 including partial output tiles | 1 | 2217.17 | 2384.65 | 1.052× |
| Explicit VFP loads and multiply-adds | 1 | 2210.31 | 2372.96 | 1.040× |
| VFP with weight prefetch | 1 | 2030.47 | 2105.87 | 1.149× |
| Rust arithmetic with weight prefetch | 1 | 2066.16 | 2189.69 | 1.120× |
| VFP with weight and input prefetch | 1 | 1941.54 | 1977.19 | 1.205× |

The selected ARMv6 kernel keeps 16 partial sums in VFP registers and
prefetches both operands 96 bytes ahead. The original FP32 accumulation
order and 256-element reduction boundaries are preserved. Compared with
the initial ARMv6 build, the median fell by 24.6%. Use one thread on the
Zero W. The real-time factor measures throughput, not playback startup.
The entire message is still synthesized before the first chunk is sent.

On the Pi, both “Der Akku ist zu 5 % geladen.” and “Der Filter wurde am
Sonntag gewechselt.” produced byte-identical WAVs with the original and
selected kernels. A single batch of ten announcements gives limited
evidence about longer texts and performance under other loads.

## Vivian 1.1.0 on a Linux home server

On an Intel Core i5-8250U Linux home server with two synthesis threads, the median time to receive a complete two-sentence announcement fell from **26.20 ms** in 1.0.0 to **20.09 ms** in 1.1.0. Each version handled 100 warm requests in each of three runs.

We compared the published 1.0.0 x86-64 binary with a 1.1.0 release build
from the same source as the tag. Both used the same eSpeak NG library and
the default precision (FP32 on this CPU). The Wyoming client and server
shared CPU 0 or CPUs 0 and 1 on separate physical cores, with nice level 10.
Each run started a new server, warmed it up once and opened a fresh
loopback connection per request. Version order was reversed in the second
round. The PCM hashes matched across runs and thread counts within each
version and workload.

The table reports the median of three run medians, three P95 values and
three peak server RSS readings. Times in milliseconds cover the synthesis
request through audio-stop. Connection setup and the client loudness check
are excluded. Memory is in MiB.

| Workload | Threads | 1.0 median | 1.1 median | 1.0 P95 | 1.1 P95 | 1.0 RSS | 1.1 RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Clock | 1 | 18.08 | 15.51 | 21.92 | 73.40 | 22.11 | 22.68 |
| Clock | 2 | 17.45 | 56.95 | 21.83 | 68.61 | 21.68 | 23.41 |
| Clock and battery | 1 | 41.88 | 32.05 | 205.43 | 35.80 | 22.96 | 25.73 |
| Clock and battery | 2 | 26.20 | 20.09 | 28.45 | 21.43 | 25.28 | 27.28 |
| Long sentence | 1 | 56.01 | 42.40 | 60.19 | 45.68 | 26.48 | 26.14 |
| Long sentence | 2 | 55.30 | 26.37 | 59.26 | 30.00 | 26.26 | 28.60 |

The server was shared. For example, the three 1.1.0 two-thread clock
medians were 9.47, 57.67 and 56.95 ms. In a separate check we left six
seconds between batches of 100 clock requests, alternating which version
went first in each of four pairs. The two-thread medians ranged from
17.66 to 17.91 ms for 1.0.0 and 9.75 to 10.08 ms for 1.1.0. Both versions
still had one P95 above 60 ms. The cause of the earlier slowdowns is
unknown. The server now caches noise spectra, which can increase peak RAM.
These x86-64 results do not predict latency on a Raspberry Pi.

To repeat one run per version in the [test environment](../CONTRIBUTING.md),
set the two binary paths below. For a single thread use CPU 0 and pass
`1` after the binary path.

```sh
. ./tools/env.sh
for workload in 1 2 long; do
  for binary in /path/to/1.0.0/vivian /path/to/1.1.0/vivian; do
    nice -n 10 taskset -c 0,1 "$PYTHON" tools/bench.py "$binary" 2 --workload "$workload" --runs 100
  done
done
```

## Raspberry Pi build and two-thread synthesis

For 64-bit Raspberry Pi OS use the aarch64 archive. Run `python3 bench-device.py`
in the extracted package to compare one and two threads on the device.
`--pause 5 --runs 5` adds idle time between requests. The script starts a fresh
server for each setting, warms it up and compares the complete PCM streams.
It measures from sending each request through receipt of audio-stop.

### Voiced offsets

At the last voiced frame the phase stops advancing halfway through the
frame. A large harmonic sum held for the remaining 150 samples can produce
a click. Vivian now fades the periodic source over the preceding 24 samples
and zeros the held part. Noise modulation and frame timing stay intact.
In “Der Filter wurde am Sonntag gewechselt.” the peak between 915 and
918 ms dropped from −1.01 to −15.27 dBFS in FP32. The comparison tools
apply the same envelope to the Python excitation during tests only.
The original reference files are unchanged.

### Automatic INT8 selection and experimental acoustic decoder at `21fb7d7`

These measurements predate the voiced-offset correction.

ARM64 with NEON and dot product support selects the INT8 audio head
automatically. All other CPUs use FP32. Compare the default with
`--fp32` and `--int8-decoder` using either benchmark tool. Explicit
`--int8` and `--int8-decoder` require dot product support. Under QEMU,
automatic output matched forced FP32 on Cortex-A72 and forced INT8 on
Cortex-A76. Both explicit INT8 modes failed cleanly on Cortex-A72.

The decoder option adds four temporal convolutions in `text.spectral`
and two aligned adapter projections to the INT8 head. The convolutions
use three signed base-256 digits per activation to limit accumulated
rounding error. The adapter uses two passes. Duration and the pitch
projection stay in FP32, although the pitch inputs can change slightly.

On an M3 Pro running ARM64 Linux with two CPUs and 512 MiB, we ran
`python3 tools/bench.py ./vivian 2 --workload mixed --runs 25` and
the corresponding `long` workload in each mode. The table shows medians
of three runs without profiling, reversing mode order for the middle run.
Times cover the full warm response through audio-stop. These are proxy
measurements for Raspberry Pi hardware.

| Workload | Mode | Median (ms) | P95 (ms) | Peak RSS (KiB) |
| --- | --- | ---: | ---: | ---: |
| Long | FP32 | 13.65 | 14.45 | 27,716 |
| Long | Automatic | 12.48 | 13.39 | 24,316 |
| Long | INT8 decoder | 12.62 | 13.17 | 23,408 |
| Mixed | FP32 | 34.04 | 37.36 | 29,976 |
| Mixed | Automatic | 31.61 | 34.02 | 26,844 |
| Mixed | INT8 decoder | 30.89 | 34.68 | 25,588 |

The decoder reduced peak memory in both workloads. Its latency advantage
varied, so it remains optional. Across 1,249 inputs, forced FP32 and
automatic output matched the old default and explicit INT8 output from
`e0eb0a5`, respectively, byte for byte. All durations matched. The decoder
gave identical PCM with one and two threads. Across 302,145 frames there
were no voicing changes and the largest pitch deviation was 0.000062 Hz
or less.

Against automatic mode the decoder reached a median PCM signal-to-error
ratio of 77.99 dB. One sentence (“Im Kinderzimmer kannst du jetzt lüften.”)
was 0.202 dB quieter, giving 32.77 dB before and 76.99 dB after fitting
a single gain to the reference. All other sentences reached at least
71.54 dB without adjustment. Listening tests remain important.

### Two-pass INT8 audio head at `e0eb0a5`

The measurements below predate automatic selection. In that build,
the default was FP32 and `--int8` enabled the head.

The model already stores each weight row as signed bytes and a scale.
INT8 mode keeps these bytes for the eleven dense audio head projections.
Each frame has its own activation scale, so splitting the head across
threads does not change it. With scaled activation u in [-127, 127], the
kernel computes two integer dot products with the same weights. The first
uses h = round-to-even(u) and the second uses round-to-even(254 × (u − h)). It combines the results in FP32 with the second
term divided by 254, then applies both scales and the bias. Pitch, duration,
depthwise filters, nonlinearities and spectral synthesis stay in FP32.

A single-pass prototype reached only 36.3 dB median PCM signal-to-error
ratio on 24 long sentences. We discarded it. In the packaged two-pass
build the median was 79.77 dB across 1,249 inputs against the FP32 build
at `1b6068c`. The fifth percentile was 79.05 dB and the minimum was 76.45 dB
(“Der Filter wurde am Sonntag gewechselt.”). The maximum absolute error
was 10 PCM units (−70.31 dBFS), and the highest error RMS across
non-overlapping 20 ms windows was −83.62 dBFS. These objective results do
not establish perceptual transparency. No listening test was performed.
All lengths matched. One and two INT8 threads produced byte-identical PCM
for every text, and the FP32 default matched the previous build exactly.

On an M3 Pro running ARM64 Linux with a two-CPU quota and 512 MiB of memory,
146 paired requests per setting with four warm-ups and alternating order
gave the following median times in ms. Both servers used `VIVIAN_PROFILE=1`
and persistent Wyoming connections. Head time includes activation encoding.

| Threads | Workload | FP32 head | INT8 head | FP32 total | INT8 total |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Clock | 2.985 | 2.290 | 6.886 | 6.225 |
| 1 | Long sentence | 9.993 | 7.688 | 23.941 | 21.713 |
| 2 | Clock | 2.050 | 1.556 | 5.591 | 5.041 |
| 2 | Long sentence | 5.445 | 4.198 | 14.162 | 12.921 |

With profiling disabled, three alternating rounds of 25 requests using
two threads gave these medians of run statistics. Latencies are in ms
and peak server RSS is in MiB.

| Workload | FP32 median | INT8 median | FP32 P95 | INT8 P95 | FP32 RSS | INT8 RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long sentence | 13.62 | 12.34 | 14.53 | 13.29 | 27.3 | 23.9 |
| Eight mixed lengths | 34.49 | 30.91 | 37.99 | 33.79 | 29.7 | 25.8 |

QEMU's Cortex-A76 model rendered the same INT8 WAV as native ARM64.
Cortex-A72 ran the default and rejected the optional flag with a diagnostic.
These are compatibility checks. No Raspberry Pi hardware was available.

### Bounded excitation buffers and FFT scheduling

The five pitch-dependent channels used to require 480,000 bytes per second
of speech. Each worker now stores eight pitch frames per channel (48,000
bytes total) and retains two when advancing. The noise track and final
output still scale with segment length. The same worker now handles both
FFT window sizes for its part of the output. The 150-sample burst window
adds each completed hop directly to the result and keeps 75 pending samples.
Phase interpolation uses one pair of pitch samples per half frame.

Compared with `f11fee9` on an Apple M3 Pro running ARM64 Linux with two CPUs
and 512 MiB of memory, the following medians cover 146 requests per workload
and build after four warm-ups. We alternated server order for every text on
persistent Wyoming connections. Spectrum includes excitation, both FFT
stages and overlap-add, timed with `VIVIAN_PROFILE=1`. All times are in ms.

| Threads | Workload | Spectrum before | Spectrum after | Total before | Total after | P95 before | P95 after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Clock | 2.012 | 1.974 | 6.861 | 6.853 | 8.727 | 8.746 |
| 1 | Long sentence | 8.089 | 7.841 | 23.848 | 23.647 | 25.089 | 24.605 |
| 2 | Clock | 1.258 | 1.145 | 4.611 | 4.506 | 5.650 | 5.531 |
| 2 | Long sentence | 4.929 | 4.494 | 14.354 | 13.953 | 15.140 | 14.622 |

In three separate alternating runs of 20 requests with two threads and
profiling disabled, the median peak RSS fell from 29.4 to 27.0 MiB for
`--workload long` and from 30.5 to 29.0 MiB for `--workload mixed`.
Median response time for the mixed workload fell from 34.66 to 33.80 ms.
The previous single-thread and new two-thread builds produced identical PCM
for all 1,249 inputs. Timings on Raspberry Pi hardware remain unverified.

### ARM64 spectral synthesis

The ARM64 kernel interpolates four FFT bins at a time. Each group uses a
precomputed byte mask to select adjacent coefficients from eight mel bands.
Voiced frames also mix the complex spectra in groups of four. Phase rotation
keeps its original sequential rounding. The last of 301 main bins uses the
scalar path. The 76 burst bins fill complete groups.

We compared against `d0c20d6` on an Apple M3 Pro running ARM64 Linux with
a two-CPU quota and 512 MiB of memory. Each server used a persistent Wyoming
connection and `VIVIAN_PROFILE=1`. We rotated server order after every text,
discarded four warm-ups and timed 146 requests per workload and build.
One-thread runs also included a variant that normalized after noise mixing.
Times below are in milliseconds. Spectrum is the server's median time in
spectral synthesis. Total includes sending the request through audio-stop.

| Threads | Workload | Spectrum before | Spectrum after | Total median before | Total median after | Total P95 before | Total P95 after |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Clock | 2.275 | 2.049 | 7.226 | 6.936 | 9.267 | 8.892 |
| 1 | Long sentence | 9.084 | 8.417 | 25.229 | 24.444 | 28.501 | 27.970 |
| 2 | Clock | 1.477 | 1.359 | 5.168 | 4.995 | 7.287 | 7.607 |
| 2 | Long sentence | 5.424 | 5.057 | 15.132 | 14.706 | 16.222 | 15.739 |

The two-thread clock P95 also increased in a 400-request profiled run
(6.181 to 6.453 ms). With profiling disabled over 600 requests the median
fell from 4.849 to 4.761 ms and P95 from 6.164 to 5.809 ms. Tail latency
therefore needs further measurement on the target device.

The previous single-thread build and new two-thread build produced identical
PCM for all 1,249 inputs. ARM64 tests compare interpolation and complex mixing
bit for bit against the scalar formulas, including near-zero magnitudes and
the last bin. The package also passed the Cortex-A72 and A76 emulation checks.
These timings do not establish Raspberry Pi performance.

### ARM64 NEON projections

We compared the NEON kernel with `e6c8466` in an ARM64 Linux container
on an Apple M3 Pro with a two-CPU quota and 512 MiB of memory. Both builds
use NEON. The new implementation rearranges eligible weight matrices once
when loading the voice. It computes eight frames and eight output channels
at a time and adds the bias before writing each tile. The input panel holds
at most 28 KiB for the current model. A 12-frame variant slowed short
requests, and packing all input frames increased mixed workload latency.

The table reports the median of five run statistics in milliseconds, with
alternating build order, one warm-up and 30 requests per run. Both servers
used `--kerne 2`. Timings cover the complete Wyoming response.

| Workload | Previous median | NEON median | Previous P95 | NEON P95 |
| --- | ---: | ---: | ---: | ---: |
| Time announcement | 5.97 | 5.38 | 7.27 | 6.86 |
| Time and battery level | 11.16 | 10.98 | 13.12 | 12.90 |
| Eight mixed lengths | 39.20 | 37.44 | 43.05 | 40.16 |
| Long single sentence | 15.78 | 15.45 | 17.22 | 17.22 |

In three additional rounds with one thread, median latency went from
8.01 to 7.78 ms for time announcements and from 24.71 to 24.07 ms for
long sentences. A separate native M3 Pro test of eight matrix shapes
(31 to 240 frames) measured 6–25% less time for projection and bias alone,
excluding model loading.

Host load varied substantially, especially for short requests. Small
timing differences may be noise. The mixed workload used 2.07 CPU seconds
per 30 requests, down from 2.19, while median peak RSS rose from 30.8 to
32.4 MiB. No Raspberry Pi hardware was available for timing.

The ARM64 test compares the projection including bias with `matrixmultiply`
for 56 shapes and strides. It covers partial tiles, overlapping windows and
the 256-element accumulation boundary. Recheck this boundary when updating
the dependency. The previous single-thread server and the new two-thread
server produced identical PCM for all 1,249 inputs described below.
The packaged binary also passed the Cortex-A72 and Cortex-A76 emulation
checks.

### ARM64 Linux validation on an Apple M3 Pro

These numbers describe a Linux container running on Apple silicon. Raspberry
Pi 4 and 5 latency remains unmeasured. The container had a two-CPU quota and
512 MiB of memory. Each of five rounds compared three builds in alternating
order using `--kerne 2` and the same eSpeak NG. Each run had one warm-up and
30 measured requests. The table gives the median of each run statistic in
milliseconds, excluding connection setup and client checks. The baseline is
`f491eb9`. The middle build (`1e35077`) shares the audio head and spectral
synthesis. The third adds a work queue and parallel acoustic decoding.

| Workload | Baseline median | Middle median | Queue median | Baseline P95 | Queue P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Time announcement | 8.45 | 5.87 | 5.36 | 11.01 | 6.75 |
| Time and battery level | 10.78 | 10.78 | 10.53 | 12.81 | 12.38 |
| Three sentences | 19.35 | 17.04 | 15.04 | 24.25 | 18.74 |
| Eight sentences | 44.03 | 43.86 | 39.26 | 52.01 | 48.36 |
| Eight mixed lengths | 57.83 | 55.73 | 37.52 | 64.52 | 40.45 |
| Long single sentence | 27.37 | 16.76 | 14.85 | 29.45 | 16.04 |

For time announcements the server used 0.26 CPU seconds per 30 requests,
up from 0.24. For mixed lengths it used 2.08 seconds, down from 2.18.
Peak RSS for eight alternating time and battery sentences rose from 32.1 to
36.3 MiB. To reproduce the mixed workload with a Linux build run
`python3 tools/bench.py ./vivian 2 --workload mixed --runs 30` with the
reference Wyoming client on the Python path.

After Astra's review we also reserved space for the 5,700 padding samples
when joining segments. This avoids growing the buffer again for loudness
normalization. A second check for an idle thread just before spectral
synthesis gave inconsistent results and was dropped.

Three more alternating rounds compared the packaged build with the same
baseline using 30 measured requests per run. Peak RSS for eight alternating
sentences was 31.7 MiB for the package and 29.6 MiB for the baseline.

| Workload | Baseline median | Package median | Baseline P95 | Package P95 |
| --- | ---: | ---: | ---: | ---: |
| Time announcement | 8.29 | 5.42 | 10.72 | 6.80 |
| Time and battery level | 10.81 | 10.64 | 12.59 | 12.69 |
| Three sentences | 19.52 | 15.27 | 24.44 | 18.96 |
| Eight sentences | 44.37 | 39.94 | 52.70 | 48.91 |
| Eight mixed lengths | 57.96 | 37.50 | 63.22 | 41.19 |
| Long single sentence | 27.49 | 14.87 | 29.86 | 15.96 |

Output was byte-identical across builds for every workload. A separate
comparison of the baseline with one thread against the new two-thread server
found identical PCM for all 1,249 inputs (1,244 training, development and test
lines plus five extra cases including a 32-segment message).

The packaged binary also rendered a complete sentence using QEMU's Cortex-A72
and Cortex-A76 CPU models. Both WAV files matched native ARM64 output byte
for byte. This checks instruction compatibility only.

The default remains one thread. With two threads, the workers take the
remaining segment with the most phonemes first. The original index determines
the noise seed and output order. Once the queue is empty and one worker has
finished, the other can share the remaining computation. The duration model
always sees the whole segment. From 128 frames, each acoustic decoder reads
18 extra frames across the split for the spectral and adapter convolutions.
From 80 frames, each audio head reads 15 extra frames and discards three per
convolution. Spectral workers share the excitation and write disjoint output
samples in the original summation order.

## LayerNorm and AVX2 in 1.1.0

LayerNorm now uses eight partial sums for both the mean and squared deviations.
On x86-64 the binary checks for AVX2 and FMA before using wider kernels for
LayerNorm, depthwise convolution, activation and harmonic excitation.
Older CPUs keep a portable path. The activation kernel already had this
dispatch in the baseline (`bd30a68`).

### Native x86-64 synthesis

On both Linux systems we pinned one thread to logical CPU 1 at nice level 10.
Both machines ran the same binaries with the layer test's fixed input and seed 19
with the noise cache active. After five warm-ups each run timed 100
iterations from acoustic inference through spectral synthesis, excluding
text processing, PCM normalization and transport. Each cell is the median
of five runs, cycling through the three builds in table order.

| CPU | Build | Median | P95 |
| --- | --- | ---: | ---: |
| AMD Ryzen 7 PRO 5850U | Baseline | 12.169 ms | 12.479 ms |
| AMD Ryzen 7 PRO 5850U | Custom AVX2 kernels disabled | 12.172 ms | 12.382 ms |
| AMD Ryzen 7 PRO 5850U | Runtime dispatch | 11.585 ms | 11.835 ms |
| Intel Core i5-8250U | Baseline | 14.999 ms | 15.444 ms |
| Intel Core i5-8250U | Custom AVX2 kernels disabled | 15.013 ms | 15.448 ms |
| Intel Core i5-8250U | Runtime dispatch | 14.123 ms | 14.583 ms |

Compared with the baseline, runtime dispatch reduced median synthesis time
by 4.8% on the Ryzen and 5.8% on the i5. These measurements cover a single
2.1625-second segment. The historical Wyoming benchmark below includes
client work and uses different input.

The forced portable build disabled the application's wide kernels only.
Dependencies retained their own CPU detection. All three builds passed the
layer and spectrum reference tests. The lowest finite layer SNR in the new
build was 122.16 dB. The regular unit tests also passed under QEMU with a
Nehalem CPU model, which lacks AVX2.

### Apple M3 Pro and compiler options

The two-thread Wyoming benchmark used five alternating runs of 100 warm
requests per build. Times cover the complete response, excluding connection
setup and client checks. These are separate measurements from the Linux
single-segment test.

| Build | Median | P95 | Binary bytes |
| --- | ---: | ---: | ---: |
| Baseline | 12.02 ms | 12.76 ms | 5,745,920 |
| Eight-lane LayerNorm | 11.60 ms | 12.23 ms | 5,745,936 |
| Same with fat LTO | 11.63 ms | 12.14 ms | 5,330,416 |
| Same with one codegen unit | 11.66 ms | 12.40 ms | 5,381,072 |

Both compiler settings reduced binary size without improving median latency,
so the release profile stays unchanged. The new summation order affects
rounding. Across the 12 test sentences and two extra announcements the
optimized and baseline WAV files had equal lengths, a maximum difference
of four 16-bit PCM steps and minimum SNR of 80.41 dB.

## Spectral synthesis in 1.1.0

After enabling the noise cache we measured three changes to the spectral
kernel. The new code computes complex magnitudes directly, interpolates
gains before applying the exponential in a contiguous loop and evaluates
all 300 excitation samples in a frame with reduced-angle sine polynomials.
The polynomial uses the same phase for sine and cosine. It handles zero
phase explicitly to avoid dividing by zero.

On an Apple M3 Pro we alternated five release runs of commit `bad0fed`
and the optimized build with two synthesis threads. Each run included
one warm-up and 100 requests using the default two-sentence workload.
The table reports the median of each statistic across the five runs.
Use the paired baseline here when comparing results, as system load
varied between experiments.

| Warm response | With cache | With cache and optimized spectrum |
| --- | ---: | ---: |
| First chunk, median | 12.14 ms | 11.59 ms |
| Complete response, median | 12.50 ms | 11.93 ms |
| Complete response, P95 | 13.19 ms | 12.64 ms |
| Including connection and client checks, median | 14.25 ms | 13.61 ms |

For a separate single-threaded profile we summed spectrum time over 100
warm segments per run (`--runs 50`), then took the median of five runs.
The baseline took 321.13 ms. Changing the magnitude calculation alone
had little effect (320.93 ms). Adding batched gains brought this to
311.19 ms, then the trigonometric changes to 305.47 ms. Processing
contiguous frames in the final build took 279.57 ms in a separate series.

The PCM changed slightly. Across 12 test sentences, a three-sentence
announcement and a long sentence, the two Rust builds produced the same
sample counts. The largest difference was one 16-bit PCM step, with a
minimum signal-to-noise ratio of 104.09 dB. These measurements cover
Apple silicon. Check other CPU targets independently.

## Noise spectrum cache in 1.1.0

The initial cache reused noise FFTs only for segments that fit in the four-second
bank. The current server also caches the fixed prefix of longer segments for
seeds 19 and 20. It stores frames on first use and
recomputes reflected boundaries. The reversed burst signal uses the distance
from the segment end as its cache key. Single WAV generation skips the cache.

On an Apple M3 Pro we alternated five release runs of commit `31f2652` and
the cached build, using the same updated client and two synthesis threads.
Each run used a new server, one warm-up and 100 two-sentence requests.
Each cell is the median of five run statistics. The host was unpinned.
One baseline run reached 27.53 ms P95 for the complete response.

| Metric | Baseline | Cache |
| --- | ---: | ---: |
| First response including startup and client checks | 30.6 ms | 33.5 ms |
| First chunk, warm median | 13.22 ms | 12.46 ms |
| Complete response, warm median | 13.58 ms | 12.80 ms |
| Complete response, warm P95 | 14.65 ms | 13.74 ms |
| Including connection and client checks, warm median | 15.33 ms | 14.56 ms |
| Child peak RSS on macOS | 27.73 MiB | 30.95 MiB |

First chunk and complete response measure from sending the synthesis request
to receipt of the first audio block and the audio-stop event respectively.
The original end-to-end timer also includes connection setup, loudness checks
and hashing. Peak RSS can include launcher overhead.

In a separate single-threaded profile, spectral synthesis over 200 warm
segments took 773 ms before and 665 ms after caching. This is one run per
build. All 11 paired PCM hashes matched, including five short comparisons
with one, three, eight and 32 segments and a single long sentence.

Run the following with each binary after loading the reference environment.
The default workload uses two sentences and 100 measured requests. Set
`VIVIAN_PROFILE=1` for the extra per-segment timings on stderr.

```sh
. tools/env.sh
bin=target/release/vivian
"$PYTHON" tools/bench.py "$bin" 2
for workload in 1 3 8 32 long; do
    "$PYTHON" tools/bench.py "$bin" 2 --workload "$workload" --runs 5
done
VIVIAN_PROFILE=1 "$PYTHON" tools/bench.py "$bin" 1
```

## Vivian TTS 1.0.0 on Apple M3 Pro

On December 23, 2026 we ran the release build on macOS 27.3 with the bundled Alltag model. After one warm-up, the [client](../tools/bench.py) opened 100 consecutive loopback connections, varied the time and battery level in two German sentences and checked each complete response for loudness. Both runs generated 460.34 seconds of identical PCM audio. Each row represents one run without CPU pinning.

| Synthesis threads | First response including startup | Median | P95 | × real time |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 42.2 ms | 22.3 ms | 24.9 ms | 209.8 |
| 2 | 27.7 ms | 14.4 ms | 15.4 ms | 326.5 |

To repeat on macOS after [setting up the reference environment](../CONTRIBUTING.md), run the following from the repository root. The Linux-only warm CPU counter is unavailable on macOS.

```sh
cargo build --release --locked
. tools/env.sh
"$PYTHON" tools/bench.py target/release/vivian 1
"$PYTHON" tools/bench.py target/release/vivian 2
```

## Historical Linux comparison

These timings describe the original build before the removal of the second voice. On December 22, 2026 we compared the pre-release Rust build with [Vivian-HA 1.2](../referenz/) on an Intel Core i5-8250U running Linux. Each run used low scheduling priority. The server and client shared either one or two logical CPUs. CPUs 0 and 1 were on separate physical cores.

| Server | Cores | Ready | First response | Median | P95 | × real time | CPU time | Peak RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python 1.2 | 1 | 213.2 ms | 319.4 ms | 68.1 ms | 81.0 ms | 64.9 | 5.97 s | 86.5 MiB |
| Rust | 1 | 18.2 ms | 66.1 ms | 45.8 ms | 65.8 ms | 94.0 | 3.87 s | 23.2 MiB |
| Python 1.2 | 2 | 229.4 ms | 316.8 ms | 53.7 ms | 62.7 ms | 83.3 | 7.10 s | 97.5 MiB |
| Rust | 2 | 18.8 ms | 56.7 ms | 32.3 ms | 37.0 ms | 139.6 | 3.89 s | 25.6 MiB |

**Ready** measures the interval from process launch to the startup message. **First response** starts at process launch and ends after the client receives and checks the loudness of the first complete response. The operating system's file cache was left intact.

After that warm-up request, the client opened 100 new TCP connections and varied the time, battery percentage and voice. It received 449.26 seconds of speech and checked the loudness of every response. P95 is the 95th value in ascending order. Throughput divides the total audio duration by the sum of those 100 response times. Server CPU time is the difference between process readings in `/proc`. Peak RAM comes from `VmHWM`. The separately reported `maxrss` can include the Python launcher.

Each row represents one run. Additional runs of the optimized Rust build on two cores reached 137.4–139.5× real time. An earlier optimization run briefly reached a P95 of 155.3 ms. CPU frequency, system load, text length and phonetic transcription all affect results. In this historical build a second synthesis thread helped only with multiple segments.

## Benchmark the current version

Set up the [reference test environment](../CONTRIBUTING.md). The benchmark requires Linux, `taskset`, `nice`, access to CPUs 0 and 1 and a free loopback port.

```sh
cargo build --release --locked
sh tools/benchmark.sh target/release/vivian
```

Both programs use the same eSpeak NG library from the test environment. Python uses one BLAS thread per segment. The [current workload](../referenz/dauertest.py) varies the time and battery percentage and uses Alltag for every request. Compare PCM checksums between one and two threads of the same implementation. Expect small rounding differences between Rust and Python.

To profile the acoustic network, audio head and spectral synthesis separately, generate a single WAV file with system eSpeak NG installed.

```sh
VIVIAN_PROFILE=1 ./target/release/vivian -o profile.wav 'Der Akku ist zu 45 % geladen.'
```

## Audio fidelity

All 1,232 original training and development texts and 17 pronunciation checks produced the same input features as the reference. On macOS, all 12 test texts in the 1.1.0 check matched the length of the Python reference with the voiced-offset fade. Loudness rounded to −21 LUFS. The minimum signal-to-noise ratio was 77.51 dB and the median was 79.49 dB.

Here the ratio compares the energy of the reference with the energy of the difference between the two signals. Rust shares NumPy's noise samples for the first four seconds of each of the first two segments. Beyond that point, or starting with the third segment, the generators differ. On an extra three-segment example, the ratio dropped to 25.32 dB. The tests compare length and loudness for that case. Listen separately for mispronounced words, unnatural sentence endings and audible artifacts.

## Original optimization proposals for 1.1.0

The performance review by Claude Opus 5.6 suggested these experiments, in order.
Treat the expected effects as hypotheses until measured.

1. Separate connection and client checks from request latency. Report time to first audio chunk and complete response, then compare one, two, three, eight and 32 segments plus a long single segment. Use `VIVIAN_PROFILE=1` to distinguish acoustic model, audio head and spectral synthesis time.
2. Reuse noise spectra for seeds 19 and 20 in the server. Cache only the fixed four-second bank, recompute reflected boundaries and account for reversed burst noise. Expect up to about 4.7 MB of complex data. Compare cold latency, peak memory and spectrum time. Require identical PCM.
3. Profile gain exponentials, complex magnitudes and trigonometry before vectorizing the spectral kernel. Check spectrum SNR above 60 dB and compare reference audio and listening samples, especially near harmonic singularities.
4. Benchmark parallel reductions in LayerNorm and runtime AVX2/FMA dispatch on x86. Test LTO and a single codegen unit independently. Retain the portable fallback and check layer SNR above 65 dB and executable size.
5. For uneven workloads of three or more segments, compare fixed pairs with a shared work queue. Preserve output order, segment seeds and the single-thread default. Compare P95, CPU time and PCM hashes. The ARM64 results above cover this experiment.

Keep streaming separate until we know whether the consumer plays partial responses.
The current loudness and peak limits depend on the complete waveform.
