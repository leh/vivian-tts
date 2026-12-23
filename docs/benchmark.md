# Performance and audio comparison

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

Each row represents one run. Additional runs of the optimized Rust build on two cores reached 137.4–139.5× real time. An earlier optimization run briefly reached a P95 of 155.3 ms. CPU frequency, system load, text length and phonetic transcription all affect results. A second synthesis thread only helps with multiple segments.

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

All 1,232 original training and development texts and 17 pronunciation checks produced the same input features as the reference. In a local macOS check of the fine-tuned Alltag build, all 12 test texts produced audio of the same length as the Python reference. Loudness rounded to −21 LUFS. The minimum signal-to-noise ratio was 79.31 dB and the median was 83.61 dB.

Here the ratio compares the energy of the reference with the energy of the difference between the two signals. Rust shares NumPy's noise samples for the first four seconds of each of the first two segments. Beyond that point, or starting with the third segment, the generators differ. On an extra three-segment example, the ratio dropped to 25.32 dB. The tests compare length and loudness for that case. Listen separately for mispronounced words, unnatural sentence endings and audible artifacts.

## Optimization priorities for 1.0.1

The performance review by Claude Opus 5.6 suggested these experiments, in order.
Treat the expected effects as hypotheses until measured.

1. Separate connection and client checks from request latency. Report time to first audio chunk and complete response, then compare one, two, three, eight and 32 segments plus a long single segment. Use `VIVIAN_PROFILE=1` to distinguish acoustic model, audio head and spectral synthesis time.
2. Reuse noise spectra for seeds 19 and 20 in the server. Cache only the fixed four-second bank, recompute reflected boundaries and account for reversed burst noise. Expect up to about 4.7 MB of complex data. Compare cold latency, peak memory and spectrum time. Require identical PCM.
3. Profile gain exponentials, complex magnitudes and trigonometry before vectorizing the spectral kernel. Check spectrum SNR above 60 dB and compare reference audio and listening samples, especially near harmonic singularities.
4. Benchmark parallel reductions in LayerNorm and runtime AVX2/FMA dispatch on x86. Test LTO and a single codegen unit independently. Retain the portable fallback and check layer SNR above 65 dB and executable size.
5. For uneven workloads of three or more segments, compare fixed pairs with a shared work queue. Preserve output order, segment seeds and the two-thread default. Compare P95, CPU time and PCM hashes.

Keep streaming separate until we know whether the consumer plays partial responses.
The current loudness and peak limits depend on the complete waveform.
