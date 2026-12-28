# ARMv6 experiments after Vivian 1.2

The [Pi Zero W baseline](benchmark.md#original-raspberry-pi-zero-w-rev-11)
is 1,941.54 ms per warm battery announcement. A tenfold speedup would
require about 194 ms. For “Der Akku ist zu 5 % geladen.” the acoustic
network took 542 ms, the audio head 1,101 ms and spectral synthesis 283 ms.
Even eliminating the neural network would miss the target. The measured
throughput includes 237.5 ms of silence added to each waveform.

## Measuring signed dual multiply-adds

The [standalone benchmark](../tools/smlad.rs) uses the current FP32 kernel
as its baseline. It reads real weights and intermediate inputs from a
173-frame development example. The input generator checks each layer
against the exported reference. Both kernels pack weights before timing.
The SMLAD version sign-extends the original signed bytes into halfwords.
The timed part includes activation scaling to ±32,767 per input window,
packing two samples per word, 2×2 integer dot products, conversion to
FP32, rescaling and bias. The accumulator check requires each weight row's
sum of absolute values times 32,768 to fit in signed 32 bits.

The two-frame variant reads each weight tile once for a pair of windows.
The eight-frame variant reuses it across up to four pairs. Both must give
identical results, including the final partial batch. SNR compares layer
outputs to FP32. It cannot establish perceptual transparency.

### Pi Zero W Rev 1.1 results

Times in milliseconds include the input and output conversions. Speedup
is the FP32 median divided by the eight-frame SMLAD median.

| Projection | FP32 | SMLAD 2 frames | SMLAD 8 frames | Speedup | Layer SNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Head block 0, 160 → 480 | 76.57 | 63.38 | 37.76 | 2.03× | 93.72 dB |
| Head block 0, 480 → 160 | 74.66 | 64.86 | 40.62 | 1.84× | 88.26 dB |
| Head output, 160 → 1282 | 211.91 | 200.63 | 105.60 | 2.01× | 102.75 dB |
| Spectral convolution, 560 → 112 | 61.93 | 55.84 | 34.98 | 1.77× | 101.42 dB |

The largest gain came from reusing weights across eight frames. The FP32
baseline uses four frames. An eight-frame FP32 control would help isolate
the benefit from changing precision. The standalone experiment and the
optional runtime mode now use the same kernel.

### Reproduce

From the repository root, use the [reference environment](../CONTRIBUTING.md)
and [ARMv6 cross compiler](pi-zero.md#cross-compile-from-the-repository).

```sh
. ./tools/env.sh
"$PYTHON" tools/export.py --check
"$PYTHON" tools/smlad-input.py
VIVIAN_LINUX_ARCH=armv6 rustc --edition=2021 --target arm-unknown-linux-gnueabihf \
  -C linker="$PWD/tools/link-linux" -C opt-level=3 -C strip=symbols \
  --out-dir target/smlad tools/smlad.rs
```

Copy `smlad`, `kopf.*` and `text.spectral.0.conv` from `target/smlad`
to a fresh directory on the Pi. Run `./smlad kopf.* text.spectral.0.conv`
three times with three seconds between runs. Each run warms up each
kernel, times seven evaluations per kernel and reverses the order on
alternate iterations. Report the median of the three run medians.

## Complete synthesis on the Pi Zero W

The `--smlad` mode batches eight frames for 11 dense head
projections and all three adapter convolutions. All text layers, including
pitch and voicing, use FP32. Current ARMv6 builds select SMLAD automatically. Use `--fp32`
to run the entire model in floating point.

Both measurements used the same binary on the original Pi Zero W Rev 1.1.
Each server handled one warm-up and ten timed battery requests (0–9 percent)
on a single thread, first FP32 and then SMLAD. P95 is the maximum of ten.
The median dropped by 25.5%. Throughput includes trailing silence.

| Mode | Median (ms) | P95 (ms) | Audio seconds per second |
| --- | ---: | ---: | ---: |
| `--fp32` | 1911.52 | 2014.93 | 1.208 |
| `--smlad` | 1423.18 | 1478.99 | 1.640 |

For a separate 168-frame profile of “Der Akku ist zu 5 % geladen.”,
acoustics, head and spectrum took 500.50, 1107.28 and 310.86 ms in FP32
and 483.05, 651.16 and 286.27 ms with SMLAD. The spectrum code is unchanged.
These single observations are subject to timing variation.

To repeat on the Pi with the current binary and `bench-device.py` together,
run the following from their directory.

```sh
python3 - <<'PYTHON'
import runpy
run = runpy.run_path("bench-device.py")["run"]
for mode in ("--fp32", "--smlad"):
    print(mode, flush=True)
    run("./vivian", 1, 10, 0, mode)
PYTHON
```

On the same Pi, a one-thread Wyoming comparison covered 12 German inputs
including times, negative temperatures, questions and multi-sentence alerts.
Automatic selection and explicit `--smlad` produced identical PCM for every
input. Against `--fp32`, sample counts matched and PCM SNR ranged from
78.13 to 79.85 dB (median 78.89 dB). The largest absolute difference was
five 16-bit steps. These measurements do not measure listener preference.

## Architecture review

Independent reviews by Astra 6.3 (xhigh) and Claude Opus 5.6 (high)
identified two separate constraints.

- The 168-frame battery example needs roughly 248 million multiply-accumulates
  including 31 text positions. The eight pointwise projections alone account
  for 614,400 operations per frame. Astra proposed keeping the duration model
  and distilling the rest into six depthwise-separable blocks with 64 channels,
  a 96-channel expansion and a rank-32 output. This would reduce the example
  to about 31 million multiply-accumulates. Compare against a full-rank output
  to isolate quality loss. These are operation counts, not measured latencies.
- The spectrum needs a separate experiment. Opus proposed generating one
  spectral row per frame instead of two. Test plosives and short transients
  carefully before changing the current 150-sample hop. Earlier playback
  through streaming would change perceived latency but would not meet the
  throughput goal, and the loudness calculation currently needs the entire clip.

Astra simulated per-window INT16 quantization with the Python reference
on 1,244 train, development and test texts. The head and adapter together
gave a median PCM SNR of 78.99 dB and a minimum of 77.25 dB. Extending
quantization to the frame projection and spectral decoder caused one
voicing change across 298,822 frames. The minimum fell to 6.24 dB on
“Ich kann die Erinnerung am Montag um vierzehn Uhr einundvierzig wiederholen.”
Keep the pitch path in FP32. Six ARM1176 emulator comparisons of final
16-bit WAVs gave 78.40–79.65 dB SNR against FP32 and a maximum difference
of three quantization steps. One and two SMLAD threads produced identical
WAVs for each sentence. A blind listening test is still needed.

On the physical Pi the battery WAVs both contained 56,100 samples.
SMLAD achieved 78.83 dB SNR against FP32, with a peak absolute difference
of two 16-bit steps. Compare modes within the same environment. The Pi
used eSpeak NG 1.52.0 and the emulator used 1.51. The latter produced
56,700 samples for the battery sentence in both modes.

## Nano output bottleneck

Run the following with the Python reference environment.

```sh
. ./tools/env.sh
"$PYTHON" tools/nano-rank.py
```

The experiment fits a shared PCA basis to the teacher's main and burst
outputs on 1,220 training sentences. It reconstructs both projections
while keeping all earlier layers, pitch and excitation fixed. The table
compares floating-point waveforms before normalization on 12 development
sentences. The full-rank control checks the reconstruction.

| Rank | Minimum SNR (dB) | Median SNR (dB) |
| ---: | ---: | ---: |
| 32 | 15.96 | 18.06 |
| 48 | 18.72 | 21.10 |
| 64 | 20.87 | 24.42 |
| 96 | 28.64 | 29.88 |
| 128 | 34.32 | 37.21 |
| 160 | 125.62 | 127.36 |

PCA minimizes squared projection error. It gives no special weight to
audible errors. Start distillation with a direct output layer as a control
and compare a learned bottleneck using a spectral loss and blind listening.
These results only measure linear compression of the frozen teacher.
