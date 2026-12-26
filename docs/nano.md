# Vivian Nano first distillation run

This CPU experiment retains Vivian's text encoder, durations, excitation
and spectral synthesis. The student takes the 116 features immediately
before the teacher's frame projection. Six residual blocks use 64 channels,
seven-tap depthwise filters with dilations 1, 2, 4, 2, 1, 1 and a 96-channel
expansion. The final layer directly predicts the voicing logit, clipped
log pitch, 1,282 main and 96 burst coefficients. The student contains
175,460 trainable parameters. Its 168-frame forward pass requires about
28.92 million multiply-accumulates excluding normalization, activations
and the retained components. No Pi latency has been measured.

## Reproduce

Use the trainer environment and run from the repository root. Allow
about 1.8 GB for cached targets. Preparing again replaces the cache and
training again replaces the checkpoint. Use a separate --folder for each
experiment. The Rust executable and bundled voice do not read these files.

```sh
PYTHON=.venv-trainer/bin/python
. ./tools/env.sh
"$PYTHON" tools/nano.py prepare
"$PYTHON" tools/nano.py train --epochs 20
"$PYTHON" tools/nano.py dev
"$PYTHON" tools/nano.py test
```

The cache holds 294,843 frames from 1,220 training sentences and 1,891
development frames. The loss combines standardized output error with
soft voicing targets and log pitch on voiced frames. Model selection
uses development loss. Epoch 19 had the lowest loss in this run.

## Results

| Split | Voicing disagreements | Median absolute pitch error | P95 pitch error | Mel error | Mel error with teacher pitch and voicing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 30/1,891 | 17.4 cents | 54.2 cents | 2.12 dB | 1.65 dB |
| Test | 33/2,088 | 15.5 cents | 49.8 cents | 2.05 dB | 1.61 dB |

Pitch statistics include only frames both models classify as voiced.
Mel error averages absolute differences in log power over 80 mel bands
and time, then over the 12 sentences in each split, before normalization.
The 600-sample analysis window advances by 150 samples at 24 kHz.

Each evaluation writes teacher, nano and fixed WAVs under target/nano-v1
in the split directory. The fixed control substitutes teacher pitch and
voicing while retaining student coefficients. It requires the teacher
decoder. All three use identical excitation seeds. Evaluation checks
that reconstructed teacher samples match the reference exactly.

The control reduces test mel error by 21%. Listen for consonant onsets
and pitch transitions before deciding whether to train a separate small
pitch branch. These metrics cannot establish perceptual equivalence.

## INT8 export and Rust synthesis

The export uses the standard asset format. It preserves the text encoder
and duration weights, folds the output scales and offsets into the final
linear layer and rounds the student matrices to symmetric signed INT8
with one scale per output. Biases and normalization parameters stay in FP32.
The model file shrinks from 1,815,444 to 526,804 bytes. The Rust runtime
selects Nano when the embedded weights contain the Nano input projection.
The standard voice remains separate.

After training, build the local validation binary and the Pi binary in
separate directories. Use the same environment as above and the
[ARMv6 toolchain](pi-zero.md#cross-compile-from-the-repository).
The build script refuses to overwrite a previously built executable.

```sh
"$PYTHON" tools/export-nano.py target/nano-v1
mkdir -p target/nano-native
cp -R target/nano-v1/assets target/nano-native/
sh tools/build-voice.sh target/nano-native
"$PYTHON" tools/check-nano.py target/nano-v1 target/nano-native/vivian
sh tools/build-voice.sh target/nano-v1 armv6
```

The check compares 24 complete WAVs with independently rounded PyTorch
weights. Native Rust with FP32 arithmetic achieved a minimum of 77.01 dB
and a median of 83.20 dB SNR against that reference. This measures port
accuracy. Comparing INT8 weights with the floating-point student in PyTorch
gave 0.515 dB mean absolute mel error and four voicing changes in 3,979
frames across three sentences. Listen especially to “Die Markise ist ganz
ausgefahren.”, “Die Rollos bleiben bis halb neun geschlossen.” and “Der Zug
fährt heute von Gleis drei.”

## Pi Zero W Rev 1.1 measurements

Both binaries ran on the same physical ARM1176 with one thread and
`--smlad`. This kernel uses signed 16-bit operands for the INT8 weights
and dynamically scaled activations. Each server warmed up once before
ten battery announcements from 0 to 9 percent. P95 is the maximum of
ten observations. The real-time factor includes 237.5 ms of padding.

| Voice | Median (ms) | P95 (ms) | Audio seconds per second |
| --- | ---: | ---: | ---: |
| Vivian SMLAD | 1422.46 | 1499.78 | 1.619 |
| Nano SMLAD | 541.86 | 584.95 | 4.243 |

For a separate 168-frame battery profile, text took 62.03 ms, Nano
157.77 ms and spectral synthesis 283.84 ms. The latter is now the
largest component. On ARMv6 the phase calculation can round bounded
turn counts directly using VFP instead of calling rintf per sample.

A second experiment alternated builds in ABBA order. The new phase
rounding produced medians of 548.29 and 531.89 ms, versus 556.70 and
544.45 ms with the old code. All four runs had identical PCM hashes.
The timing ranges overlap, so the incremental speedup remains uncertain.
The eight additional ARM1176 emulator WAVs also matched byte for byte
across the rounding change. No emulator timings are used here.

## Spectral synthesis on ARMv6

The 32-bit hard-float build now uses a 128-entry table for spectral
gains. A quadratic handles the remaining fraction of a log step.
The scalar mixer checks the five channel sizes before the loop and
accumulates the four noise terms in their original order. In the first
series, the table alone and the table with the new mixer produced the
same PCM hashes. The table changes rounding relative to earlier builds.

The following runs used the physical Pi Zero W, one SMLAD thread and
ten warm battery requests each. The baseline includes the VFP phase
rounding above. P95 is the slowest request per run. Each pair of runs
below is represented by two values per column in chronological order.

| Series and build | Median ms | P95 ms | Spectrum median ms | Audio seconds per second |
| --- | --- | --- | --- | --- |
| 1 baseline | 551.07 / 552.53 | 600.19 / 572.45 | 261.03 / 266.02 | 4.191 / 4.221 |
| 1 table | 537.94 / 551.27 | 586.71 / 858.47 | 251.53 / 254.58 | 4.335 / 3.815 |
| 1 table + mixer | 512.48 / 556.47 | 565.26 / 703.76 | 235.86 / 270.20 | 4.436 / 3.999 |
| 2 baseline | 548.89 / 538.60 | 634.00 / 588.07 | 263.49 / 258.87 | 4.142 / 4.279 |
| 2 table + mixer | 511.55 / 514.42 | 554.37 / 573.55 | 236.24 / 235.42 | 4.501 / 4.433 |
| 2 table + mixer + experimental FFT | 533.17 / 524.41 | 556.08 / 587.39 | 248.11 / 236.17 | 4.399 / 4.414 |

Each series ran top to bottom and then in reverse. One run in the first
series regressed. The second series favored the table and mixer in both
directions. The experimental 600-sample forward FFT for pitch-dependent
channels added no consistent benefit, so the existing FFT remains in use.

For “Der Akku ist zu 5 % geladen.” on the Pi, 12 of 56,100 PCM samples
changed by one 16-bit step with the table and mixer (106.11 dB SNR).
Across eight ARM1176 emulator sentences the maximum difference was
also one step (106.63–111.38 dB SNR).

## Experimental single-spectrum export

The default Nano export predicts two main spectra per 300 samples. With
`--single-spectrum`, the exporter retains the first spectrum and all four
short burst spectra per frame. The pitch and voicing outputs stay intact.
One zero row keeps the projection width even for ARMv6. This reduces the
output width from 1,380 to 740 and the model file from 526,804 to 480,724
bytes without retraining. The binary recognizes the layout from the
output width.

At 24 kHz the main window still covers 25 ms. Its step increases from
6.25 to 12.5 ms, roughly halving the number of main transforms. A sine
window gives a constant sum of squared weights at 50% overlap. Burst
processing retains its 3.125 ms step. Clip duration stays the same.

Use a separate run directory so the regular export remains available.
The first build runs locally for the comparison with Python. The second
build targets the Pi.

```sh
mkdir -p target/nano-single target/nano-single-native
cp target/nano-v1/best.pt target/nano-single/
"$PYTHON" tools/export-nano.py target/nano-single --single-spectrum
cp -R target/nano-single/assets target/nano-single-native/
sh tools/build-voice.sh target/nano-single-native
"$PYTHON" tools/check-nano.py target/nano-single target/nano-single-native/vivian --single-spectrum
sh tools/build-voice.sh target/nano-single armv6
```

On the 24 development and test sentences the independent Python
implementation and native Rust with FP32 arithmetic agreed to at least
78.05 dB waveform SNR. Against regular INT8 Nano the new hop changed
mel log power by 2.65 dB on average, with a maximum sentence mean of
2.83 dB. This larger change warrants a listening test before adoption.

On eight ARM1176 emulator sentences the mean absolute mel difference
was 2.59 dB with the sine window. Keeping the original Hann window
gave 2.94 dB using the first spectrum and 3.54 dB using the second.

### Physical Pi Zero W comparison

After an automatic update stopped competing for CPU time, the following
control runs used one SMLAD thread and ten warm battery announcements
each. Timings are milliseconds. P95 is the maximum of each set of ten.
The throughput includes the same 237.5 ms of silence in both modes.

| Main hop | Median | P95 | Text median | Network median | Spectrum median | Audio seconds per second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 150 | 532.21 | 556.67 | 62.86 | 165.11 | 247.57 | 4.362 |
| 300 | 390.78 | 411.38 | 62.71 | 124.30 | 146.44 | 5.918 |
| 300 | 400.78 | 435.88 | 62.32 | 127.04 | 150.78 | 5.776 |
| 150 | 536.68 | 581.76 | 65.66 | 162.68 | 247.85 | 4.298 |

The mean of the two latency medians fell by 25.9%. In the earlier
high-load series the respective medians were 1073.26, 803.06, 804.72
and 1057.65 ms in the same order. PCM hashes were stable within each
mode across all runs. The two modes produced different audio.
