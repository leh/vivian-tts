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
