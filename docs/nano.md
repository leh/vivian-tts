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
