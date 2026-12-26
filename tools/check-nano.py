"""Check a native Nano binary against independent per-row rounding in PyTorch."""

import argparse
from copy import deepcopy
import subprocess
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from torchaudio.functional import melscale_fbanks

from nano import Nano, Vivian, capture, default_model, mel_db, pcm, reference_with_fade, render, texts
from vivian_cpu import excitation, hann, istft, stft


def single_spectrum(teacher, frames):
    # Evaluate both rows with the existing reference and keep even centres.
    # Repeat the last retained row for the final reflected window.
    f0 = np.where(frames[:, 0] > 0, 200 * np.exp(frames[:, 1].clip(-2.5, 2.5) / 5), 0)
    noise, _, burst = excitation(len(f0) * 300, 19)
    rows = frames[:, 2:1284].reshape(-1, 641)
    sine = np.sqrt(hann(600))
    with patch("vivian_cpu.hann", lambda n: sine if n == 600 else hann(n)):
        base = stft(noise, 600, 150)
        spectrum = teacher.spectrum(np.vstack((rows, rows[-2])), f0, noise, base)
        main = istft(spectrum[::2], 600, 300)
    gains = np.exp((frames[:, 1284:].reshape(-1, 24) @ teacher.burst.T).clip(max=6))
    return main + istft(burst * np.vstack((gains, gains[-1])), 150, 75)


@torch.no_grad()
def check(run, binary, single):
    teacher = Vivian(default_model())
    model = Nano()
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True))
    floating = deepcopy(model)
    filters = melscale_fbanks(301, 0, 12000, 80, 24000).numpy()
    flips = frames = 0
    mel_errors = []
    hop_errors = []
    for key, tensor in model.named_parameters():
        if tensor.ndim == 2:
            axis = 0 if key.endswith(".kernel") else 1
            scale = tensor.abs().amax(dim=axis, keepdim=True) / 127
            scale[scale == 0] = 1
            tensor.copy_((tensor / scale).round() * scale)

    scores = []
    with tempfile.TemporaryDirectory() as tmp, reference_with_fade():
        for i, text in enumerate(texts("dev") + texts("test")):
            x = torch.from_numpy(capture(teacher, text)[:, :116])
            mask = torch.ones(1, len(x), 1)
            outputs = model(x[None], mask)[0].numpy()
            baseline = floating(x[None], mask)[0].numpy()
            flips += np.count_nonzero((outputs[:, 0] > 0) != (baseline[:, 0] > 0))
            frames += len(outputs)
            audio = render(teacher, outputs)
            delta = mel_db(render(teacher, baseline), filters) - mel_db(audio, filters)
            mel_errors.append(np.abs(delta).mean())
            if single:
                reduced = single_spectrum(teacher, outputs)
                hop_errors.append(np.abs(mel_db(audio, filters) - mel_db(reduced, filters)).mean())
                audio = reduced
            ref = np.frombuffer(pcm(audio), "<i2").astype(float)
            path = Path(tmp) / f"{i}.wav"
            subprocess.run([binary, "--fp32", "-o", path, text], check=True)
            with wave.open(str(path)) as stream:
                assert stream.getparams()[:3] == (1, 2, 24000)
                actual = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
            assert actual.shape == ref.shape, text
            scores.append(20 * np.log10(np.linalg.norm(ref) / np.linalg.norm(actual - ref)))
            print(i, round(scores[-1], 2), text)
    print("Weight quantization: voicing changes", flips, "/", frames, "mel MAE (dB)", np.mean(mel_errors))
    if single:
        print("Single-spectrum mel MAE (dB), mean and maximum", np.mean(hop_errors), max(hop_errors))
    print("SNR min/median", min(scores), np.median(scores))
    assert np.min(scores) > 60, "Nano output differs from quantized PyTorch"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--single-spectrum", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    check(args.run, args.binary, args.single_spectrum)
