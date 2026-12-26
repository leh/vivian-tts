"""Experimental frame-to-spectrum distillation. Run from the repository root."""

import argparse
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from export import Vivian, default_model, excitation, reference_with_fade
from vivian_cpu import istft, pcm, stft


def capture(teacher, text):
    linear = teacher.linear
    values = {}

    def record(x, key):
        y = linear(x, key)
        if key == "text.frame":
            values["input"] = x.copy()
        if key in ("text.out.1", "kopf.out", "kopf.out_b"):
            values[key] = y.copy()
        return y

    with patch.object(teacher, "linear", record):
        teacher.render(teacher.encode(text))
    pitch = values["text.out.1"][:, 80:82]
    pitch[:, 1] = pitch[:, 1].clip(-2.5, 2.5)
    return np.concatenate(
        [values["input"], pitch, values["kopf.out"], values["kopf.out_b"]], axis=1
    ).astype(np.float32)


def texts(split):
    return Path(f"referenz/{split}.txt").read_text().splitlines()


def prepare(folder):
    folder.mkdir(exist_ok=True, parents=True)
    teacher = Vivian(default_model())
    for split in ("dev", "train"):
        lengths = []
        with (folder / f"{split}.bin").open("wb") as stream:
            for text in texts(split):
                data = capture(teacher, text)
                assert data.shape[1] == 1496 and np.isfinite(data).all()
                data.tofile(stream)
                lengths.append(len(data))
        np.save(folder / f"{split}.npy", lengths)
        print(split, len(lengths), sum(lengths), flush=True)


class Block(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.dilation = dilation
        self.kernel = nn.Parameter(torch.randn(7, 64) / 7**0.5)
        self.mix = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, 64)
        )

    def forward(self, x, mask):
        d = self.dilation
        padded = F.pad(x * mask, (0, 0, 3 * d, 3 * d))
        h = sum(padded[:, i*d:i*d+x.size(1)] * w for i, w in enumerate(self.kernel))
        return x + self.mix(h)


class Nano(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Linear(116, 64)
        self.blocks = nn.ModuleList(Block(d) for d in (1, 2, 4, 2, 1, 1))
        self.output = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1380))
        self.register_buffer("center", torch.zeros(1380))
        self.register_buffer("scale", torch.ones(1380))

    def forward(self, x, mask):
        h = self.start(x)
        for block in self.blocks:
            h = block(h, mask)
        return self.output(h) * self.scale + self.center


def dataset(folder, split):
    lengths = np.load(folder / f"{split}.npy").tolist()
    data = torch.from_file(str(folder / f"{split}.bin"), size=sum(lengths)*1496)
    return data.view(-1, 1496).split(lengths)


def batch(items):
    data = nn.utils.rnn.pad_sequence(items, batch_first=True)
    mask = torch.arange(data.size(1))[None, :] < torch.tensor(list(map(len, items)))[:, None]
    return data[:, :, :116], mask.unsqueeze(-1), data[mask][:, 116:]


def loss(model, pred, target):
    error = (pred - target) / model.scale
    voice = F.binary_cross_entropy_with_logits(pred[:, 0], target[:, 0].sigmoid())
    pitch = (error[:, 1].square() * (target[:, 0] > 0)).mean()
    return error[:, 2:].square().mean() + 0.1 * (voice + pitch + error[:, 0].square().mean())


def train(folder, epochs):
    torch.manual_seed(19)
    model = Nano()
    items = sorted(dataset(folder, "train"), key=len)
    dev = batch(dataset(folder, "dev"))
    sample = torch.cat(items[::10])[:, 116:]
    model.center.copy_(sample.mean(0))
    model.scale.copy_(sample.std(0).clamp_min(0.05))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    batches = [items[i:i+12] for i in range(0, len(items), 12)]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00015)
    best = float("inf")
    for epoch in range(epochs):
        for i in torch.randperm(len(batches)):
            x, mask, target = batch(batches[i])
            pred = model(x, mask)[mask.squeeze(-1)]
            value = loss(model, pred, target)
            opt.zero_grad(set_to_none=True)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        with torch.no_grad():
            x, mask, target = dev
            pred = model(x, mask)[mask.squeeze(-1)]
            score = loss(model, pred, target).item()
            wrong = ((pred[:, 0] > 0) != (target[:, 0] > 0)).sum().item()
            print(f"epoch {epoch+1} dev {score:.5f} voicing errors {wrong}/{len(target)}", flush=True)
            if score < best:
                best = score
                torch.save(model.state_dict(), folder / "best.pt")


def render(teacher, frames):
    # Same overlap-add and excitation as Vivian.audio, starting at the two outputs.
    f0 = np.where(frames[:, 0] > 0, 200 * np.exp(frames[:, 1].clip(-2.5, 2.5) / 5), 0)
    noise, nz, burst = excitation(len(f0) * 300, 19)
    main = frames[:, 2:1284].reshape(-1, 641)
    spectrum = teacher.spectrum(np.vstack((main, main[-1])), f0, noise, nz)
    gains = np.exp((frames[:, 1284:].reshape(-1, 24) @ teacher.burst.T).clip(max=6))
    burst *= np.vstack((gains, gains[-1]))
    return istft(spectrum, 600, 150) + istft(burst, 150, 75)


def mel_db(waveform, filters):
    power = np.abs(stft(waveform, 600, 150)) ** 2
    return 10 * np.log10(np.maximum(power @ filters, 1e-8))


@torch.no_grad()
def evaluate(folder, split):
    from torchaudio.functional import melscale_fbanks

    filters = melscale_fbanks(301, 0, 12000, 80, 24000).numpy()
    teacher = Vivian(default_model())
    model = Nano()
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    model.eval()
    print("student parameters", sum(p.numel() for p in model.parameters()))
    errors, cents, mel, fixed = [], [], [], []
    out = folder / split
    out.mkdir(exist_ok=True)
    for i, text in enumerate(texts(split)):
        data = capture(teacher, text)
        x, mask, target = batch([torch.from_numpy(data)])
        pred = model(x, mask)[0].numpy()
        ref = target.numpy()
        voiced = ref[:, 0] > 0
        both = voiced & (pred[:, 0] > 0)
        errors.extend(voiced != (pred[:, 0] > 0))
        delta = pred[both, 1].clip(-2.5, 2.5) - ref[both, 1]
        cents.extend(np.abs(delta) * (1200 / (5 * np.log(2))))
        original = render(teacher, ref)
        np.testing.assert_array_equal(original, teacher.render(teacher.encode(text)))
        student = render(teacher, pred)
        hybrid = render(teacher, np.column_stack((ref[:, :2], pred[:, 2:])))
        reference = mel_db(original, filters)
        mel.append(np.abs(reference - mel_db(student, filters)).mean())
        fixed.append(np.abs(reference - mel_db(hybrid, filters)).mean())
        for name, audio in (("teacher", original), ("nano", student), ("fixed", hybrid)):
            with wave.open(str(out / f"{i+1:02}-{name}.wav"), "wb") as stream:
                stream.setparams((1, 2, 24000, 0, "NONE", ""))
                stream.writeframes(pcm(audio))
    print(split, "voicing errors", sum(errors), "/", len(errors))
    print("absolute pitch error in cents, median and P95", np.percentile(cents, [50, 95]))
    print("mean absolute mel error in dB", np.mean(mel), "teacher pitch", np.mean(fixed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "dev", "test"])
    parser.add_argument("--folder", type=Path, default=Path("target/nano-v1"))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.action == "prepare":
        prepare(args.folder)
    elif args.action == "train":
        if args.epochs < 1:
            parser.error("--epochs must be positive")
        train(args.folder, args.epochs)
    else:
        with reference_with_fade():
            evaluate(args.folder, args.action)
