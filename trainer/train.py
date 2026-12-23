"""Optimize the adapter and the German acoustic network independently."""

import random

import torch
import torch.nn.functional as F
import torchaudio
from torch import nn

from .checkpoint import Best
from .data import CROP, batches, pad
from .head import FHOP as HOP
from .head import SR


def mel(n):
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=SR,
        n_fft=n,
        hop_length=n // 4,
        n_mels=64 if n > 512 else 40,
        power=1,
    )


def crops(rows, n, rng):
    x, y, f, s = [], [], [], []
    for row in rows:
        i = rng.randint(0, len(row["freq"]) - n)
        x.append(row["spec"][i : i + n].T)
        y.append(row["audio"][i * HOP : (i + n) * HOP])
        f.append(row["freq"][i : i + n])
        s.append(row["mode"])
    return torch.stack(x), torch.stack(y), torch.stack(f), torch.tensor(s)


def masked(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def losses(model, b):
    text = pad(b, "features")
    mode = torch.tensor([r["mode"] for r in b])
    d = pad(b, "durations")
    pred, spec, uv, height, active = model(text, mode, d)
    goal = pad(b, "spec")
    f0 = pad(b, "freq")
    target = torch.log1p(d.float())
    dur = masked((pred - target).square(), text[:, :, 0] > 0)
    rec = masked((spec - goal).abs().mean(-1), active)
    slope = masked((spec.diff(dim=1) - goal.diff(dim=1)).abs().mean(-1), active[:, 1:])
    voice = masked(
        F.binary_cross_entropy_with_logits(uv, (f0 > 0).float(), reduction="none"),
        active,
    )
    pitch = masked((height - 5 * (f0.clamp(min=100) / 200).log()).abs(), f0 > 0)
    return torch.stack([rec, slope, dur, voice, pitch])


def train_adapter(model, head, train, dev, steps, output, *, scratch):
    """Backpropagate through the frozen head to fit the 83-to-128 adapter."""
    torch.manual_seed(715)
    rng = random.Random(505)
    bench = crops(dev, CROP, random.Random(13))
    fixed = torch.randn_like(bench[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002 if scratch else 0.00065)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    transforms = [mel(k) for k in (512, 1024)]
    best = Best(output / "adapter.pt")

    def loss(batch, noise=None):
        spec, target, freq, style = batch
        controls = model(spec, freq, style)
        audio = head(controls, freq, noise=noise)
        return sum(
            F.l1_loss((t(audio) + 0.002).log(), (t(target) + 0.002).log())
            for t in transforms
        )

    for i in range(1, steps + 1):
        batch = rng.sample(train, min(6, len(train)))
        spec, audio, freq, style = crops(batch, CROP, rng)
        # Allow small errors in spectra predicted by the text model.
        spec = spec + torch.randn_like(spec) * 0.04
        opt.zero_grad(set_to_none=True)
        objective = loss((spec, audio, freq, style))
        objective.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if i % 100 == 0 or i in (1, steps):
            with torch.no_grad():
                metric = loss(bench, fixed).item()
            best.update(model, i, objective.item(), metric)
    best.restore(model)


def train_voice(model, train, dev, vocab, epochs, output, *, scratch):
    """Use measured durations for the reconstruction, slope, voicing and pitch losses."""
    torch.manual_seed(322)
    rng = random.Random(331)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0017 if scratch else 0.00075)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.00012)
    weights = torch.tensor([1.0, 0.28, 0.32, 0.10, 0.043])
    best = Best(output / "voice.pt")
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in batches(train, 16, rng):
            opt.zero_grad(set_to_none=True)
            loss = losses(model, batch) @ weights
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            running += loss.item() * len(batch)
        lr.step()
        model.eval()
        with torch.no_grad():
            validation = sum(losses(model, b) * len(b) for b in batches(dev, 12)) / len(
                dev
            )
            metric = (validation @ weights).item()
        best.update(
            model,
            epoch,
            running / len(train),
            metric,
            vocab=vocab,
            night="hauch",
            losses=validation,
        )
    return best.restore(model)
