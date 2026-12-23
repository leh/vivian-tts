"""Train the CTC recognizer and align a known transcript to each recording."""

import random
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .checkpoint import Best
from .data import batches, pad


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation),
            nn.BatchNorm1d(width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Conv1d(width, width, 1),
            nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return F.silu(self.net(x) + x)


def network(n):
    return nn.Sequential(
        nn.Conv1d(100, 96, 5, padding=2),
        nn.BatchNorm1d(96),
        nn.SiLU(),
        *(Block(96, d) for d in [1, 2, 4, 1]),
        nn.Conv1d(96, n, 1),
    )


def errors(a, b):
    v = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        w = [i]
        for j, y in enumerate(b):
            w.append(min(v[j + 1] + 1, w[-1] + 1, v[j] + int(x != y)))
        v = w
    return v[-1]


def step(model, rows):
    x = pad(rows, "mel").transpose(1, 2)
    scores = model(x).permute(2, 0, 1).log_softmax(-1)
    loss = F.ctc_loss(
        scores,
        pad(rows, "phones"),
        [r["frames"] for r in rows],
        [len(r["phones"]) for r in rows],
    )
    return loss, scores.transpose(0, 1)


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    loss = 0.0
    err, total = Counter(), Counter()
    for batch in batches(rows, 16):
        value, scores = step(model, batch)
        loss += value.item() * len(batch)
        for r, p in zip(batch, scores):
            decoded = torch.unique_consecutive(p[: r["frames"]].argmax(1))
            err[r["style"]] += errors(
                decoded[decoded > 0].tolist(), r["phones"].tolist()
            )
            total[r["style"]] += len(r["phones"])
    return loss / len(rows), {k: round(err[k] / total[k], 4) for k in total}


def forced(scores, target):
    # CTC paths alternate between blanks and phoneme states.
    seq = np.zeros(2 * len(target) + 1, dtype=int)
    seq[1::2] = target
    size = len(seq)
    prev = np.full(size, -np.inf)
    prev[0] = 0
    skip = np.zeros(size, dtype=bool)
    skip[2:] = (seq[2:] != 0) & (seq[2:] != seq[:-2])
    trans = np.full((3, size), -np.inf)
    back = np.empty((len(scores), size), dtype=np.int8)
    for t, frame in enumerate(scores):
        trans[0] = prev
        trans[1, 1:] = prev[:-1]
        trans[2, 2:] = prev[:-2]
        trans[2, ~skip] = -np.inf
        back[t] = trans.argmax(0)
        prev = trans.max(0) + frame[seq]
    j = size - 2 + prev[-2:].argmax()
    if not np.isfinite(prev[j]):
        raise ValueError("No valid CTC alignment for this recording")
    path = np.empty(len(scores), dtype=int)
    for t in reversed(range(len(scores))):
        path[t] = j
        j -= int(back[t, j])
    assert j == 0
    return path


def assign(scores, target):
    path = forced(scores, target)
    positions = np.arange(1, 2 * len(target), 2)
    first = np.searchsorted(path, positions)
    last = np.searchsorted(path, positions, side="right") - 1
    assert (last >= first).all()
    # Split intervening blanks equally between adjacent phonemes.
    edges = (last[:-1] + first[1:] + 1) // 2
    start = max(0, first[0] - 3)
    end = min(len(path), last[-1] + 4)
    d = np.diff(np.r_[0, start, edges, end, len(path)])
    assert d.sum() == len(scores) and (d[1:-1] >= 1).all()
    return d


def train_aligner(train, dev, vocab, epochs, output):
    torch.manual_seed(8391)
    rng = random.Random(771)
    frames = torch.cat([r["mel"] for r in train])
    mean, std = frames.mean(0), frames.std(0).clamp(min=0.1)
    del frames
    for row in train + dev:
        row["mel"].sub_(mean).div_(std)
    model = network(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=0.0002)
    best = Best(output / "aligner.pt")
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch in batches(train, 16, rng):
            opt.zero_grad(set_to_none=True)
            loss, _ = step(model, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            running += loss.item() * len(batch)
        lr.step()
        metric, per = evaluate(model, dev)
        best.update(
            model,
            epoch,
            running / len(train),
            metric,
            vocab=vocab,
            mean=mean,
            std=std,
            per=per,
        )
        print(f"  phoneme error rate {per}", flush=True)
    best.restore(model)
    return model


def rescale(durations, frames):
    """Move cumulative CTC boundaries from a 256-sample hop to a 300-sample hop."""
    edges = np.rint(durations.cumsum() * frames / durations.sum()).astype(np.int64)
    return torch.from_numpy(np.diff(np.r_[0, edges]))


@torch.no_grad()
def align(model, rows):
    for batch in batches(rows, 16):
        logits = model(pad(batch, "mel").transpose(1, 2))
        scores = logits.transpose(1, 2).log_softmax(-1).numpy()
        for row, logp in zip(batch, scores, strict=True):
            durations = assign(logp[: row["frames"]], row["phones"].numpy())
            row["durations"] = rescale(durations, len(row["freq"]))
            del row["mel"], row["phones"]
