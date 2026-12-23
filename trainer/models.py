"""The trainable Vivian-HA acoustic network and source-filter adapter."""

import torch
import torch.nn.functional as F
from torch import nn


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(83, 144, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(144, 144, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(144, 128, 1),
        )

    def forward(self, spec, f0, style):
        voice = (f0 > 0).float()
        logf = (f0.clamp(min=90) / 200).log() * voice
        c = torch.stack([voice, logf * 5, style[:, None].float().expand_as(f0)], dim=1)
        return self.net(torch.cat([spec, c], dim=1))


class Layer(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 5, padding=2 * dilation, dilation=dilation)
        self.out = nn.Sequential(nn.SiLU(), nn.Dropout(0.1), nn.Linear(width, width))

    def forward(self, x, valid):
        h = self.norm(x) * valid
        return (x + self.out(self.conv(h.transpose(1, 2)).transpose(1, 2))) * valid


def expand(d):
    # Encode the width and position of each frame within its phoneme.
    total = d.sum(-1)
    pos = torch.arange(int(total.max()))[None, :].expand(len(d), -1).contiguous()
    active = (pos < total[:, None]).unsqueeze(-1)
    right = d.cumsum(-1)
    indices = torch.searchsorted(right, pos, right=True).clamp(max=d.shape[1] - 1)
    width = torch.gather(d, 1, indices).float().clamp(min=1)
    r = torch.gather(right, 1, indices) - pos - 0.5
    l = width - r
    timing = torch.stack(
        [l / width - 0.5, width.log() - 0.5, l.clamp(0, 8) / 8, r.clamp(0, 8) / 8], -1
    )
    return indices, timing, active


class Voice(nn.Module):
    def __init__(self, n, width=112):
        super().__init__()
        self.phoneme = nn.Embedding(n, width, padding_idx=0)
        self.stress = nn.Embedding(3, width)
        self.other = nn.Linear(5, width)
        self.style = nn.Embedding(2, width)
        self.text = nn.ModuleList(Layer(width, d) for d in (1, 2, 4, 1))
        self.dur = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.frame = nn.Linear(width + 4, width)
        self.spectral = nn.ModuleList(Layer(width, d) for d in (1, 2, 4, 1))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 82))

    def forward(self, features, mode, d=None):
        phone = features[:, :, 0]
        exists = (phone != 0).unsqueeze(-1)
        style = self.style(mode)[:, None]
        h = (
            self.phoneme(phone)
            + self.stress(features[:, :, 1]) * 0.35
            + self.other(features[:, :, 2:].float())
            + style * 0.4
        ) * exists
        for layer in self.text:
            h = layer(h, exists)
        logdur = self.dur(h).squeeze(-1) + 1.6
        if d is None:
            span = logdur.clamp(0, 3.8).expm1()
            # Round cumulative boundaries so short phonemes do not accumulate drift.
            span = torch.where(phone > 3, span.clamp(min=1), span) * exists.squeeze(-1)
            ends = span.cumsum(1).round().long()
            d = F.pad(ends, (1, 0)).diff(dim=1)
        indices, timing, active = expand(d)
        seq = torch.gather(h, 1, indices.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        y = self.frame(torch.cat([seq + style * 0.3, timing], dim=-1)) * active
        for layer in self.spectral:
            y = layer(y, active)
        out = self.out(y)
        return logdur, out[:, :, :80], out[:, :, 80], out[:, :, 81], active.squeeze(-1)
