# SPDX-License-Identifier: Apache-2.0
# Adapted from Paradee by Sahil Mahendrakar. See LICENSE-Paradee and NOTICE.
# Vivian uses only SourceFilterHead2. The decoder trunk, unused first head,
# diagnostic tensors and upstream training code have been removed.
"""Frozen differentiable source-filter head operating at 80 frames per second."""

import torch
import torch.nn.functional as F
from torch import nn

SR, FHOP = 24000, 300


def sine_bank(f0, K=64, c0=None):
    """f0 [B, frames] (80 fps) -> [B, samples] sum of K harmonics with Kokoro's fundamental phase (frame-rate
    cumulative phase, linearly interpolated between frame centres), harmonics muted above 11 kHz and where
    unvoiced. The running phase is accumulated in float64 and wrapped per frame so harmonic 64 stays exact.
    c0 [B]: phase (cycles) accumulated before this crop, so a segment's bank matches the whole sentence's."""
    _B, n = f0.shape
    dev = f0.device
    r = f0.cpu().double() * FHOP / SR  # cycles per frame
    c = (
        ((torch.cumsum(r, 1) + (0 if c0 is None else c0.cpu().double()[:, None])) % 1)
        .float()
        .to(dev)
    )
    d = F.pad(r[:, 1:], (0, 1)).float().to(dev)  # wrapped start, advance to next centre
    p = (torch.arange(n * FHOP, device=dev) + 0.5) / FHOP - 0.5
    i = p.floor().clamp(0, n - 1).long()
    fr = (p - i).clamp(0, 1)
    cyc = c[:, i] + fr * d[:, i]  # [B, samples] fundamental phase in cycles
    f0s = f0.repeat_interleave(FHOP, 1)
    k = torch.arange(1, K + 1, device=dev)[None, :, None]
    amp = ((f0s[:, None] * k < 11000) & (f0s[:, None] > 10)).float()
    return (
        (torch.sin(2 * torch.pi * k * cyc[:, None]) * amp).sum(1) * 0.1,
        cyc,
        (f0s > 10).float(),
    )


class ConvNeXt(nn.Module):
    def __init__(self, dim, mult=3):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, dim * mult)
        self.pw2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))

    def forward(self, x):
        h = self.norm(self.dw(x).transpose(1, 2))
        return x + (self.gamma * self.pw2(F.gelu(self.pw1(h)))).transpose(1, 2)


def warp_matrix(nb, G, sr=SR):
    """[nb, G] linear-interpolation weights from G points spaced evenly on a mel-like axis to nb linear STFT bins."""
    f = torch.linspace(0, sr / 2, nb)
    pos = torch.log1p(f / 700) / torch.log1p(torch.tensor(sr / 1400.0)) * (G - 1)
    i = pos.floor().clamp(0, G - 2).long()
    w = pos - i
    M = torch.zeros(nb, G)
    M[torch.arange(nb), i] = 1 - w
    M[torch.arange(nb), i + 1] += w
    return M


class SourceFilterHead2(nn.Module):
    """Second design: every part has one job. The harmonic part is a smooth filter on the sine bank: gain and phase are
    predicted at G points across frequency (mel-spaced) and interpolated, plus one pulse shift per frame (a delay of the
    whole pulse, as a fraction of the pitch period), so it cannot scramble individual bins into fake noise. Anything
    noise-like has to come from the noise part (plain + pulsing with the pitch), whose gains are also on the G points."""

    def __init__(
        self,
        in_ch=128,
        dim=160,
        blocks=4,
        n_fft=600,
        hop=150,
        K=64,
        mod=2,
        G=80,
        burst=True,
        Gb=24,
    ):
        """burst: a second noise source shaped through a short STFT (150-sample window, 75 hop: 3 ms steps, 4 per trunk
        frame) with gains at Gb points, so consonant bursts and onsets are not smeared over the 25 ms main window."""
        super().__init__()
        self.burst, self.Gb = burst, Gb
        if burst:
            self.out_b = nn.Linear(dim, 4 * Gb)
            nn.init.trunc_normal_(self.out_b.weight, std=0.02)
            nn.init.constant_(self.out_b.bias, -7.0)
            self.register_buffer("wb", torch.hann_window(150), persistent=False)
            self.register_buffer("Mb", warp_matrix(76, Gb), persistent=False)
        self.n_fft, self.hop, self.K, self.up, self.nb, self.mod, self.G = (
            n_fft,
            hop,
            K,
            FHOP // hop,
            n_fft // 2 + 1,
            mod,
            G,
        )
        self.inp = nn.Conv1d(in_ch, dim, 7, padding=3)
        self.norm0 = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([ConvNeXt(dim) for _ in range(blocks)])
        self.norm1 = nn.LayerNorm(dim)
        self.C = (
            4 + 2 * mod
        )  # harmonic log-gain, phase cos, phase sin, noise log-gain, pulsing-noise gains
        self.out = nn.Linear(dim, self.up * (self.C * G + 1))
        nn.init.trunc_normal_(self.out.weight, std=0.02)
        with torch.no_grad():
            b = self.out.bias.view(self.up, -1)
            b.zero_()
            g = b[:, : self.C * G].view(self.up, self.C, G)
            g[:, 0] = -3.0
            g[:, 1] = 1.0
            g[:, 3] = -6.0
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("M", warp_matrix(self.nb, G), persistent=False)

    def stft(self, x):
        return torch.stft(
            x, self.n_fft, self.hop, window=self.window, return_complex=True
        )

    def forward(self, x, f0, noise=None, c0=None):
        B, _, n = x.shape
        T = n * self.up
        h = self.norm0(self.inp(x).transpose(1, 2)).transpose(1, 2)
        for b in self.blocks:
            h = b(h)
        hn = self.norm1(h.transpose(1, 2))
        o = self.out(hn).view(B, T, self.C * self.G + 1)
        o = torch.cat([o, o[:, -1:]], 1)  # centred STFT has one more frame
        g = (o[..., :-1].reshape(B, T + 1, self.C, self.G) @ self.M.T).permute(
            0, 2, 3, 1
        )  # [B, C, nb, T+1]
        gh, gn = torch.exp(g[:, 0].clamp(max=6)), torch.exp(g[:, 3].clamp(max=6))
        u = torch.complex(g[:, 1], g[:, 2])
        u = u / u.abs().clamp_min(1e-4)
        with torch.no_grad():
            e, cyc, uv = sine_bank(f0, self.K, c0)
            E = self.stft(e)
            nz = torch.randn_like(e) if noise is None else noise
            Nz = self.stft(nz)
            Nm = [
                self.stft(nz * uv * fn(2 * torch.pi * m * cyc))
                for m in range(1, self.mod + 1)
                for fn in (torch.cos, torch.sin)
            ]
            f0f = torch.cat(
                [f0.repeat_interleave(self.up, 1), f0[:, -1:]], 1
            ).clamp_min(60)  # per STFT frame
            ratio = (
                torch.linspace(0, SR / 2, self.nb, device=x.device)[None, :, None]
                / f0f[:, None]
            )  # harmonic number of each bin
        shift = 0.5 * torch.tanh(o[..., -1])[:, None]  # pulse shift, cycles
        Hh = gh * u * torch.polar(torch.ones_like(ratio), 2 * torch.pi * ratio * shift)
        Nz = Nz + sum(g[:, 4 + j] * Nm[j] for j in range(2 * self.mod))
        y = torch.istft(
            E * Hh + Nz * gn, self.n_fft, self.hop, window=self.window, length=n * FHOP
        )
        if self.burst:
            gb = torch.exp(
                (self.out_b(hn).view(B, n * 4, self.Gb) @ self.Mb.T).clamp(max=6)
            ).transpose(1, 2)
            gb = torch.cat([gb, gb[..., -1:]], -1)
            with torch.no_grad():
                Nb = torch.stft(
                    nz.flip(-1), 150, 75, window=self.wb, return_complex=True
                )
            y = y + torch.istft(Nb * gb, 150, 75, window=self.wb, length=n * FHOP)
        return y
