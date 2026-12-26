"""Generate real projection inputs after tools/export.py --check."""

from pathlib import Path

import numpy as np

weights = np.load("referenz/Vivian-HA/vivian-int8.npz")
folder = Path("target/smlad")
folder.mkdir(exist_ok=True, parents=True)


def vector(key, width):
    return np.fromfile(Path("target/vectors") / key, "<f4").reshape(-1, width)


def case(name, x, stride):
    key = name + ".weight"
    w = weights[key]
    if w.ndim == 3:
        w = w.transpose(0, 2, 1)
    n = len(w)
    k = w.size // n
    m = (x.size - k) // stride + 1
    assert w.dtype == np.int8 and x.size == (m - 1) * stride + k
    windows = np.lib.stride_tricks.sliding_window_view(x.ravel(), k)[::stride]
    scale = weights[key + ".scale"].astype(np.float64).reshape(n)
    predicted = windows @ (w.reshape(n, k) * scale[:, None]).T + weights[name + ".bias"]
    reference = vector(name, n)
    assert np.linalg.norm(predicted - reference) < 1e-5 * np.linalg.norm(reference)
    with (folder / name).open("wb") as f:
        np.array([m, k, n, stride], "<u4").tofile(f)
        w.tofile(f)
        weights[key + ".scale"].astype("<f4").tofile(f)
        weights[name + ".bias"].astype("<f4").tofile(f)
        x.astype("<f4").tofile(f)


case("kopf.blocks.0.pw1", vector("kopf.blocks.0.norm", 160), 160)
a = vector("kopf.blocks.0.pw1", 480)
gelu = a / (1 + np.exp(-1.5957692 * a * (1 + 0.044715 * a * a)))
case("kopf.blocks.0.pw2", gelu, 480)
case("kopf.out", vector("kopf.norm1", 160), 160)
padded = np.pad(vector("text.spectral.0.norm", 112), ((2, 2), (0, 0)))
case("text.spectral.0.conv", padded, 112)
