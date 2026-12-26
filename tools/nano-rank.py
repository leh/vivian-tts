"""Fit a shared linear bottleneck to teacher outputs, keeping pitch and noise fixed."""

from pathlib import Path

import numpy as np

from export import Vivian, default_model, excitation, reference_with_fade


def fit(model, texts):
    # The 1,330 outputs lie in a space of at most 160 dimensions. QR lets
    # us fit PCA there without saving all training frames or their spectra.
    weights = np.vstack([model.w[k + ".weight"] for k in ("kopf.out", "kopf.out_b")])
    basis, r = np.linalg.qr(weights.astype(np.float64))
    count = 0
    total = np.zeros(len(r))
    gram = np.zeros_like(r)

    def capture(x, key):
        nonlocal count
        if key == "kopf.out":
            values = x @ r.T
            count += len(values)
            total[:] += values.sum(axis=0)
            gram[:] += values.T @ values
        return linear(x, key)

    linear = model.linear
    model.linear = capture
    try:
        for text in texts:
            z, f0 = model.acoustic(model.encode(text))
            model.audio(z, f0, *excitation(len(z) * 300, 19))
    finally:
        model.linear = linear
    mean = total / count
    _, vec = np.linalg.eigh(gram / count - np.outer(mean, mean))
    return basis @ mean, basis @ vec[:, ::-1]


def evaluate(model, texts, mean, directions):
    keys = ("kopf.out", "kopf.out_b")
    weights = np.vstack([model.w[k + ".weight"] for k in keys])
    bias = np.concatenate([model.w[k + ".bias"] for k in keys])
    split = len(model.w["kopf.out.bias"])
    linear = model.linear
    ranks = (32, 48, 64, 96, 128, 160)
    scores = {rank: [] for rank in ranks}
    for text in texts:
        z, f0 = model.acoustic(model.encode(text))

        def render():
            return model.audio(z, f0, *excitation(len(z) * 300, 19)).astype(np.float64)

        ref = render()
        for rank in ranks:
            decoder = directions[:, :rank]
            encoder = decoder.T @ weights
            offset = bias + mean - decoder @ (decoder.T @ mean)

            def project(x, key):
                if key not in keys:
                    return linear(x, key)
                rows = slice(split) if key == keys[0] else slice(split, None)
                return ((x @ encoder.T) @ decoder[rows].T + offset[rows]).astype(np.float32)

            model.linear = project
            try:
                error = np.linalg.norm(render() - ref)
            finally:
                model.linear = linear
            scores[rank].append(20 * np.log10(np.linalg.norm(ref) / error))
    for rank, values in scores.items():
        print(f"rank {rank}: PCM SNR min {min(values):.2f}, median {np.median(values):.2f} dB")
    assert min(scores[160]) > 75, "Full rank should reproduce the teacher"


if __name__ == "__main__":
    teacher = Vivian(default_model())
    with reference_with_fade():
        params = fit(teacher, Path("referenz/train.txt").read_text().splitlines())
        evaluate(teacher, Path("referenz/dev.txt").read_text().splitlines(), *params)
