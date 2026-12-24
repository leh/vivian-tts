"""Export Rust model assets and generate the Vivian-HA reference test vectors."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "referenz/Vivian-HA"))
from vivian_cpu import Vivian, default_model, excitation, source
from vivian_lautung import APPROX, PRONUNCIATIONS
from zahlen import MONTHS, ONES, TENS, UNITS


def export(folder, model=None):
    with np.load(model or default_model(), allow_pickle=False) as archive:
        write_assets(folder, archive)


def write_assets(folder, archive):
    if archive["text.style.weight"].shape != (1, 112) or archive["adapter.net.0.weight"].shape != (144, 82, 3):
        raise ValueError("Expected the single-voice Vivian model")
    meta = {
        "vocab": json.loads(str(archive["vocab"])),
        "approx": APPROX,
        "words": PRONUNCIATIONS,
        "months": MONTHS,
        "ones": ONES,
        "tens": TENS,
        "units": UNITS,
        "layers": [],
    }
    with (folder / "model.bin").open("wb") as stream:
        for key in archive.files:
            if key in ("epoch", "vocab") or key.endswith(".scale"):
                continue
            x = archive[key]
            meta["layers"].append([key, x.shape])
            if x.ndim == 1:
                x.astype("<f4").tofile(stream)
                continue
            if x.ndim not in (2, 3) or x.dtype != np.int8:
                raise ValueError(f"Unexpected tensor {key}")
            if x.ndim == 3:
                x = x.transpose(0, 2, 1)
            scale = archive[key + ".scale"]
            if scale.size != len(x):
                raise ValueError(f"Wrong number of scales for {key}")
            scale.astype("<f4").tofile(stream)
            x.tofile(stream)
    (folder / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False), encoding="utf-8"
    )
    with (folder / "noise.bin").open("wb") as stream:
        for seed in [19, 20]:
            excitation(96000, seed)[0].astype("<f4").tofile(stream)


def reference_with_fade():
    """Apply the intentional voiced-offset change only during reference renders."""

    def faded_source(f0):
        harmonic, cycles, voiced = source(f0)
        ends = np.flatnonzero((f0 > 10) & (np.r_[f0[1:], 0] == 0))
        frames = harmonic.reshape(-1, 300)
        t = np.linspace(0, 1, 24)
        frames[ends, 126:150] *= 1 - 3 * t**2 + 2 * t**3
        frames[ends, 150:] = 0
        return harmonic, cycles, voiced

    return patch("vivian_cpu.source", faded_source)


def vectors():
    model = Vivian(default_model())
    folder = Path("target/vectors")
    folder.mkdir(exist_ok=True, parents=True)

    def save(key, x):
        x.astype("<f4").tofile(folder / key)

    inputs = model.encode(Path("referenz/dev.txt").read_text().splitlines()[2])
    save("input", inputs)

    def recording(fn):
        def trace(x, key, *args):
            y = fn(x, key, *args)
            save(key, y)
            return y

        return trace

    for method in ("linear", "conv", "norm"):
        setattr(model, method, recording(getattr(model, method)))
    z, f0 = model.acoustic(inputs)
    save("f0", f0)
    with reference_with_fade():
        save("audio", model.audio(z, f0, *excitation(len(z) * 300, 19)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify the embedded assets without replacing them",
    )
    args = parser.parse_args()
    assets = Path("assets")
    Path("target").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        export(Path(tmp))
        for file in sorted(Path(tmp).iterdir()):
            dest = assets / file.name
            if args.check:
                if not dest.is_file() or file.read_bytes() != dest.read_bytes():
                    raise SystemExit(f"{dest} differs from the export")
            else:
                assets.mkdir(exist_ok=True)
                file.replace(dest)
    vectors()
