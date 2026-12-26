"""Export a separate Nano voice with per-output INT8 weight scales."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from nano import Nano


def export(run, single_spectrum=False):
    model = Nano()
    model.load_state_dict(torch.load(run / "best.pt", weights_only=True))
    root = Path("assets")
    meta = json.loads((root / "meta.json").read_text())
    target = run / "assets"
    target.mkdir(exist_ok=True)
    layers = []
    with (target / "model.bin").open("wb") as stream:
        # Keep the original duration model and text encoder byte for byte.
        with (root / "model.bin").open("rb") as source:
            for name, shape in meta["layers"]:
                size = 4 * shape[0] + (int(np.prod(shape)) if len(shape) > 1 else 0)
                data = source.read(size)
                if len(data) != size:
                    raise ValueError(name)
                if name.startswith(("text.phoneme.", "text.stress.", "text.style.",
                                    "text.other.", "text.text.", "text.dur.")):
                    layers.append((name, shape))
                    stream.write(data)
            assert not source.read(1)

        def write(name, tensor):
            values = tensor.detach().numpy()
            if not np.isfinite(values).all():
                raise ValueError(name)
            layers.append(("nano." + name, values.shape))
            if values.ndim == 1:
                values.astype("<f4").tofile(stream)
                return
            rows = values.reshape(len(values), -1)
            scale = np.abs(rows).max(axis=1) / 127
            scale[scale == 0] = 1
            q = np.rint(rows / scale[:, None]).astype(np.int8)
            assert np.max(np.abs(q.astype(np.int32)).sum(axis=1)) * 32768 < 2**31
            scale.astype("<f4").tofile(stream)
            q.tofile(stream)

        for key, tensor in model.named_parameters():
            if key.endswith(".kernel"):
                name = key.removesuffix(".kernel") + ".dw"
                write(name + ".weight", tensor.T[:, None, :])
                write(name + ".bias", torch.zeros(64))
                continue
            if key == "output.1.weight":
                tensor = tensor * model.scale[:, None]
            if key == "output.1.bias":
                tensor = tensor * model.scale + model.center
            if single_spectrum and key in ("output.1.weight", "output.1.bias"):
                # Keep the first 641-bin row and all four burst rows. Pad to
                # an even output count for the ARMv6 pairwise projection.
                tensor = torch.cat((tensor[:643], tensor[1284:], torch.zeros_like(tensor[:1])))
            write(key, tensor)
    meta["layers"] = layers
    (target / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    shutil.copyfile(root / "noise.bin", target / "noise.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--single-spectrum", action="store_true",
                        help="Experimental 300-sample main hop with a sine window")
    args = parser.parse_args()
    export(args.run, args.single_spectrum)
