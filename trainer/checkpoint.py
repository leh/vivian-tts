"""Load Vivian weights, select checkpoints on dev loss and produce the INT8 archive."""

import json
import math
from hashlib import sha256
from io import BytesIO

import numpy as np
import torch

from .head import SourceFilterHead2
from .models import Adapter, Voice

DECODER_SHA256 = "f829c4c8fd191ea0cbadd41fdb27737a85f819669dcb9d0b666eea001c24d25c"


class Best:
    """Replace the checkpoint atomically when its validation score improves."""

    def __init__(self, path):
        self.path = path
        self.score = math.inf

    def update(self, model, step, train, dev, **extra):
        if not math.isfinite(train) or not math.isfinite(dev):
            raise ValueError(f"Non-finite loss in {self.path.stem}")
        print(f"{self.path.stem} {step}  train {train:.5f}  dev {dev:.5f}", flush=True)
        if dev < self.score:
            tmp = self.path.with_suffix(".tmp")
            torch.save(dict(net=model.state_dict(), step=step, dev=dev, **extra), tmp)
            tmp.replace(self.path)
            self.score = dev

    def restore(self, model):
        saved = torch.load(self.path, weights_only=True, map_location="cpu")
        model.load_state_dict(saved["net"])
        model.eval()
        return saved["step"]


def initialize(base, scratch=False, decoder=None):
    """Use the embedded head by default, or the verified full-precision Paradee head."""
    if base.night != "hauch":
        raise ValueError("Expected a Vivian model with the Hauch style")
    torch.manual_seed(322)
    voice = Voice(len(base.vocab))
    torch.manual_seed(715)
    adapter = Adapter()
    head = SourceFilterHead2()
    for group, model in (("text", voice), ("adapter", adapter), ("kopf", head)):
        if scratch and group != "kopf":
            continue
        if group == "kopf" and decoder is not None:
            raw = decoder.read_bytes()
            if sha256(raw).hexdigest() != DECODER_SHA256:
                raise ValueError("Unexpected Paradee decoder SHA-256")
            state = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")[
                "model"
            ]
            state = {k[5:]: v for k, v in state.items() if k.startswith("head.")}
        else:
            state = {
                k: torch.from_numpy(base.w[f"{group}.{k}"]) for k in model.state_dict()
            }
        model.load_state_dict(state)
    return voice, adapter, head.requires_grad_(False).eval()


def pack(path, vocab, epoch, voice, adapter, head):
    """Match the Vivian-HA tensor names, axis order and per-output-row scaling."""
    params = {
        "vocab": json.dumps(vocab, ensure_ascii=False),
        "epoch": epoch,
        "night": "hauch",
    }
    for group, model in (("text", voice), ("adapter", adapter), ("kopf", head)):
        for key, tensor in model.state_dict().items():
            name = f"{group}.{key}"
            x = tensor.numpy()
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite parameter in {name}")
            if x.ndim == 1:
                params[name] = x.astype(np.float16)
            else:
                axes = tuple(range(1, x.ndim))
                scale = np.maximum(1e-8, np.abs(x).max(axis=axes, keepdims=True)) / 127
                params[name] = np.round(x / scale).clip(-127, 127).astype(np.int8)
                params[name + ".scale"] = scale.astype(np.float16)
    with path.open("xb") as file:
        np.savez_compressed(file, **params)
