"""Read the two manifests and compute alignment and synthesis features on the CPU."""

import json
import re
import unicodedata
from hashlib import sha256
from pathlib import Path

import numpy as np
import parselmouth
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

from .head import FHOP as HOP
from .head import SR

STYLES = {"alltag": 0, "hauch": 1}
CROP = 32


def batches(rows, size, rng=None):
    """Group similar lengths to limit zero padding without fixing the batch order."""
    rows = sorted(
        rows, key=lambda r: r["frames"] + (rng.randint(-35, 35) if rng else 0)
    )
    groups = [rows[i : i + size] for i in range(0, len(rows), size)]
    if rng:
        rng.shuffle(groups)
    return groups


def pad(rows, key):
    return pad_sequence([r[key] for r in rows], batch_first=True)


def pitch(x):
    """Sample Praat's pitch estimate at the centre of each 300-sample frame."""
    p = parselmouth.Sound(x, SR).to_pitch(
        time_step=HOP / SR, pitch_floor=110, pitch_ceiling=500
    )
    f = p.selected_array["frequency"]
    times = (np.arange(len(x) // HOP) + 0.5) * HOP / SR
    idx = np.rint((times - p.x1) / p.dx).astype(int)
    return np.where((idx >= 0) & (idx < len(f)), f[idx.clip(0, len(f) - 1)], 0).astype(
        "float32"
    )


def recording(root, item):
    relative = Path(item["wav"])
    path = (root / relative).resolve()
    if (
        relative.is_absolute()
        or not path.is_relative_to(root)
        or path.suffix.lower() != ".wav"
    ):
        raise ValueError("Expected a relative WAV path inside the corpus")
    if "sha256" in item and sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {relative}")
    with sf.SoundFile(path) as file:
        if (
            file.format not in ("WAV", "WAVEX")
            or file.channels != 1
            or file.samplerate != SR
        ):
            raise ValueError("Expected a mono WAV at 24000 Hz")
        if file.frames < CROP * HOP:
            raise ValueError("The adapter needs at least 0.4 seconds of audio")
        x = file.read(dtype="float32")
    if not np.isfinite(x).all() or not 0 < np.abs(x).max() <= 1:
        raise ValueError("Audio must be finite, non-silent and within [-1, 1]")
    return x


def prepare(x, features, align_mel, acoustic_mel):
    # The original Vocos feature extractor was a log-magnitude mel transform.
    # No learned Vocos parameters are needed to reproduce these CTC inputs.
    mel = align_mel(torch.from_numpy(x)).clamp_min(1e-7).log().T.contiguous()
    phones = features[1:-1, 0].contiguous()
    repeats = int((phones[1:] == phones[:-1]).sum())
    if not len(phones) or len(phones) + repeats > len(mel):
        raise ValueError("Too few audio frames to align this transcript")

    x = np.pad(x, (0, -len(x) % HOP))
    audio = torch.from_numpy(x)
    freq = torch.from_numpy(pitch(x))
    padding = (1024 - HOP) // 2
    mag = acoustic_mel(torch.nn.functional.pad(audio, (padding, padding)))
    spec = ((mag.clamp_min(0.0003).log() + 3) / 3).T.contiguous()
    if len(spec) != len(freq):
        raise ValueError("Inconsistent acoustic frame count")
    return {
        "mel": mel,
        "frames": len(mel),
        "phones": phones,
        "features": features,
        "audio": audio,
        "freq": freq,
        "spec": spec,
    }


def load_corpus(root, encoder):
    """Only train and dev are read. Keep paired styles together across splits."""
    root = root.resolve()
    align_mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=1024, hop_length=256, n_mels=100, power=1
    )
    acoustic_mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR, n_fft=1024, hop_length=HOP, n_mels=80, power=1, center=False
    )
    transcripts, audio_hashes = {}, set()
    splits = []
    for split in ("train", "dev"):
        manifest = root / f"{split}.jsonl"
        rows = []
        for number, line in enumerate(
            manifest.read_text(encoding="utf-8").splitlines(), 1
        ):
            try:
                item = json.loads(line)
                if item.get("split", split) != split:
                    raise ValueError("Wrong split label")
                style = item["style"]
                if style not in STYLES:
                    raise ValueError("Style must be alltag or hauch")
                text = unicodedata.normalize("NFC", item["text"]).strip()
                features = torch.from_numpy(encoder.encode(text))
                key = " ".join(re.findall(r"\w+", text.casefold()))
                if transcripts.setdefault(key, split) != split:
                    raise ValueError("The same transcript appears in train and dev")
                x = recording(root, item)
                digest = sha256(x.tobytes()).digest()
                if digest in audio_hashes:
                    raise ValueError("Duplicate recording")
                audio_hashes.add(digest)
                row = prepare(x, features, align_mel, acoustic_mel)
                rows.append(dict(row, style=style, mode=STYLES[style], wav=item["wav"]))
            except (
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
                OSError,
                AttributeError,
            ) as err:
                raise ValueError(f"{manifest}:{number} – {err}") from err
        if {r["style"] for r in rows} != set(STYLES):
            raise ValueError(f"{manifest} needs examples of both alltag and hauch")
        splits.append(rows)
        print(f"{split} – {len(rows)} recordings", flush=True)
    return splits
