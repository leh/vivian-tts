"""Generate a tiny synthetic corpus for exercising the trainer and export path."""

import argparse
import json
import wave
from pathlib import Path

from tools.export import Vivian, default_model


def create(root):
    from vivian_cpu import pcm

    root.mkdir(parents=True)
    model = Vivian(default_model())
    for split, text in (("train", "Das Licht ist an."), ("dev", "Der Akku ist voll.")):
        with (root / f"{split}.jsonl").open("x", encoding="utf-8") as manifest:
            for mode, style in enumerate(("alltag", "hauch")):
                name = f"{split}-{style}.wav"
                with wave.open(str(root / name), "wb") as file:
                    file.setparams((1, 2, 24000, 0, "NONE", "NONE"))
                    file.writeframes(pcm(model.say(text, mode)))
                row = {"text": text, "wav": name, "style": style}
                print(json.dumps(row, ensure_ascii=False), file=manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="New directory for train and dev fixtures"
    )
    args = parser.parse_args()
    try:
        create(args.directory)
    except OSError as err:
        parser.error(str(err))
