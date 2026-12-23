import json
import subprocess
import sys
from pathlib import Path

from vivian_cpu import Vivian, default_model

m = Vivian(default_model())


def features(model, text):
    # Capture only the model inputs from the NumPy reference.
    expected = []
    model.render = lambda inputs, *args: expected.append(inputs.tolist()) or [1]
    model.say(text)
    return expected


texts = [
    line
    for part in ("train", "dev")
    for line in Path(f"referenz/{part}.txt").read_text().splitlines()
]
out = subprocess.run(
    [sys.argv[1], "--features"],
    input="\n".join(texts),
    text=True,
    stdout=subprocess.PIPE,
    check=True,
)
rows = out.stdout.splitlines()
assert len(texts) == len(rows)
wrong = []
for text, line in zip(texts, rows):
    if json.loads(line) != features(m, text):
        wrong.append(text)
print(len(rows), "texts, mismatches", len(wrong), wrong[:10])
assert not wrong
