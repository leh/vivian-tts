"""Compare complete WAV output against a Rust Vivian binary using the same assets."""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import wave
from array import array
from statistics import median

HERE = Path(__file__).resolve().parent


def synth(binary, flags, text, path):
    start = time.perf_counter()
    subprocess.run([binary, *flags, "-o", path, text], check=True)
    elapsed = time.perf_counter() - start
    with wave.open(str(path)) as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (24000, 1, 2):
            raise ValueError(f"Unexpected audio format in {path}")
        samples = array("h", wav.readframes(wav.getnframes()))
        if sys.byteorder == "big":
            samples.byteswap()
        return samples, elapsed


def main():
    rust = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "target/release/vivian"
    os.environ.setdefault("VIVIAN_ASSETS", str(HERE.parent / "assets"))
    texts = ["Der Akku ist zu 5 % geladen.", "Heute ist Sonntag.", "Guten Morgen. Wie geht es dir?"]
    texts.extend(["Es ist 06:42 Uhr.", "Draußen sind es −3,5 °C.", "Hallo, wie geht es dir?"])
    for name in ("dev", "test"):
        texts.extend((HERE.parent / "referenz" / f"{name}.txt").read_text().splitlines())
    times, scores = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, text in enumerate(texts):
            ref, t1 = synth(rust, ["--fp32"], text, Path(tmp) / f"{i}-ref.wav")
            got, t2 = synth(HERE / "vivian", [], text, Path(tmp) / f"{i}.wav")
            times.append((t1, t2))
            if len(ref) != len(got) or not any(got):
                print(f"FAIL {len(ref)} vs {len(got)} samples  {text}")
                scores.append(-math.inf)
                continue
            error = sum((x-y)**2 for x, y in zip(ref, got))
            snr = 10 * math.log10(sum(x*x for x in ref) / error) if error else math.inf
            scores.append(snr)
            print(f"{snr:6.1f} dB  {text}")
    print(f"{len(scores)} clips, minimum {min(scores):.1f} dB, median {median(scores):.1f} dB")
    for name, values in zip(("Rust", "Blood"), zip(*times)):
        print(f"{name} median including startup {1000*median(values):.1f} ms")
    return int(min(scores) < 40)


if __name__ == "__main__":
    sys.exit(main())
