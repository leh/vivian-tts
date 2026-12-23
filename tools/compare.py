"""Compare complete WAV outputs, including loudness normalization."""

import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from vivian_cpu import Vivian, default_model, loudness, pcm

m = Vivian(default_model())
binary = sys.argv[1]


def write(name, clips):
    with wave.open(str(out / name), "wb") as w:
        w.setparams((1, 2, 24000, 0, "NONE", "NONE"))
        w.writeframes(bytes(14400).join(clips))


out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)


def asfloat(b):
    return np.frombuffer(b, dtype="<i2").astype(float) / 32768


def render(t, night):
    with tempfile.TemporaryDirectory(dir=out) as folder:
        name = Path(folder) / "probe.wav"
        subprocess.run(
            [binary, "--kerne", "2", *(["--hauch"] if night else []), "-o", name, t],
            check=True,
        )
        with wave.open(str(name)) as w:
            assert w.getparams()[:3] == (1, 2, 24000)
            data = w.readframes(w.getnframes())
        return data


for group in ("dev", "test", "probe"):
    texts = (
        Path(f"referenz/{group}.txt").read_text().splitlines()
        if group != "probe"
        else [
            "Es ist 06:42 Uhr. Draußen sind es −3,5 °C.",
            "Soll ich die Jalousien schließen?",
            "Die Markise ist ganz ausgefahren.",
            "Der Geschirrspüler ist fertig.",
            "Das Garagentor ist noch offen.",
            "Die Anlage erzeugt 3,5 kWh.",
            "Guten Morgen. Das Licht ist an. Die Pumpe läuft.",
        ]
    )
    clips = []
    scores = []
    levels = []
    both = [[], []]
    for i, t in enumerate(texts):
        for night in (0, 1):
            ref = pcm(m.say(t, night))
            data = render(t, night)
            x, y = map(asfloat, (ref, data))
            assert len(x) == len(y), (t, len(x), len(y))
            level = loudness(y)
            assert -24 < level < -20.95 and np.max(np.abs(y)) < 0.891
            snr = 10 * np.log10(x @ x / max((x - y) @ (x - y), 1e-20))
            levels.append(level)
            scores.append(snr)
            if group != "probe" or i < 6:
                assert snr > 55, (t, night, snr)
            print(group, i, night, len(x), round(level, 3), round(snr, 2), t)
            both[night].append(data)
            if i < 2:
                clips.extend([ref, data])
        assert both[0][-1] != both[1][-1]
    print(
        "TOTAL",
        group,
        len(scores),
        "LUFS",
        min(levels),
        max(levels),
        "SNR min/median",
        min(scores),
        np.median(scores),
    )
    if group == "probe":
        write("Vergleich.wav", clips)
        for name, voice in zip(["Alltag", "Hauch"], both):
            write(name + ".wav", voice)
    else:
        write(group + ".wav", [x for pair in zip(*both) for x in pair])
