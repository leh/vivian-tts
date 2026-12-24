"""Compare complete WAV outputs, including loudness normalization."""

import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from export import reference_with_fade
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


def render(t):
    with tempfile.TemporaryDirectory(dir=out) as folder:
        name = Path(folder) / "probe.wav"
        subprocess.run(
            [binary, "--kerne", "2", "-o", name, t],
            check=True,
        )
        with wave.open(str(name)) as w:
            assert w.getparams()[:3] == (1, 2, 24000)
            data = w.readframes(w.getnframes())
        return data


offset_probe = "Der Filter wurde am Sonntag gewechselt."
multi_probe = "Guten Morgen. Das Licht ist an. Die Pumpe läuft."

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
            multi_probe,
            offset_probe,
        ]
    )
    clips = []
    scores = []
    levels = []
    rendered = []
    for i, t in enumerate(texts):
        with reference_with_fade():
            ref = pcm(m.say(t))
        data = render(t)
        x, y = map(asfloat, (ref, data))
        assert len(x) == len(y), (t, len(x), len(y))
        level = loudness(y)
        assert -24 < level < -20.95 and np.max(np.abs(y)) < 0.891
        snr = 10 * np.log10(x @ x / max((x - y) @ (x - y), 1e-20))
        levels.append(level)
        scores.append(snr)
        if t == offset_probe:
            # The frozen harmonic peak reached 0.89 at 917 ms in FP32.
            assert np.max(np.abs(y[915 * 24 : 918 * 24])) < 0.35
        if group != "probe" or t != multi_probe:
            assert snr > 55, (t, snr)
        print(group, i, len(x), round(level, 3), round(snr, 2), t)
        rendered.append(data)
        if i < 2:
            clips.extend([ref, data])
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
        write("Alltag.wav", rendered)
    else:
        write(group + ".wav", rendered)
