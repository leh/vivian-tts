import json
import subprocess
import sys
from pathlib import Path

from vivian_cpu import Vivian, default_model
from vivian_lautung import ansagelaute

m = Vivian(default_model())


def features(model, text):
    # Capture only the model inputs from the NumPy reference.
    expected = []
    model.render = lambda inputs, *args: expected.append(inputs.tolist()) or [1]
    model.say(text)
    return expected


# Check actual pronunciation, including stress and internal word boundaries.
# A comparison with the Python reference alone misses shared dictionary errors.
pronunciations = {
    "Esstisch": "ˈɛ s | t ˌɪ ʃ",
    "Esstischlampe": "ˈɛ s | t ɪ ʃ | l ˌa m p ə",
    "Wohnungstür": "v ˈoː n ʊ ŋ s | t ˌyː ɾ",
    "Eingangstüren": "ˈaɪ n ɡ a ŋ s | t ˌyː r ə n",
    "Viertelstunde": "f ˈɪ ɾ t ə l | ʃ t ˌʊ n d ə",
    "Haltestelle": "h ˈa l t ɛ ʃ t ˌɛ l ə",
    "Haltestellen": "h ˈa l t ɛ ʃ t ˌɛ l ə n",
    "Bushaltestelle": "b ˈʊ s h a l t ˌɛ ʃ t ɛ l ə",
    "Terrassentür": "t ɛ r ˈa s ə n | t ˌyː ɾ",
    "Südseite": "z ˈyː t | z ˌaɪ t ə",
    "Spülmaschine": "ʃ p ˌʏ l m a ʃ ˈiː n ə",
    "Spülmaschinen": "ʃ p ˌʏ l m a ʃ ˈiː n ə n",
    "Ladestand": "l ˈɑː d ə | ʃ t ˌa n t",
    "Ladezustand": "l ˈɑː d ə | ts ˌuː ʃ t a n t",
    "Haustür": "h ˈaʊ s t ˌyː ɾ",
    "Stunde": "ʃ t ˈʊ n d ə",
}
for word, expected in pronunciations.items():
    phones, stress = ansagelaute(word)
    actual = " ".join(
        ("", "ˈ", "ˌ")[accent] + phone for phone, accent in zip(phones, stress)
    )
    assert actual == expected, (word, expected, actual)

texts = [
    line
    for part in ("train", "dev")
    for line in Path(f"referenz/{part}.txt").read_text().splitlines()
]
texts.extend(pronunciations)
texts.append("Ist die Wohnungstür zu, und ist das Licht über dem Esstisch aus?")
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
