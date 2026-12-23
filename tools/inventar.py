"""Compare raw eSpeak NG phonemes with the German model vocabulary."""

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "referenz/Vivian-HA"))
sys.dont_write_bytecode = True
from vivian_lautung import _engine, raw_phones


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("voice", help="eSpeak NG voice, for example en-us")
    parser.add_argument(
        "--json", action="store_true", help="Print phoneme counts as JSON"
    )
    args = parser.parse_args()
    # Change voices once in a dedicated process before reading the first line.
    if _engine().espeak_SetVoiceByName(args.voice.encode()) != 0:
        parser.error(f"Unknown eSpeak NG voice {args.voice}")
    vocab = json.loads((ROOT / "assets/meta.json").read_text(encoding="utf-8"))["vocab"]
    counts = Counter()
    sentences = 0
    for number, line in enumerate(sys.stdin, 1):
        text = unicodedata.normalize("NFC", line.strip())
        if not text:
            continue
        try:
            phones, accents = raw_phones(text)
        except ValueError as exc:
            parser.error(f"Line {number} – {exc}")
        sentences += 1
        counts.update(p for p in phones if p not in {"|", ".", ",", "?", "!"})
        if not args.json:
            print(
                " ".join(
                    ("", "ˈ", "ˌ")[a] + p for p, a in zip(phones, accents, strict=True)
                )
            )
    if not counts:
        parser.error("Provide one fully written-out sentence per line")
    missing = {p: n for p, n in sorted(counts.items()) if p not in vocab}
    if args.json:
        print(
            json.dumps(
                {
                    "voice": args.voice,
                    "sentences": sentences,
                    "counts": counts,
                    "missing": missing,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    else:
        print(
            f"{sentences} {'sentence' if sentences == 1 else 'sentences'}, {len(counts)} distinct phonemes."
        )
        print("Missing from the German vocabulary –", " ".join(missing) or "none")


if __name__ == "__main__":
    main()
