# Vivian für Home Assistant

Vivian spricht kurze deutsche Ansagen lokal auf der CPU. **Alltag** ist die Standardstimme. **Hauch** behält etwas Stimmton und verwendet denselben Zielpegel. Die Sprachausgabe läuft offline mit NumPy und der deutschen Lautschrift von eSpeak NG. Für den Dienst kommt Wyoming hinzu. Es gibt keine automatische Anmeldung bei Home Assistant und keinen Autostart.

Version 1.2 verwendet dieselben Modellgewichte wie 1.0 und 1.1. Die Laufzeit berechnet Teile des Anregungsrauschens einmal vor und verwendet sie wieder. Dabei speichert sie weder Ansagetexte noch fertige Sprache im Cache. Die Berechnung der harmonischen Anregung entfällt in vollständig stimmlosen Analysefenstern.

## Mit Python starten

Diese Befehle im entpackten Ordner mit Python 3.12 oder 3.14 unter Linux oder macOS ausführen. Die Python-Installation muss virtuelle Umgebungen mit pip anlegen können. Die drei Pakete lassen sich auch vorab als passende Wheels für das Zielsystem herunterladen.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python prueflauf.py --hoerprobe probe.wav
.venv/bin/python vivian_wyoming.py
```

Der Prüflauf startet einen temporären Server auf der lokalen Schnittstelle, testet beide Stimmen, falsche Eingaben und zwei gleichzeitige Clients und beendet den Server wieder. Er gibt die Zeit für die erste Anfrage, die Geschwindigkeit bei warmem Modell und den Spitzenbedarf des Testprozesses aus. Das Schreiben der Hörprobe ist optional. Der Dienst aus dem letzten Befehl läuft im Vordergrund auf 127.0.0.1 und Port 10201. Strg+C beendet ihn.

Für Ansagen mit mehreren Sätzen kann ein zweiter Arbeitsthread die Wartezeit verringern. Die Lautschrift und die Reihenfolge der Sätze bleiben erhalten. Standardmäßig verwendet Vivian einen Arbeitsthread. Für einzelne kurze Sätze reicht dieser aus. Mit zwei Threads steigt der temporäre Speicherbedarf. Die Option legt keine Prozessorbindung fest.

```sh
.venv/bin/python prueflauf.py --kerne 2
.venv/bin/python vivian_wyoming.py --kerne 2
```

Einzelne WAV-Dateien lassen sich auch direkt erzeugen. Einen freien Dateinamen wählen.

```sh
.venv/bin/python vivian_cpu.py 'Draußen sind es −3,5 °C.' -o wetter.wav
.venv/bin/python vivian_cpu.py 'Das Fenster im Bad ist noch offen.' --hauch -o fenster.wav
```

## Mit Docker starten

```sh
docker build -t vivian-ha:lokal .
docker run --rm --network none --read-only --cpus=1 vivian-ha:lokal python prueflauf.py
docker run --rm --read-only --cpus=1 -p 127.0.0.1:10201:10201 vivian-ha:lokal
```

Für den Betrieb mit zwei Satzteilen parallel die letzte Zeile durch diesen Aufruf ersetzen.

```sh
docker run --rm --read-only --cpus=2 -p 127.0.0.1:10201:10201 vivian-ha:lokal python vivian_wyoming.py --host 0.0.0.0 --kerne 2
```

## In Home Assistant verwenden

Die [Integration Wyoming Protocol](https://www.home-assistant.io/integrations/wyoming/) unter **Einstellungen → Geräte & Dienste → Integration hinzufügen** auswählen und die erreichbare Adresse des Dienstes mit Port 10201 eintragen. Sind Home Assistant und Vivian im selben Netzwerk-Namensraum, genügt 127.0.0.1. In einem separaten Container bezeichnet 127.0.0.1 den Container selbst.

Für zwei Container im selben privaten Docker-Netz genügt der Netzwerkname des Vivian-Containers als Ziel. Eine Veröffentlichung des Ports auf dem Host ist dann überflüssig. Bei einem separaten Rechner die private Adresse des Vivian-Rechners mit `--host` angeben oder beim Docker-Aufruf links von `:10201:10201` einsetzen. Der Dienst bietet weder Anmeldung noch Verschlüsselung. Den Zugriff auf Home Assistant beschränken und den Port aus dem Internet unzugänglich halten.

Die [Stimmenauswahl in Home Assistant](https://github.com/home-assistant/core/blob/dev/homeassistant/components/wyoming/tts.py) verwendet die Kennungen `de_DE-vivian-alltag` und `de_DE-vivian-hauch`. Der folgende [Aufruf von tts.speak](https://www.home-assistant.io/integrations/tts/) ist ein Beispiel. Die beiden Entitätsnamen an die eigene Einrichtung anpassen. Beim Ausführen wird die Ansage auf dem ausgewählten Lautsprecher abgespielt.

```yaml
action: tts.speak
target:
  entity_id: tts.vivian
data:
  media_player_entity_id: media_player.schlafzimmer
  message: "Das Fenster im Bad ist noch offen."
  language: de_DE
  options:
    voice: de_DE-vivian-hauch
```

## Einsatzbereich und Grenzen

- Für Hausautomation mit kurzem deutschem Klartext. Jede Anfrage wird vollständig berechnet und dann in Blöcken als Mono-Audio mit 24 kHz und 16 Bit gesendet. Ein Arbeitsthread bearbeitet die Anfragen nacheinander.
- Die Lautheit zielt auf −21 LUFS. Der Spitzenpegel begrenzt die Verstärkung. Der Nachtmodus fügt einen hörbaren Hauch hinzu und bleibt teilweise stimmhaft. Der Lautsprecher bestimmt die Wiedergabelautstärke.
- Uhrzeiten wie 06:42 Uhr, Temperaturen, Prozentangaben, häufige Einheiten und einfache Daten wie 22.12.2026 werden ausgeschrieben. Kurze Sätze sind am zuverlässigsten. Komplexe Zahlen, Abkürzungen und fremdsprachige Namen möglichst ausschreiben. Mehrdeutige Schreibweisen mit Tausenderpunkten vermeiden.
- Höchstens 1.200 Zeichen, nach dem Ausschreiben 2.400 Zeichen und 32 Satzteile. Lange Sätze werden an Wortgrenzen geteilt. Kein SSML. Die Aussprache einzelner Konsonanten und seltener Wörter kann undeutlich bleiben. Das betrifft zum Beispiel „Jalousien“ und „Markise“.
- Die komprimierten Gewichte umfassen 1,67 MB und 1.750.133 Parameter. Die Matrizen sind mit acht Bit pro Gewicht gespeichert. Skalierungen und Vektoren liegen mit 16 Bit vor. Nach dem Laden rechnet NumPy in Gleitkomma. Python, die Bibliotheken, eSpeak-Sprachdaten und Arbeitsspeicher kommen hinzu.
- Das Modell ist auf 1.220 normalen und 623 gehauchten synthetischen Aufnahmen weitertrainiert. Zwölf weitere Texte dienten zur Validierung. Beim abschließenden Test mit zwölf zurückgehaltenen Texten in beiden Sprechweisen erkannte Whisper Small 22 von 24 Ansagen nach Vereinheitlichung von Schreibweisen wortgleich. Das ist eine kleine Stichprobe. Die beiden Abweichungen betrafen „Dein Bus“ und „Deine Besprechung … Viertelstunde“.

## Herkunft

Die Audiostufe SourceFilterHead2 und ihre Gewichte stammen aus Paradee von Sahil Mahendrakar unter Apache-2.0. Die Datei LICENSE-Paradee enthält die Lizenz. Für Vivian wurden die Audiostufe auf NumPy übertragen, die Harmonischen analytisch summiert und die Gewichte komprimiert. Die deutschen Text- und Anpassungsschichten wurden für diese Stimme trainiert. Die Sprachvorlagen stammen von Qwen3-TTS. Die Laufzeit lädt keines der großen Modelle.

- [Paradee und ursprünglicher Code](https://github.com/sahilmahendrakar/paradee/tree/2de547e45da92840a636c499eb0782e988be1e47)
- [Gewichte für Paradee 1.2](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.2/tree/ed2934d4df8a4fd891e29584c5e1104649409765)
- [Inspiration durch mesm-tts](https://huggingface.co/mesmertech/mesm-tts)
- [Qwen3-TTS Base als Quelle der Aufnahmen](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
- [Qwen3-TTS CustomVoice für die Stimmvorlage](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
- [eSpeak NG](https://github.com/espeak-ng/espeak-ng) über [espeakng-loader](https://pypi.org/project/espeakng-loader/), [NumPy](https://numpy.org/) und [Wyoming](https://github.com/rhasspy/wyoming) werden separat installiert.
