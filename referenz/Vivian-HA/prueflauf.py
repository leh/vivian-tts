"""Teste den Wyoming-Dienst auf einem freien lokalen Port, ohne Lautsprecher oder Home Assistant."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
import resource
import statistics
import sys
import time
import wave

import vivian_wyoming as server
import numpy as np
from wyoming.audio import AudioStart, AudioChunk, AudioStop
from wyoming.client import AsyncClient
from wyoming.error import Error
from wyoming.info import Describe, Info
from wyoming.ping import Ping, Pong
from wyoming.tts import Synthesize, SynthesizeVoice
from vivian_cpu import SR, Vivian, default_model, loudness
from zahlen import ansagetext


EXAMPLES = [
    'Die Waschmaschine ist fertig. Du kannst die Wäsche aufhängen.',
    'Es ist 06:42 Uhr. Draußen sind es −3,5 °C.',
    'Das Fenster im Schlafzimmer ist noch offen.',
    'Der Akku ist zu 78 % geladen.',
    'Soll ich das Licht im Flur ausschalten?',
    'Dein Timer endet in 1 Minute.',
]


def verify(ok, message):
    if not ok:
        raise ValueError(message)


def numbers():
    cases = {
        '06:42 Uhr': 'sechs Uhr zweiundvierzig',
        '01:00': 'ein Uhr',
        '−3,5 °C': 'minus drei Komma fünf Grad',
        '21.1°C': 'einundzwanzig Komma eins Grad',
        '21,1 %': 'einundzwanzig Komma eins Prozent',
        '1%': 'ein Prozent',
        'in 1 Minute': 'in einer Minute',
        '1 min': 'eine Minute',
        '3,5 kWh': 'drei Komma fünf Kilowattstunden',
        'am 22.12.2026': 'am zweiundzwanzigsten Dezember zweitausendsechsundzwanzig',
        'Achtung: Licht an!': 'Achtung, Licht an!',
    }
    for query, answer in cases.items():
        verify(ansagetext(query) == answer and ansagetext(answer) == answer, query)


async def receive(client, expected):
    event = await client.read_event()
    verify(event is not None and expected.is_type(event.type), f'{expected.__name__} fehlt')
    return expected.from_event(event)


async def speak(client, text, voice):
    start = time.perf_counter()
    await client.write_event(Synthesize(text=text, voice=voice).event())
    header = await receive(client, AudioStart)
    fmt = (SR, 2, 1)
    verify((header.rate, header.width, header.channels) == fmt, 'Unbekanntes Audioformat')
    audio = bytearray()
    while True:
        event = await client.read_event()
        verify(event is not None, 'Audioübertragung unterbrochen')
        if AudioStop.is_type(event.type):
            break
        verify(AudioChunk.is_type(event.type), 'Audioblock fehlt')
        chunk = AudioChunk.from_event(event)
        verify((chunk.rate, chunk.width, chunk.channels) == fmt and len(chunk.audio)%2 == 0,
               'Ungültiger Audioblock')
        audio.extend(chunk.audio)
    duration = time.perf_counter() - start
    data = np.frombuffer(audio, dtype='<i2').astype('float32') / 32768
    verify(len(data)>SR*.45 and .01 < np.max(abs(data)) < .9, 'Ungültiger Signalpegel')
    return bytes(audio), duration, loudness(data)


async def exercise(uri, output):
    def connect():
        return AsyncClient.from_uri(uri, connect_timeout=5, read_timeout=60)

    async def parallel(voice):
        async with connect() as client:
            return (await speak(client, EXAMPLES[0], voice))[0]

    async with connect() as client:
        await client.write_event(Describe().event())
        programs = (await receive(client, Info)).tts
        names = [voice.name for voice in programs[0].voices if 'de_DE' in voice.languages]
        verify(names == [server.ALLTAG, server.HAUCH], 'Stimmen fehlen')
        voices = [SynthesizeVoice(name=name, language='de-DE') for name in names]
        await client.write_event(Ping('Hallo').event())
        verify((await receive(client, Pong)).text == 'Hallo', 'Ping nicht beantwortet')
        for invalid in [Synthesize(' '), Synthesize('a'*1201), Synthesize('Test',text_format='ssml'),
                        Synthesize('Test', SynthesizeVoice(name='andere'))]:
            await client.write_event(invalid.event())
            await receive(client, Error)
        default, first, _ = await speak(client, EXAMPLES[0], None)
        clips, times, levels = {}, [], []
        for i, text in enumerate(EXAMPLES):
            for j, voice in enumerate(voices):
                clip, elapsed, level = await speak(client, text, voice)
                clips[i,j] = clip
                times.append(elapsed)
                levels.append(level)
            verify(clips[i,0]!=clips[i,1], 'Beide Stimmen liefern dieselben Audiodaten')
        verify(default==clips[0,0], 'Falsche Standardstimme')
        pair = await asyncio.gather(*(parallel(v) for v in voices))
        verify(pair==[clips[0,0],clips[0,1]], 'Fehler bei zwei gleichzeitigen Anfragen')
        seconds = sum(map(len,clips.values()))/(SR*2)
        print('Beide Stimmen, Standardstimme, gleichzeitige Clients und Fehlerfälle erfolgreich geprüft.')
        print(f'Erste Ansage inklusive Lautschrift-Initialisierung {first*1000:.0f} ms')
        print(f'{len(times)} warme Anfragen, {seconds:.2f} s WAV in {sum(times):.3f} s, '
              f'{seconds/sum(times):.1f} × Echtzeit, Median {statistics.median(times)*1000:.1f} ms, '
              f'Maximum {max(times)*1000:.1f} ms, {min(levels):.1f} bis {max(levels):.1f} LUFS')
        if output:
            with output.open('xb') as f, wave.open(f, 'wb') as wav:
                wav.setparams((1, 2, SR, 0, 'NONE', 'NONE'))
                for key in [(1,0),(1,1),(2,0),(2,1),(4,0),(4,1)]:
                    wav.writeframes(clips[key]+bytes(SR//2))


async def main(args):
    numbers()
    path = args.modell or default_model()
    t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as second, ThreadPoolExecutor(max_workers=1) as pool:
        model = Vivian(path, sentence_pool=second if args.kerne==2 else None)
        print(platform.system(), platform.machine(), platform.python_version(), args.kerne, 'Satz-Threads,',
              f'{path.stat().st_size/1e6:.3f} MB Gewichte, in {(time.perf_counter()-t)*1000:.0f} ms geladen')
        async with await server.start(model, pool) as service:
            await exercise('tcp://127.0.0.1:'+str(service.sockets[0].getsockname()[1]), args.hoerprobe)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f'Maximaler Speicherbedarf des Testprozesses {peak/(1024**2 if sys.platform=="darwin" else 1024):.1f} MiB')
    verify(not {'torch','mlx','vocos'} & sys.modules.keys(), 'Trainingsbibliothek geladen')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modell',type=Path)
    parser.add_argument('--kerne',type=int,choices=[1,2],default=1)
    parser.add_argument('--hoerprobe',type=Path,help='Neue WAV-Datei mit den Antworten aus dem Test')
    asyncio.run(main(parser.parse_args()))
