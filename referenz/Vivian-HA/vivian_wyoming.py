"""Vivian als lokaler Wyoming-Dienst für deutsche Ansagen."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import os
from pathlib import Path

# Eine Ansage nach der anderen, auch bei mehreren verbundenen Clients.
for key in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

from wyoming.audio import AudioStart, AudioChunk, AudioStop
from wyoming.error import Error
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.ping import Ping, Pong
from wyoming.server import AsyncEventHandler
from wyoming.tts import Synthesize
from vivian_cpu import SR, Vivian, default_model, pcm

ALLTAG = 'de_DE-vivian-alltag'
HAUCH = 'de_DE-vivian-hauch'
FORMAT = dict(rate=SR, width=2, channels=1)
ART = dict(installed=True, version='1.2', attribution=Attribution(
    name='Vivian mit Paradee von Sahil Mahendrakar', url='https://github.com/sahilmahendrakar/paradee'))
INFO = Info(tts=[TtsProgram(name='vivian', description='Vivian für deutsche Ansagen', **ART,
    voices=[TtsVoice(name=name, languages=['de_DE'], description=description, **ART)
            for name, description in [(ALLTAG, 'Vivian – Alltag'), (HAUCH, 'Vivian – Hauch')]])])


class Handler(AsyncEventHandler):
    def __init__(self, reader, writer, model, pool):
        super().__init__(reader, writer)
        self.model, self.pool = model, pool

    def synthesize(self, request):
        voice = request.voice
        name = (voice and voice.name) or ALLTAG
        if name not in (ALLTAG, HAUCH):
            raise ValueError('Unbekannte Stimme')
        if voice and voice.language and voice.language.lower().replace('_', '-').split('-')[0] != 'de':
            raise ValueError('Nur deutsche Ansagen möglich')
        if request.text_format not in (None, 'text'):
            raise ValueError('Bitte Klartext ohne SSML senden')
        return pcm(self.model.say(request.text, name == HAUCH))

    async def handle_event(self, event):
        if Describe.is_type(event.type):
            await self.write_event(INFO.event())
        elif Ping.is_type(event.type):
            await self.write_event(Pong(Ping.from_event(event).text).event())
        elif Synthesize.is_type(event.type):
            try:
                request = Synthesize.from_event(event)
                data = await asyncio.get_running_loop().run_in_executor(self.pool, self.synthesize, request)
            except (ValueError, KeyError, TypeError, AttributeError, AssertionError, RuntimeError):
                await self.write_event(Error('Ansage, Sprache oder Stimme nicht unterstützt.',
                                             code='invalid-input').event())
                return True
            await self.write_event(AudioStart(**FORMAT).event())
            for start in range(0, len(data), 4800):
                await self.write_event(AudioChunk(audio=data[start:start+4800], **FORMAT).event())
            await self.write_event(AudioStop().event())
        return True


async def start(model, pool, host='127.0.0.1', port=0):
    if model.night != 'hauch':
        raise ValueError('Hierfür werden die Gewichte mit Hauch-Stimme benötigt.')

    async def connect(reader, writer):
        with suppress(ConnectionError, asyncio.IncompleteReadError):
            await Handler(reader, writer, model, pool).run()

    return await asyncio.start_server(connect, host, port)


async def run(args):
    # Getrennte Pools, damit der Hauptauftrag niemals auf sich selbst warten muss.
    with ThreadPoolExecutor(max_workers=1) as second, ThreadPoolExecutor(max_workers=1) as pool:
        model = Vivian(args.modell or default_model(),sentence_pool=second if args.kerne==2 else None)
        # Lautschrift vor der ersten Anfrage initialisieren. eSpeak bleibt im selben Thread.
        await asyncio.get_running_loop().run_in_executor(pool, model.encode, 'Hallo.')
        async with await start(model, pool, args.host, args.port) as server:
            print('Vivian bereit auf', server.sockets[0].getsockname(), flush=True)
            await server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1', help='Nur in einem vertrauten Netz freigeben')
    parser.add_argument('--port', type=int, default=10201)
    parser.add_argument('--modell', type=Path)
    parser.add_argument('--kerne', type=int, choices=[1,2], default=1,
                        help='Bis zu zwei Satzteile gleichzeitig berechnen, Standard 1')
    with suppress(KeyboardInterrupt):
        asyncio.run(run(parser.parse_args()))
