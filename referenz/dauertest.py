"""Prüfe wiederholte Verbindungen zum richtigen Serverprozess im Linux-Container."""
import asyncio
import argparse
from hashlib import sha256
from pathlib import Path
import re
import statistics
import sys
import time

from prueflauf import speak
from wyoming.client import AsyncClient
from wyoming.tts import SynthesizeVoice
from vivian_wyoming import ALLTAG, HAUCH


async def main(kerne):
    options = ['--kerne',str(kerne)] if kerne else []
    proc = await asyncio.create_subprocess_exec(
        sys.executable,'-u','vivian_wyoming.py','--port','0',*options,stdout=asyncio.subprocess.PIPE)
    try:
        ready = await asyncio.wait_for(proc.stdout.readline(),10)
        found = re.search(rb"'127[.]0[.]0[.]1', (\d+)",ready)
        assert found,ready
        uri = 'tcp://127.0.0.1:'+found[1].decode()
        digest = sha256()
        times = []
        seconds = 0
        for i in range(101):
            text = f'Es ist {i%24:02d}:{(i*7)%60:02d} Uhr. Der Akku ist zu {i} % geladen.'
            voice = SynthesizeVoice(name=HAUCH if i%2 else ALLTAG)
            start = time.perf_counter()
            async with AsyncClient.from_uri(uri, read_timeout=10) as client:
                data, _, level = await speak(client, text, voice)
            assert -24 < level < -20.95
            digest.update(data)
            if i:
                times.append(time.perf_counter()-start)
                seconds += len(data)/48000
            if i in (0,25,50,75,100):
                stats = Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                print(i, [s for s in stats if s.startswith(('VmRSS:', 'VmHWM:'))])
        print(len(times), 'Anfragen',round(seconds,2),'s Sprache',
              round(seconds/sum(times),1),'× Echtzeit',
              round(statistics.median(times)*1000,1),'ms Median',
              round(sorted(times)[94]*1000,1),'ms P95')
        print('PCM',digest.hexdigest())
    finally:
        if proc.returncode is None:
            proc.terminate()
        await proc.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kerne',type=int,choices=[1,2])
    asyncio.run(main(parser.parse_args().kerne))
