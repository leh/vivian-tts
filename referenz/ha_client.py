"""Teste den ausgelieferten Prozess mit der originalen Wyoming-Integration im isolierten Container."""
import asyncio
from hashlib import sha256
from importlib.metadata import version
import io
import sys
from types import SimpleNamespace
import wave

from homeassistant.components.wyoming.data import WyomingService
from homeassistant.components.wyoming.tts import WyomingTtsProvider
from homeassistant.const import Platform


async def test():
    print('Home Assistant', version('homeassistant'), 'Wyoming-Client', version('wyoming'))
    port = 10201
    process = await asyncio.create_subprocess_exec(
        '/opt/vivian/bin/python','/app/vivian_wyoming.py',*sys.argv[1:],stdout=asyncio.subprocess.PIPE)
    try:
        ready = await asyncio.wait_for(process.stdout.readline(), timeout=20)
        assert b'127.0.0.1' in ready and b'10201' in ready, ready
        service = await WyomingService.create('127.0.0.1', port)
        assert service is not None and service.has_services()
        assert service.platforms == [Platform.TTS]
        # Nur die lokale Konfiguration und der Aktualisierungsdienst sind Platzhalter.
        tts = WyomingTtsProvider(SimpleNamespace(entry_id='vivian-test'), None, service)
        language = tts.default_language
        voices = tts.async_get_supported_voices(language)
        print(service.get_name(),language,voices)
        assert language=='de_DE'
        ids = [v.voice_id for v in voices]
        assert ids==['de_DE-vivian-alltag','de_DE-vivian-hauch']
        assert not tts.async_supports_streaming_input()
        original = 'Das Fenster im Schlafzimmer ist noch offen.'
        clips = []
        for voice in [None, *ids]:
            fmt, data = await tts.async_get_tts_audio(
                original, language, {'voice': voice} if voice else {})
            assert fmt=='wav'
            with wave.open(io.BytesIO(data),'rb') as wav:
                assert wav.getparams()[:3]==(1,2,24000) and wav.getnframes()>24000
                print(voice, round(wav.getnframes()/24000,3), 's', sha256(data).hexdigest()[:10])
            clips.append(data)
        assert clips[0]==clips[1]!=clips[2]
        for voice in ids:
            fmt,data = await tts.async_get_tts_audio(
                original+' Soll ich dich später noch einmal daran erinnern?', language, {'voice':voice})
            assert fmt=='wav' and len(data)>len(clips[0])
            print(voice, 'zwei Sätze', sha256(data).hexdigest()[:10])
    finally:
        if process.returncode is None:
            process.terminate()
        await process.wait()


asyncio.run(test())
