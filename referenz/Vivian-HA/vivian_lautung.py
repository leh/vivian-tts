"""Lautschrift für die Offline-Stimme mit der deutschen Stimme von eSpeak NG."""
import ctypes
from functools import lru_cache
import os
import re
from threading import Lock

import espeakng_loader


_LOCK = Lock()


@lru_cache(maxsize=1)
def _engine():
    lib = ctypes.CDLL(espeakng_loader.get_library_path())
    integer, string = ctypes.c_int, ctypes.c_char_p
    lib.espeak_Initialize.argtypes = [integer, integer, string, integer]
    lib.espeak_SetVoiceByName.argtypes = [string]
    lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(string), integer, integer]
    lib.espeak_TextToPhonemes.restype = string
    # Synchroner Betrieb ohne Audiogerät. Bei fehlenden Daten einen Fehler zurückgeben.
    rate = lib.espeak_Initialize(2, 0, os.fsencode(espeakng_loader.get_data_path()), 0x8000)
    if rate <= 0 or lib.espeak_SetVoiceByName(b'de') != 0:
        raise RuntimeError('eSpeak NG konnte die deutsche Lautschrift nicht laden.')
    return lib


def _tokens(text):
    if '\x00' in text:
        raise ValueError('Ungültiger Ansagetext')
    # Die Ausgabe von eSpeak ist ein gemeinsam genutzter Speicherbereich.
    with _LOCK:
        engine = _engine()
        result = []
        for phrase in re.split(r'([,.?!])',text):
            phrase = phrase.strip()
            if not phrase:
                continue
            if phrase in ',.?!':
                result.append(phrase)
                continue
            data = phrase.encode('utf-8')
            remaining = ctypes.c_char_p(data)
            parts = []
            while remaining.value:
                length = len(remaining.value)
                # UTF-8 als Eingabe, IPA mit getrennten Phonemen als Ausgabe.
                phones = engine.espeak_TextToPhonemes(ctypes.byref(remaining),1,2 | (ord('_') << 8))
                if phones is None or len(remaining.value or b'') >= length:
                    raise ValueError('Lautschrift fehlgeschlagen')
                parts.append(phones.decode('utf-8'))
            ipa = re.sub(r'\([a-z-]+\)', '', ' '.join(parts))
            words = [word.replace('_', ' ').split() for word in ipa.split()]
            for word in (w for w in words if w):
                if result:
                    result.append('|')
                result.extend(word)
        return result


def raw_phones(text):
    tokens = _tokens(text)
    phones = [p.lstrip('ˈˌ') for p in tokens]
    if not all(phones) or not any(p not in (',','.','?','!','|') for p in phones):
        raise ValueError('Keine Laute im Ansagetext')
    return phones,[{'ˈ':1,'ˌ':2}.get(p[0],0) for p in tokens]


# eSpeak setzt bei einigen Hausbegriffen den falschen Anlaut oder Wortakzent.
# Die Korrekturen gelten für alle Sätze und beide Sprechweisen.
PRONUNCIATIONS = {
    'j ɑ l uː z iː': 'ʒ a l uː z ˈiː',
    'j ɑ l uː z iː ə n': 'ʒ a l uː z ˈiː ə n',
    'm a ɾ k ɪ s ə': 'm a ɾ k ˈiː z ə',
    'm a ɾ k ɪ s ə n': 'm a ɾ k ˈiː z ə n',
    'ɡ ə ʃ ɪ ɾ s p yː l ɜ': 'ɡ ə ʃ ˈɪ ɾ ʃ p ˌyː l ɜ',
    'ɡ ɑ r a ɡ ɛ n t oː ɾ': 'ɡ a r ˈɑ ʒ ə n t ˌoː ɾ',
    'a k ʊ s t a n t': 'ˈa k uː ʃ t ˌa n t',
    'b a t eː r iː s t a n t': 'b a t ə r ˈiː ʃ t ˌa n t',
    'k iː l oː v a t s t ʊ n d ə': 'k ˈiː l oː v ˌa t ʃ t ˌʊ n d ə',
    'k iː l oː v a t s t ʊ n d ə n': 'k ˈiː l oː v ˌa t ʃ t ˌʊ n d ə n',
    'v a t s t ʊ n d ə': 'v ˈa t ʃ t ˌʊ n d ə',
    'v a t s t ʊ n d ə n': 'v ˈa t ʃ t ˌʊ n d ə n',
    'oː k ɛɪ': 'ˌoː k ˈeː',
    'h oː m ə': 'h ˈoː m',
    'a s ɪ s t ɑː n t': 'ə s ˈɪ s t ə n t',
}
APPROX = {'ɛɪ':'eː', 'eɪ':'eː', 'ɐ':'ɜ', 'i':'iː', 'u':'uː', 'o':'oː', 'y':'yː',
          'θ':'s', 'ð':'d', 'ɹ':'r', 'æ':'ɛ', 'ʌ':'a', 'əʊ':'oː', 'ɒ':'ɔ',
          'ɚ':'ɜ', 'ɐː':'ɑː', 'ɡʲ':'ɡ', 'tʃ':'t ʃ', 'dʒ':'d ʒ', 'əl':'ə l', 'ən':'ə n'}


def ansagelaute(text):
    phones, accents = raw_phones(text)
    output, stress = [], []
    start = 0
    for end, phone in enumerate(phones + ['|']):
        if phone not in ('|', ',', '.', '!', '?'):
            continue
        word = phones[start:end]
        correction = PRONUNCIATIONS.get(' '.join(word))
        if correction:
            for token in correction.split():
                output.append(token.lstrip('ˈˌ'))
                stress.append({'ˈ':1,'ˌ':2}.get(token[0],0))
        else:
            for token, accent in zip(word, accents[start:end]):
                pieces = APPROX.get(token, token).split()
                output.extend(pieces)
                stress.extend([accent] + [0]*(len(pieces)-1))
        if end < len(phones):
            output.append(phone)
            stress.append(0)
        start = end+1
    return output, stress
