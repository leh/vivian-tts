"""Kleine deutsche Zahlen und Maßeinheiten für Ansagen."""
import re
import unicodedata

ONES = 'null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn'.split()
TENS = 'null zehn zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig'.split()
UNITS = {
    'km/h':'Kilometer pro Stunde', 'm/s':'Meter pro Sekunde', 'kWh':'Kilowattstunden',
    'Wh':'Wattstunden', 'kW':'Kilowatt', 'W':'Watt', 'kWh/h':'Kilowattstunden pro Stunde',
    'km':'Kilometer', 'cm':'Zentimeter', 'mm':'Millimeter', 'm':'Meter', 'l':'Liter',
    'kg':'Kilogramm', 'g':'Gramm', 'min':'Minuten', 'h':'Stunden', 's':'Sekunden',
    'V':'Volt', 'A':'Ampere', 'dB':'Dezibel', '€':'Euro', 'ppm':'Teile pro Million',
}
UNIT_PATTERN = re.compile(r'(?<=\d)\s*('+'|'.join(map(re.escape,sorted(UNITS,key=len,reverse=True)))+r')(?!\w)')
MONTHS = 'Januar Februar März April Mai Juni Juli August September Oktober November Dezember'.split()


def spoken_number(n):
    if not 0 <= n < 1000000:
        raise ValueError('Zahl außerhalb des Bereichs.')
    if n < 20:
        return ONES[n]
    if n >= 1000:
        h, rest = divmod(n, 1000)
        return ('ein' if h == 1 else spoken_number(h)) + 'tausend' + (spoken_number(rest) if rest else '')
    if n >= 100:
        h, rest = divmod(n, 100)
        return ('ein' if h == 1 else ONES[h]) + 'hundert' + (spoken_number(rest) if rest else '')
    ten, one = divmod(n, 10)
    prefix = 'ein' if one == 1 else ONES[one]
    return (prefix + 'und' if one else '') + TENS[ten]


def ansagetext(text):
    def zeit(m):
        h,minute = map(int,m.groups())
        hour = 'ein' if h==1 else spoken_number(h)
        return hour+' Uhr'+(' '+spoken_number(minute) if minute else '')

    def number(m):
        word = spoken_number(int(m[1]))
        if m[2]:
            word += ' Komma '+' '.join(spoken_number(int(d)) for d in m[2])
        return word

    def datum(m):
        day = int(m['day'])
        base = {1:'ers',3:'drit',7:'sieb',8:'ach'}.get(day,spoken_number(day))
        end = 'en' if m['prefix'] else 'e'
        ordinal = base+('t' if day<20 else 'st')+end
        month = m['month'].strip()
        if month.isnumeric():
            month = MONTHS[int(month)-1]
        return (m['prefix'] or '')+ordinal+' '+month+(' '+m['year'] if m['year'] else '')

    text = unicodedata.normalize('NFC',text)
    text = re.sub(r'\bCO[2₂]\b','CO zwei',text,flags=re.I)
    text = re.sub(r'\b(?P<prefix>(?:am|den|zum|vom|bis zum|ab dem)\s+)?(?P<day>0?[1-9]|[12]\d|3[01])\.'
                  r'(?P<month>(?:0?[1-9]|1[0-2])(?=\.\d{4}\b)|\s*(?:'+'|'.join(MONTHS)+r'))'
                  r'(?:\.(?P<year>\d{4}))?(?!\w)',datum,text,flags=re.I)
    text = re.sub(r'(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?:\s*Uhr)?(?!\d)',zeit,text,flags=re.I)
    text = re.sub(r'(?<!\w)[−-](?=\d)', 'minus ',text)
    text = re.sub(r'(?<=\d)\s*°(?:\s*C\b)?',' Grad',text)
    text = re.sub(r'(?<=\d)\s*%', ' Prozent',text)
    text = UNIT_PATTERN.sub(lambda m:' '+UNITS[m[1]],text)
    text = re.sub(r'\b(in|vor|nach|seit|mit|von|ab)\s+1\s+'
                  r'((?:Kilo)?wattstunde|Stunde|Sekunde|Minute|Woche)n?\b',
                  lambda m:m[1]+' einer '+m[2],text,flags=re.I)
    text = re.sub(r'\b(in|vor|nach|seit|mit|von|ab)\s+1\s+(Tag|Jahr|Monat)\b',
                  lambda m:m[1]+' einem '+m[2],text,flags=re.I)
    text = re.sub(r'(?<![\d.,])1\s+((?:Kilo)?wattstunde|Stunde|Sekunde|Minute|Woche)n?\b',
                  lambda m:'eine '+m[1],text,flags=re.I)
    text = re.sub(r'(?<![\d.,])1(?=\s+(?:Uhr|Grad|Prozent|Euro|Tag|Jahr|Mal|Liter|(?:Kilo)?Watt|'
                  r'(?:Kilo)?gramm|(?:Kilo|Zenti|Milli)?meter|Ampere|Volt)\b)','ein',text,flags=re.I)
    text = re.sub(r'(?<!\d)(\d{1,6})(?:[,.](\d{1,4}))?(?!\d)',number,text)
    text = re.sub(r'["„“”«»‹›()\[\]{}]',' ',text)
    text = re.sub(r'\s*(?:[:–—…]|\s-\s)\s*',', ',text)
    text = re.sub(r'\s+([,.!?])',r'\1',text)
    text = re.sub(r'([.?!,])([.?!,])+',r'\1',text)
    text = text.replace('&',' und ')
    return ' '.join(text.split())
