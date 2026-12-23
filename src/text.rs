use crate::model::Features;
use anyhow::{ensure, Context, Result};
use libloading::Library;
use regex::{Captures, Regex};
use serde_json::Value;
use std::ffi::{c_char, CStr, CString};
use unicode_normalization::UnicodeNormalization;

macro_rules! re {
    ($pat:expr) => {{
        static R: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
        R.get_or_init(|| Regex::new($pat).unwrap())
    }};
}
fn number(n: usize, m: &Value) -> String {
    if n < 20 {
        return m["ones"][n].as_str().unwrap().into();
    }
    let (d, suffix) = if n >= 1000 {
        (1000, "tausend")
    } else if n >= 100 {
        (100, "hundert")
    } else {
        (10, "und")
    };
    let (q, r) = (n / d, n % d);
    let one = |x| if x == 1 { "ein".into() } else { number(x, m) };
    if d == 10 {
        return (if r == 0 {
            String::new()
        } else {
            one(r) + suffix
        }) + m["tens"][q].as_str().unwrap();
    }
    let mut result = one(q) + suffix;
    if r > 0 {
        result += &number(r, m)
    }
    result
}
fn ordinal_stem(n: usize, m: &Value) -> String {
    match n {
        1 => "erst".into(),
        3 => "dritt".into(),
        7 => "siebt".into(),
        8 => "acht".into(),
        _ => number(n, m) + if n < 20 { "t" } else { "st" },
    }
}

pub fn normalize(text: &str, m: &Value) -> Result<String> {
    ensure!(
        !text.contains('\0') && text.chars().count() <= 1200 && !text.trim().is_empty(),
        "Bitte 1 bis 1200 Zeichen angeben"
    );
    let mut s: String = text.nfc().collect();
    macro_rules! sub {
        ($p:expr,$r:expr) => {
            s = re!($p).replace_all(&s, $r).into_owned()
        };
    }
    sub!(r"(?i)\b(?:CO2\b|CO₂)", "CO zwei");
    sub!(r"([0-9])\s*€", "$1 Euro");
    // A three-digit group after a dot is a German thousands group.
    sub!(r"\b[1-9][0-9]{0,2}(?:\.[0-9]{3})+\b", |c: &Captures| c[0]
        .replace('.', ""));
    sub!(
        &format!(
            r"(?i)\b((?:am|den|zum|vom|bis zum|ab dem)\s+)?(0?[1-9]|[12][0-9]|3[01])\.(?:(0?[1-9]|1[0-2])\.(?:([0-9]{{4}})\b|\B)|\s*({})(?:\.([0-9]{{4}}))?\b)",
            m["months"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap())
                .collect::<Vec<_>>()
                .join("|")
        ),
        |c: &Captures| {
            let day = c[2].parse().unwrap();
            let month = if let Some(v) = c.get(3) {
                m["months"][v.as_str().parse::<usize>().unwrap() - 1]
                    .as_str()
                    .unwrap()
            } else {
                &c[5]
            };
            let year = c
                .get(4)
                .or(c.get(6))
                .map_or(String::new(), |x| format!(" {}", x.as_str()));
            format!(
                "{}{}{} {month}{year}",
                c.get(1).map_or("", |x| x.as_str()),
                ordinal_stem(day, m),
                if c.get(1).is_some() { "en" } else { "e" }
            )
        }
    );
    sub!(
        r"(?i)\b(im|am|zum|vom|beim|den|dem)\s+([1-9][0-9]?)\.\s+(?-i:([A-ZÄÖÜ]))",
        |c: &Captures| format!(
            "{} {}en {}",
            &c[1],
            ordinal_stem(c[2].parse().unwrap(), m),
            &c[3]
        )
    );
    sub!(
        r"(?i)(^|[^0-9])([01]?[0-9]|2[0-3]):([0-5][0-9])(?::([0-5][0-9]))?(?:\s*Uhr)?\b",
        |c: &Captures| {
            let h = c[2].parse().unwrap();
            let min = c[3].parse().unwrap();
            let mut v =
                c[1].to_owned() + &if h == 1 { "ein".into() } else { number(h, m) } + " Uhr";
            if let Some(seconds) = c.get(4) {
                let sec: usize = seconds.as_str().parse().unwrap();
                if sec > 0 {
                    if min > 0 {
                        v += &format!(" {} Minuten und", min);
                    }
                    return v + &format!(" {} Sekunden", sec);
                }
            }
            if min > 0 {
                v += " ";
                v += &number(min, m)
            }
            v
        }
    );
    sub!(r"(^|\W)[−-]([0-9])", "${1}minus $2");
    sub!(r"([0-9])\s*°(?:\s*C\b)?", "$1 Grad");
    sub!(r"([0-9])\s*%", "$1 Prozent");
    sub!(
        &format!(r"([0-9])\s*({})\b", {
            let mut units: Vec<_> = m["units"]
                .as_object()
                .unwrap()
                .keys()
                .map(|x| regex::escape(x))
                .collect();
            units.sort_by_key(|s| std::cmp::Reverse(s.len()));
            units.join("|")
        }),
        |c: &Captures| format!("{} {}", &c[1], m["units"][&c[2]].as_str().unwrap())
    );
    sub!(
        r"(?i)\b(in|vor|nach|seit|mit|von|ab)\s+1\s+((?:Kilo)?wattstunde|Stunde|Sekunde|Minute|Woche)n?\b",
        "$1 einer $2"
    );
    sub!(
        r"(?i)\b(in|vor|nach|seit|mit|von|ab)\s+1\s+(Tag|Jahr|Monat)\b",
        "$1 einem $2"
    );
    sub!(
        r"(?i)(^|[^0-9.,])1\s+((?:Kilo)?wattstunde|Stunde|Sekunde|Minute|Woche)n?\b",
        "${1}eine $2"
    );
    sub!(
        r"(?i)(^|[^0-9.,])1(\s+(?:Uhr|Grad|Prozent|Euro|Tag|Jahr|Mal|Liter|(?:Kilo)?Watt|(?:Kilo)?gramm|(?:Kilo|Zenti|Milli)?meter|Ampere|Volt)\b)",
        "${1}ein$2"
    );
    ensure!(!re!(r"[0-9]{7}").is_match(&s), "Zahl zu groß");
    sub!(r"([0-9]+)(?:[,.]([0-9]{1,4}))?", |c: &Captures| {
        let mut v = number(c[1].parse().unwrap(), m);
        if let Some(frac) = c.get(2) {
            v += " Komma";
            for d in frac.as_str().bytes() {
                v += " ";
                v += &number((d - b'0') as usize, m)
            }
        }
        v
    });
    sub!(r#"["„“”«»‹›()\[\]{}]"#, " ");
    sub!(r"\s*(?:[:–—…]|\s-\s)\s*", ", ");
    sub!(r"\s+([,.!?])", "$1");
    sub!(r"([.?!,])[.?!,]+", "$1");
    s = s
        .replace('&', " und ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    ensure!(s.chars().count() <= 2400, "Ansage zu lang");
    Ok(s)
}
fn split(s: &str) -> Result<Vec<String>> {
    let mut pieces = Vec::new();
    let marked = re!(r"([.!?])\s+").replace_all(s, "$1;");
    for clause in marked.split(';') {
        let mut part = clause.trim();
        if !part.chars().any(char::is_alphanumeric) {
            continue;
        }
        while let Some((end, _)) = part.char_indices().nth(148) {
            let start = part.char_indices().nth(45).unwrap().0;
            let i = part[start..end]
                .rfind(", ")
                .map(|i| i + start)
                .or_else(|| part[..end].rfind(' '))
                .filter(|&i| i > 0)
                .context("Wort zu lang")?;
            pieces.push(format!("{}.", &part[..i]));
            part = part[i..].trim_start_matches([',', ' ']);
        }
        pieces.push(if part.ends_with(['.', '?', '!']) {
            part.into()
        } else {
            format!("{part}.")
        });
    }
    ensure!(
        (1..=32).contains(&pieces.len()),
        "Bitte 1 bis 32 Sätze angeben"
    );
    Ok(pieces)
}

type Phonemes = unsafe extern "C" fn(*mut *const c_char, i32, i32) -> *const c_char;
pub struct Frontend {
    _lib: Library,
    phones: Phonemes,
    meta: Value,
}
fn clean(t: &str) -> &str {
    t.trim_start_matches(['ˈ', 'ˌ'])
}
fn stress(t: &str) -> usize {
    if t.starts_with('ˈ') {
        1
    } else if t.starts_with('ˌ') {
        2
    } else {
        0
    }
}

// eSpeak NG 1.51 on Debian 12 prints "??" for German UR (e.g. "durch").
// The native phoneme names retain UR. Repair only confirmed gaps in that word.
fn recover_ur(ipa: &str, native: &str) -> Result<String> {
    let mut codes = native.split_whitespace();
    let mut out = String::new();
    for word in ipa.split_whitespace() {
        let code = codes.next().context("Abweichende Lautschrift")?;
        if word.contains("??") {
            let count = code
                .split('_')
                .filter(|s| s.trim_start_matches(['\'', ',']) == "UR")
                .count();
            ensure!(
                count == word.matches("??").count() && !word.contains("ʊɐ"),
                "Unbekannter Laut ??"
            );
            out.push_str(&word.replace("??", "ʊɐ"));
        } else {
            out.push_str(word);
        }
        out.push(' ');
    }
    ensure!(codes.next().is_none(), "Abweichende Lautschrift");
    Ok(out)
}

#[test]
fn legacy_german_ur() {
    // IPA and native formats may have different counts of separators.
    let ipa = "_ɪ_s_t d_ˈ??_ç f_l_ˈɛ_n_s_b_??_k k_ˌ??_ts";
    let native = "_|_I_s_t d_'UR_C f_l_'E_n_s_b_UR_k k_,UR_ts";
    assert_eq!(
        recover_ur(ipa, native).unwrap().trim(),
        "_ɪ_s_t d_ˈʊɐ_ç f_l_ˈɛ_n_s_b_ʊɐ_k k_ˌʊɐ_ts"
    );
    assert!(recover_ur("d_??_ç", "d_'U_C").is_err());
    assert!(recover_ur("d_??_ç", "d_'UR_C k_UR_ts").is_err());
    assert!(recover_ur("d_??_ç k_??_ts", "d_'UR_C").is_err());
}

impl Frontend {
    pub fn new(meta: Value) -> Result<Self> {
        let name = std::env::var("VIVIAN_ESPEAK").unwrap_or_else(|_| "libespeak-ng.so.1".into());
        let path = std::env::var("VIVIAN_DATA")
            .ok()
            .map(CString::new)
            .transpose()?;
        // SAFETY: eSpeak NG ABI. The library stays loaded for every call.
        unsafe {
            let lib = Library::new(name).context("eSpeak NG laden")?;
            let init = lib.get::<unsafe extern "C" fn(i32, i32, *const c_char, i32) -> i32>(
                b"espeak_Initialize",
            )?;
            let voice =
                lib.get::<unsafe extern "C" fn(*const c_char) -> i32>(b"espeak_SetVoiceByName")?;
            ensure!(
                init(
                    2,
                    0,
                    path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
                    0x8000
                ) > 0
                    && voice(c"de".as_ptr()) == 0,
                "eSpeak NG benötigt deutsche Sprachdaten"
            );
            let phones = *lib.get::<Phonemes>(b"espeak_TextToPhonemes")?;
            Ok(Self {
                _lib: lib,
                phones,
                meta,
            })
        }
    }
    fn transcribe(&self, data: &CStr, mode: i32) -> Result<String> {
        let mut ptr = data.as_ptr();
        let mut ipa = String::new();
        // SAFETY: the NUL-terminated input stays valid. Copy the static buffer immediately.
        // Only the synthesis thread calls eSpeak in server mode.
        unsafe {
            while !ptr.is_null() && *ptr != 0 {
                let old = ptr;
                let p = (self.phones)(&mut ptr, 1, mode | (95 << 8));
                ensure!(
                    !p.is_null() && (ptr.is_null() || ptr > old),
                    "Lautschrift fehlgeschlagen"
                );
                ipa.push_str(CStr::from_ptr(p).to_str()?);
                ipa.push(' ');
            }
        }
        Ok(ipa)
    }

    fn encode(&mut self, s: &str) -> Result<Features> {
        let mut tokens = Vec::new();
        let text = s.replace('!', ".");
        for cap in re!(r"[^,.?]+|[,.?]").find_iter(&text) {
            let phrase = cap.as_str().trim();
            if phrase.is_empty() {
                continue;
            }
            if matches!(phrase, "," | "." | "?") {
                tokens.push((phrase, 0));
                continue;
            }
            let data = CString::new(phrase)?;
            let mut ipa = self.transcribe(&data, 2)?;
            if ipa.contains("??") {
                ipa = recover_ur(&ipa, &self.transcribe(&data, 0)?)?;
            }
            for word in re!(r"\([a-z-]+\)").replace_all(&ipa, "").split_whitespace() {
                let raw: Vec<_> = word.split('_').filter(|w| !w.is_empty()).collect();
                if raw.is_empty() {
                    continue;
                }
                if !tokens.is_empty() {
                    tokens.push(("|", 0))
                }
                let key = raw.iter().map(|t| clean(t)).collect::<Vec<_>>().join(" ");
                if let Some(c) = self.meta["words"][&key].as_str() {
                    tokens.extend(c.split_whitespace().map(|t| (clean(t), stress(t))));
                } else {
                    for t in raw {
                        let v = clean(t);
                        if let Some(a) = self.meta["approx"][v].as_str() {
                            for (i, p) in a.split_whitespace().enumerate() {
                                tokens.push((p, if i == 0 { stress(t) } else { 0 }))
                            }
                        } else {
                            let key = self.meta["vocab"]
                                .as_object()
                                .unwrap()
                                .get_key_value(v)
                                .with_context(|| format!("Unbekannter Laut {v}"))?
                                .0;
                            tokens.push((key.as_str(), stress(t)));
                        }
                    }
                }
            }
        }
        ensure!(tokens.len() <= 250, "Zu viele Laute");
        let mut rows: Features = vec![[2, 0, 0, 0, 0, 0, 0]];
        let mut gap = 0;
        let mut comma = 0;
        for (t, accent) in tokens.into_iter().chain([("<ende>", 0)]) {
            if matches!(t, "|" | "," | "." | "?") {
                gap = 1;
                comma |= (t == ",") as usize;
                continue;
            }
            let prev = rows.last_mut().unwrap();
            prev[3] = gap;
            prev[5] = comma;
            let id = self.meta["vocab"][t].as_u64().context("Unbekannter Laut")? as usize;
            rows.push([id, accent, gap, 0, comma, 0, 0]);
            gap = 0;
            comma = 0;
        }
        ensure!(rows.len() > 2, "Keine Laute");
        for r in &mut rows {
            r[6] = text.contains('?') as usize
        }
        Ok(rows)
    }
    pub fn prepare(&mut self, text: &str) -> Result<Vec<Features>> {
        split(&normalize(text, &self.meta)?)?
            .iter()
            .map(|s| self.encode(s))
            .collect()
    }
}
#[test]
fn numbers() {
    let m = crate::meta();
    for (a, b) in [
        ("1.500 W", "eintausendfünfhundert Watt"),
        (
            "1.234,56 €",
            "eintausendzweihundertvierunddreißig Komma fünf sechs Euro",
        ),
        ("0.125", "null Komma eins zwei fünf"),
        ("Fenster im 1. Stock offen", "Fenster im ersten Stock offen"),
        (
            "07:15:30 Uhr",
            "sieben Uhr fünfzehn Minuten und dreißig Sekunden",
        ),
        ("07:01:01", "sieben Uhr eine Minute und eine Sekunde"),
        ("07:00:00", "sieben Uhr"),
        (
            "Am 22.12. kommt die Müllabfuhr",
            "Am zweiundzwanzigsten Dezember kommt die Müllabfuhr",
        ),
        ("am 3. März", "am dritten März"),
        ("1 €", "ein Euro"),
        ("CO₂-Wert und CO2", "CO zwei-Wert und CO zwei"),
        ("06:42 Uhr", "sechs Uhr zweiundvierzig"),
        ("01:00", "ein Uhr"),
        ("−3,5 °C", "minus drei Komma fünf Grad"),
        ("1%", "ein Prozent"),
        ("1 min", "eine Minute"),
        ("in 1 Minute", "in einer Minute"),
        ("3,5 kWh", "drei Komma fünf Kilowattstunden"),
        (
            "am 22.12.2026",
            "am zweiundzwanzigsten Dezember zweitausendsechsundzwanzig",
        ),
        ("21.1°C", "einundzwanzig Komma eins Grad"),
        ("Achtung: Licht an!", "Achtung, Licht an!"),
    ] {
        assert_eq!(normalize(a, &m).unwrap(), b);
    }
    assert!(split(&"ü".repeat(150)).is_err());
    assert!(split(&"Ja. ".repeat(33)).is_err());
}

#[test]
fn input_limits_and_unicode() {
    let m = crate::meta();
    for invalid in ["", "  ", "Ha\0llo", "1000000", &"ä".repeat(1201)] {
        assert!(normalize(invalid, &m).is_err());
    }
    assert_eq!(normalize("Tu\u{308}r auf!", &m).unwrap(), "Tür auf!");
    assert_eq!(
        split("Hallo! Alles klar? Ja; sehr gut").unwrap(),
        ["Hallo!", "Alles klar?", "Ja.", "sehr gut."]
    );
    assert_eq!(split(&"Ja. ".repeat(32)).unwrap().len(), 32);
}
