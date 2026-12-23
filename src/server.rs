use crate::Engine;
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, BufWriter, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{mpsc, Arc},
    time::Duration,
};

const DAY: &str = "de_DE-vivian-alltag";
const NIGHT: &str = "de_DE-vivian-hauch";
fn info() -> Value {
    let item = |name: &str, description: &str| {
        json!({
            "name": name,
            "description": description,
            "installed": true,
            "version": env!("CARGO_PKG_VERSION"),
            "attribution": {
                "name": "Vivian mit Paradee von Sahil Mahendrakar",
                "url": "https://github.com/sahilmahendrakar/paradee"
            }
        })
    };
    let mut program = item("vivian", "Vivian für deutsche Ansagen");
    program["voices"] = [(DAY, "Vivian – Alltag"), (NIGHT, "Vivian – Hauch")]
        .map(|(name, desc)| {
            let mut v = item(name, desc);
            v["languages"] = json!(["de_DE"]);
            v
        })
        .into();
    json!({"tts":[program]})
}
fn synth(engine: &mut Engine, d: &Value) -> Result<Vec<i16>> {
    let voice = &d["voice"];
    ensure!(voice.is_null() || voice.is_object(), "Stimme");
    let name = &voice["name"];
    let lang = &voice["language"];
    ensure!(name.is_null() || name == DAY || name == NIGHT, "Stimme");
    ensure!(
        lang.is_null()
            || lang.as_str().is_some_and(|s| s
                .split(['-', '_'])
                .next()
                .unwrap()
                .eq_ignore_ascii_case("de")),
        "Sprache"
    );
    ensure!(
        d["text_format"].is_null() || d["text_format"] == "text",
        "Format"
    );
    engine.say(d["text"].as_str().context("Text fehlt")?, name == NIGHT)
}
type Job = (Value, mpsc::Sender<Result<Vec<i16>>>);
fn handle(socket: TcpStream, tx: mpsc::SyncSender<Job>) -> Result<()> {
    socket.set_nodelay(true)?;
    socket.set_read_timeout(Some(Duration::from_secs(60)))?;
    socket.set_write_timeout(Some(Duration::from_secs(15)))?;
    let mut reader = BufReader::new(&socket);
    let mut writer = BufWriter::new(&socket);
    loop {
        let mut line = String::new();
        if reader.by_ref().take(16384).read_line(&mut line)? == 0 {
            return Ok(());
        }
        ensure!(line.ends_with('\n'), "Header zu lang");
        let h: Value = serde_json::from_str(&line)?;
        let mut d = h.get("data").cloned().unwrap_or(json!({}));
        for key in ["data_length", "payload_length"] {
            let Some(field) = h.get(key) else { continue };
            let n = field.as_u64().context("Länge fehlt")?;
            ensure!(n <= 65536, "Nachricht zu groß");
            if n > 0 {
                let mut buf = vec![0; n as usize];
                reader.read_exact(&mut buf)?;
                if key == "data_length" {
                    d.as_object_mut()
                        .context("Daten")?
                        .extend(serde_json::from_slice::<serde_json::Map<String, Value>>(
                            &buf,
                        )?);
                }
            }
        }
        let mut send = |kind: &str, data: &Value, bytes: &[u8]| -> Result<()> {
            writeln!(
                writer,
                "{}",
                json!({"type":kind,"data":data,"payload_length":bytes.len()})
            )?;
            writer.write_all(bytes)?;
            Ok(())
        };
        match h["type"].as_str() {
            Some("describe") => send("info", &info(), &[])?,
            Some("ping") => send("pong", &d, &[])?,
            Some("synthesize") => {
                let (reply, rx) = mpsc::channel();
                tx.send((d, reply))
                    .map_err(|_| anyhow::anyhow!("Dienst beendet"))?;
                if let Ok(pcm) = rx.recv()? {
                    let fmt = json!({"rate":24000,"width":2,"channels":1});
                    send("audio-start", &fmt, &[])?;
                    let mut buf = Vec::with_capacity(4800);
                    for chunk in pcm.chunks(2400) {
                        buf.clear();
                        for x in chunk {
                            buf.extend(x.to_le_bytes());
                        }
                        send("audio-chunk", &fmt, &buf)?;
                    }
                    send("audio-stop", &json!({}), &[])?;
                } else {
                    send(
                        "error",
                        &json!({"text":"Ansage, Sprache oder Stimme nicht unterstützt.","code":"invalid-input"}),
                        &[],
                    )?;
                }
            }
            _ => continue,
        }
        writer.flush()?;
    }
}
pub fn serve(mut engine: Engine, host: &str, port: u16) -> Result<()> {
    let listener = TcpListener::bind((host, port))?;
    println!("Vivian bereit auf {}", listener.local_addr()?);
    let (tx, rx) = mpsc::sync_channel::<Job>(8);
    std::thread::spawn(move || {
        let clients = Arc::new(());
        for socket in listener.incoming().flatten() {
            if Arc::strong_count(&clients) > 16 {
                continue;
            }
            let guard = clients.clone();
            let channel = tx.clone();
            std::thread::spawn(move || {
                let _ = handle(socket, channel);
                drop(guard)
            });
        }
    });
    for (data, reply) in rx {
        let _ = reply.send(synth(&mut engine, &data));
    }
    Ok(())
}
