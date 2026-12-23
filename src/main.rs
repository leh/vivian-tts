mod audio;
mod model;
mod server;
mod text;
use anyhow::{ensure, Result};
use clap::Parser;
use model::Model;
use std::io::{BufRead, Write};
use text::Frontend;

#[derive(Parser)]
#[command(
    version,
    about = "Vivian – German text-to-speech for WAV files or Wyoming"
)]
struct Args {
    /// Run the Wyoming server until Ctrl+C
    #[arg(long, conflicts_with_all = ["text", "ausgabe", "hauch", "features"])]
    server: bool,
    /// Local address to bind the server to
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port (0 selects an available port)
    #[arg(long, default_value_t = 10201)]
    port: u16,
    /// Number of speech segments to synthesize in parallel (1 or 2)
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2))]
    kerne: u8,
    /// Use the breathier Hauch style for WAV output
    #[arg(long)]
    hauch: bool,
    /// Read one line at a time from stdin and print its model features as JSON
    #[arg(long, conflicts_with_all = ["text", "ausgabe"])]
    features: bool,
    /// New WAV file (24 kHz, mono, 16-bit PCM)
    #[arg(short = 'o', long, required_unless_present_any = ["server", "features"])]
    ausgabe: Option<std::path::PathBuf>,
    /// German plain text to synthesize
    #[arg(required_unless_present_any = ["server", "features"], allow_hyphen_values = true)]
    text: Option<String>,
}
fn meta() -> serde_json::Value {
    serde_json::from_str(include_str!("../assets/meta.json")).unwrap()
}
struct Engine {
    front: Frontend,
    model: Model,
    dual: bool,
}
impl Engine {
    fn say(&mut self, text: &str, night: bool) -> Result<Vec<i16>> {
        let parts = self.front.prepare(text)?;
        let mut y = Vec::new();
        for (i, pair) in parts.chunks(2).enumerate() {
            if i != 0 {
                y.resize(y.len() + 2640, 0.)
            }
            let model = &self.model;
            let render = |j: usize| model.render(&pair[j], night, 19 + 2 * i + j);
            std::thread::scope(|s| {
                let second = (self.dual && pair.len() == 2).then(|| s.spawn(|| render(1)));
                y.extend(render(0));
                if pair.len() == 2 {
                    y.resize(y.len() + 2640, 0.);
                    y.extend(second.map_or_else(|| render(1), |t| t.join().unwrap()));
                }
            });
        }
        audio::pcm(y)
    }
}
fn main() -> Result<()> {
    let args = Args::parse();
    let m = meta();
    let mut front = Frontend::new(m.clone())?;
    if args.features {
        for line in std::io::stdin().lock().lines() {
            println!("{}", serde_json::to_string(&front.prepare(&line?).ok())?);
        }
        return Ok(());
    }
    let mut engine = Engine {
        front,
        model: Model::new(&m),
        dual: args.kerne == 2,
    };
    if args.server {
        engine.front.prepare("Hallo.")?;
        return server::serve(engine, &args.host, args.port);
    }
    let path = args.ausgabe.unwrap();
    ensure!(
        path.extension().is_some_and(|s| s == "wav"),
        "Bitte eine WAV-Datei angeben"
    );
    let pcm = engine.say(&args.text.unwrap(), args.hauch)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create_new(path)?);
    let mut wav = hound::WavWriter::new(
        &mut file,
        hound::WavSpec {
            channels: 1,
            sample_rate: 24000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for x in pcm {
        wav.write_sample(x)?;
    }
    wav.finalize()?;
    file.flush()?;
    Ok(())
}

#[test]
fn cli_modes() {
    use clap::CommandFactory;
    Args::command().debug_assert();
    let server = Args::try_parse_from(["vivian", "--server"]).unwrap();
    assert_eq!((server.host.as_str(), server.port), ("127.0.0.1", 10201));
    assert!(Args::try_parse_from(["vivian", "--kerne", "3", "--server"]).is_err());
    assert!(Args::try_parse_from(["vivian", "--server", "--hauch"]).is_err());
    assert!(Args::try_parse_from(["vivian", "Hallo"]).is_err());
    assert!(Args::try_parse_from(["vivian", "-o", "a.wav", "--", "-3 °C"]).is_ok());
}
