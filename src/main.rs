mod audio;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod dotprod;
mod model;
#[cfg(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "arm", target_abi = "eabihf")
))]
mod packed;
mod server;
mod simd;
#[cfg(all(target_arch = "arm", target_abi = "eabihf"))]
mod smlad;
mod text;
use anyhow::{ensure, Result};
use clap::Parser;
use model::{Model, Precision};
use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use text::Frontend;

#[derive(Parser)]
#[command(
    name = "vivian",
    version,
    about = "Vivian TTS – German text-to-speech for WAV files or Wyoming"
)]
struct Args {
    /// Run the Wyoming server until Ctrl+C
    #[arg(long, conflicts_with_all = ["text", "ausgabe", "features"])]
    server: bool,
    /// Local address to bind the server to
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// TCP port (0 selects an available port)
    #[arg(long, default_value_t = 10201)]
    port: u16,
    /// Maximum number of synthesis threads (1 or 2)
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=2))]
    kerne: u8,
    /// Require the INT8 audio head (automatic on ARM64 with dot product)
    #[arg(long, conflicts_with = "features")]
    int8: bool,
    /// Require the integer audio head and adapter (automatic on ARM32 hard-float)
    #[arg(long, conflicts_with_all = ["int8", "int8_decoder", "features","fp32"])]
    smlad: bool,
    /// Force floating-point synthesis on all CPUs
    #[arg(long, conflicts_with_all = ["int8", "int8_decoder", "features"])]
    fp32: bool,
    /// Also use the experimental INT8 acoustic decoder (requires ARM64 dot product)
    #[arg(long, conflicts_with = "features")]
    int8_decoder: bool,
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
    fn say(&mut self, text: &str) -> Result<Vec<i16>> {
        let parts = self.front.prepare(text)?;
        let model = &self.model;
        if parts.len() == 1 {
            return audio::pcm(model.render(&parts[0], 19, || self.dual));
        }

        const PAUSE: usize = 2640;
        let y = if self.dual {
            // Phoneme count estimates work. Keep the original index for both
            // the noise seed and output order, regardless of which worker wins.
            let mut chunks = vec![Vec::new(); parts.len()];
            let mut jobs: Vec<_> = chunks.iter_mut().enumerate().collect();
            jobs.sort_unstable_by_key(|(i, _)| parts[*i].len());
            let jobs = std::sync::Mutex::new(jobs);
            let spare = AtomicBool::new(false);
            let work = || {
                loop {
                    let job = jobs.lock().unwrap().pop();
                    let Some((i, dst)) = job else { break };
                    *dst = model.render(&parts[i], 19 + i, || spare.load(Ordering::Relaxed));
                }
                // The queue only shrinks. The remaining segment may now use both cores.
                spare.store(true, Ordering::Relaxed);
            };
            std::thread::scope(|s| {
                s.spawn(work);
                work();
            });
            let mut chunks = chunks.into_iter();
            let mut samples = chunks.next().unwrap();
            samples.reserve_exact(
                audio::PCM_PADDING
                    + chunks
                        .as_slice()
                        .iter()
                        .map(|chunk| chunk.len() + PAUSE)
                        .sum::<usize>(),
            );
            for chunk in chunks {
                samples.resize(samples.len() + PAUSE, 0.);
                samples.extend(chunk);
            }
            samples
        } else {
            let mut samples = model.render(&parts[0], 19, || false);
            for (i, part) in parts.iter().enumerate().skip(1) {
                samples.resize(samples.len() + PAUSE, 0.);
                samples.extend(model.render(part, 19 + i, || false));
            }
            samples
        };
        audio::pcm(y)
    }
}
impl Args {
    fn precision(&self, supported: bool) -> Result<Precision> {
        ensure!(
            supported || !(self.int8 || self.int8_decoder),
            "INT8 benötigt ARM64 mit Dot-Product-Erweiterung"
        );
        if self.smlad {
            ensure!(
                Precision::Smlad.supported(),
                "SMLAD benötigt 32-Bit-ARM mit Hard-Float"
            );
            return Ok(Precision::Smlad);
        }
        Ok(if self.fp32 {
            Precision::Fp32
        } else if !supported && Precision::Smlad.supported() {
            Precision::Smlad
        } else if !supported {
            Precision::Fp32
        } else if self.int8_decoder {
            Precision::Decoder
        } else {
            Precision::Head
        })
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    let precision = args.precision(model::supports_int8())?;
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
        model: Model::new(&m, precision),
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
    let pcm = engine.say(&args.text.unwrap())?;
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
    assert!(Args::try_parse_from(["vivian", "--hauch", "-o", "a.wav", "Hallo"]).is_err());
    assert!(Args::try_parse_from(["vivian", "Hallo"]).is_err());
    assert!(Args::try_parse_from(["vivian", "-o", "a.wav", "--", "-3 °C"]).is_ok());
}

#[test]
fn precision_selection() {
    let parse = |flag: &str| Args::try_parse_from(["vivian", "--server", flag]).unwrap();
    let auto = Args::try_parse_from(["vivian", "--server"]).unwrap();
    assert_eq!(
        parse("--smlad").precision(false).ok(),
        Precision::Smlad.supported().then_some(Precision::Smlad)
    );
    for flag in ["--fp32", "--int8", "--int8-decoder", "--features"] {
        assert!(Args::try_parse_from(["vivian", "--smlad", flag]).is_err());
    }
    let default = if cfg!(all(target_arch = "arm", target_abi = "eabihf")) {
        Precision::Smlad
    } else {
        Precision::Fp32
    };
    assert_eq!(auto.precision(false).unwrap(), default);
    assert_eq!(auto.precision(true).unwrap(), Precision::Head);
    for supported in [false, true] {
        assert_eq!(
            parse("--fp32").precision(supported).unwrap(),
            Precision::Fp32
        );
    }
    for (flag, mode) in [
        ("--int8", Precision::Head),
        ("--int8-decoder", Precision::Decoder),
    ] {
        assert!(parse(flag).precision(false).is_err());
        assert_eq!(parse(flag).precision(true).unwrap(), mode);
        assert!(Args::try_parse_from(["vivian", "--server", flag, "--fp32"]).is_err());
    }
}
