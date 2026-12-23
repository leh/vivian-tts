// Port of the Paradee spectral synthesizer by Sahil Mahendrakar (Apache-2.0).
use anyhow::{ensure, Result};
use realfft::{num_complex::Complex32 as C, RealFftPlanner};
use std::f32::consts::PI;
use std::sync::OnceLock;

const BANK_SAMPLES: usize = 96_000;
type NoiseFrame = OnceLock<Box<[C]>>;

fn noise(n: usize, seed: usize) -> Vec<f32> {
    let bank = include_bytes!("../assets/noise.bin");
    let mut x = Vec::with_capacity(n);
    if seed <= 20 {
        let start = (seed - 19) * BANK_SAMPLES * 4;
        x.extend(
            bank[start..start + 4 * n.min(BANK_SAMPLES)]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| f32::from_le_bytes(*p)),
        );
    }
    let mut state = seed as u64;
    let mut uniform = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 40) as f32 + 1.) / 16777216.
    };
    while x.len() < n {
        let r = (-2. * uniform().ln()).sqrt();
        let (s, c) = (2. * PI * uniform()).sin_cos();
        x.push(r * c);
        x.push(r * s)
    }
    x.truncate(n);
    x
}

struct Mix<'a> {
    window: &'a Window,
    row: &'a [f32],
    extra: &'a [Vec<C>],
    noise_gain: &'a [f32],
    harmonic_gain: &'a [f32],
    turn: C,
}

impl Mix<'_> {
    fn apply(&self, base: &mut [C]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let (start, rot) = self.groups(base);
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        let (start, rot) = (0, C::new(1., 0.));
        self.scalar(base, start, rot);
    }

    fn scalar(&self, base: &mut [C], start: usize, mut rot: C) {
        for (i, (&(j, t), y)) in self.window.map.iter().zip(base).enumerate().skip(start) {
            let g = |k: usize| {
                let a = j + 80 * k;
                self.row[a] * (1. - t) + self.row[a + 1] * t
            };
            for (k, signal) in self.extra.iter().take(4).enumerate() {
                *y += signal[i] * g(4 + k)
            }
            let u = C::new(g(1), g(2));
            *y = *y * self.noise_gain[i]
                + self.extra[4][i]
                    * self.harmonic_gain[i]
                    * (u / u.norm_sqr().sqrt().max(1e-4))
                    * rot;
            rot *= self.turn;
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod mixing;

struct Window {
    n: usize,
    hop: usize,
    win: Vec<f32>,
    divisors: [Vec<f32>; 3],
    cache: [Vec<NoiseFrame>; 2],
    map: Vec<(usize, f32)>,
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    groups: Vec<mixing::Group>,
    fft: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
    inv: std::sync::Arc<dyn realfft::ComplexToReal<f32>>,
}
impl Window {
    fn new(n: usize, hop: usize, bands: usize) -> Self {
        let mut p = RealFftPlanner::new();
        let win: Vec<f32> = (0..n)
            .map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos()) as f32)
            .collect();
        // For these windows only the first and last hops have missing
        // neighbours. Simulate three hops once, in overlap-add order.
        assert!(n == 2 * hop || n == 4 * hop);
        let divisors = std::array::from_fn(|r| {
            (0..hop)
                .map(|j| {
                    let i = r * hop + j + n / 2;
                    let mut sum = 0.;
                    for center in (0..=3 * hop).step_by(hop) {
                        if let Some(&v) = win.get(i.wrapping_sub(center)) {
                            sum += v * v;
                        }
                    }
                    sum * n as f32
                })
                .collect()
        });
        let map: Vec<_> = (0..=n / 2)
            .map(|i| {
                let a = (24000. * i as f32 / n as f32 / 700.).ln_1p() / (12000f32 / 700.).ln_1p()
                    * (bands - 1) as f32;
                let j = (a as usize).min(bands - 2);
                (j, a - j as f32)
            })
            .collect();
        Self {
            n,
            hop,
            win,
            divisors,
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            groups: mixing::Group::build(&map, bands),
            map,
            cache: Default::default(),
            fft: p.plan_fft_forward(n),
            inv: p.plan_fft_inverse(n),
        }
    }
    fn enable_cache(&mut self) {
        for bank in &mut self.cache {
            bank.resize_with(BANK_SAMPLES / self.hop, OnceLock::new);
        }
    }

    fn overlap(
        &self,
        signals: &[Vec<f32>],
        out: &mut [f32],
        coef: &[f32],
        f0: &[f32],
        seed: usize,
        parallel: bool,
    ) {
        let render = |dst: &mut [f32], offset| self.region(signals, dst, coef, f0, seed, offset);
        if parallel {
            let mid = out.len() / 2;
            let (left, right) = out.split_at_mut(mid);
            std::thread::scope(|scope| {
                scope.spawn(|| render(right, mid));
                render(left, 0);
            });
        } else {
            render(out, 0);
        }
    }

    fn region(
        &self,
        signals: &[Vec<f32>],
        out: &mut [f32],
        coef: &[f32],
        f0: &[f32],
        seed: usize,
        offset: usize,
    ) {
        let Self {
            n,
            hop,
            win,
            divisors,
            map,
            fft,
            inv,
            cache,
            ..
        } = self;
        let (n, hop) = (*n, *hop);
        let mut frame = vec![0.; n];
        let mut scratch = vec![C::default(); fft.get_scratch_len().max(inv.get_scratch_len())];
        let mut spec = vec![vec![C::default(); n / 2 + 1]; signals.len()];
        let len = signals[0].len();
        let end = offset + out.len();
        let burst = n == 150;
        let bank = if (19..=20).contains(&seed) {
            &cache[seed - 19][..]
        } else {
            &[]
        };
        let stride = if burst { 24 } else { 641 };
        assert_eq!(coef.len(), stride * (len / hop));

        let mut gains = vec![0.; map.len() * 2];
        // Each worker reads the full signal and adds only frames that touch
        // its samples. Shared boundary frames retain the same addition order.
        let first = (offset + hop).saturating_sub(n / 2) / hop;
        let last = ((end - 1 + n / 2) / hop).min(len / hop);
        for r in first..=last {
            let center = r * hop;
            let lo = center.saturating_sub(n / 2);
            let hi = len.min(center + n / 2);
            let voiced = !burst && f0[lo / 300..hi.div_ceil(300)].iter().any(|&v| v > 10.);
            let interior = center >= n / 2 && center + n / 2 <= len;
            // Burst input is reversed. Its offset in the fixed bank counts
            // from the end of this segment. Reflected edges depend on length.
            let index = if burst { len / hop - r } else { r };
            // Even long segments start with the same four seconds of noise.
            let bank_end = if burst { len - lo } else { hi };
            let mut slot = if interior && bank_end <= BANK_SAMPLES {
                bank.get(index)
            } else {
                None
            };
            for (x, z) in signals
                .iter()
                .zip(&mut spec)
                .take(if voiced { 6 } else { 1 })
            {
                // Only the first channel is independent of the pitch contour.
                let entry = slot.take();
                if let Some(saved) = entry.and_then(OnceLock::get) {
                    z.copy_from_slice(saved);
                    continue;
                }
                if interior {
                    for ((a, b), w) in frame.iter_mut().zip(&x[lo..hi]).zip(win) {
                        *a = b * w;
                    }
                } else {
                    for i in 0..n {
                        let j = (center + i).abs_diff(n / 2);
                        frame[i] = x[if j >= len { 2 * len - 2 - j } else { j }] * win[i];
                    }
                }
                fft.process_with_scratch(&mut frame, z, &mut scratch)
                    .unwrap();
                if let Some(entry) = entry {
                    entry.get_or_init(|| z.clone().into_boxed_slice());
                }
            }
            let start = r.min(len / hop - 1) * stride;
            let row = &coef[start..start + stride];
            let (base, extra) = spec.split_first_mut().unwrap();
            let freq = f0[(r / 2).min(f0.len() - 1)].max(60.);
            let step = if voiced {
                PI * 40. / freq * row[640].tanh()
            } else {
                0.
            };
            let turn = C::from_polar(1., step);
            // Interpolate first so the exponential loop can run on contiguous lanes.
            let (noise_gain, harmonic_gain) = gains.split_at_mut(map.len());
            let interpolate = |dst: &mut [f32], offset: usize| {
                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                let start = mixing::interpolate(dst, &row[offset..], &self.groups);
                #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
                let start = 0;
                for (gain, &(j, t)) in dst[start..].iter_mut().zip(&map[start..]) {
                    let a = offset + j;
                    *gain = row[a] * (1. - t) + row[a + 1] * t;
                }
                for v in dst {
                    *v = crate::model::exp_small(v.min(6.));
                }
            };
            interpolate(noise_gain, if burst { 0 } else { 3 * 80 });
            if voiced {
                interpolate(harmonic_gain, 0);
                let mix = Mix {
                    window: self,
                    row,
                    extra,
                    noise_gain,
                    harmonic_gain,
                    turn,
                };
                mix.apply(base);
            } else {
                for (y, gain) in base.iter_mut().zip(noise_gain) {
                    *y *= *gain;
                }
            }
            base[0].im = 0.;
            base[n / 2].im = 0.;
            inv.process_with_scratch(base, &mut frame, &mut scratch)
                .unwrap();
            for j in lo.max(offset)..hi.min(end) {
                let i = j + n / 2 - center;
                out[j - offset] += frame[i] * win[i];
            }
        }
        for (r, chunk) in out.chunks_exact_mut(hop).enumerate() {
            let start = offset + r * hop;
            let table = if start == 0 {
                0
            } else if start + hop == len {
                2
            } else {
                1
            };
            for (y, &w) in chunk.iter_mut().zip(&divisors[table]) {
                *y /= w;
            }
        }
    }
}
// Taylor series for |x| <= pi/2. Keep the leading x exact near zero
// because this sine also divides the harmonic excitation.
#[inline(always)]
fn phase_sin(x: f32) -> f32 {
    let z = x * x;
    x * (1.
        + z * (-1. / 6.
            + z * (1. / 120.
                + z * (-1. / 5040.
                    + z * (1. / 362880. + z * (-1. / 39916800. + z / 6227020800.))))))
}

// The harmonic multiplier is at most 65. Split pi to keep the residual
// accurate when subtracting up to 33 half-turns.
#[inline(always)]
fn harmonic_sin(x: f32) -> f32 {
    let turns = (x * std::f32::consts::FRAC_1_PI).round_ties_even();
    let reduced = (x - turns * 3.140625) - turns * 0.0009676536;
    let sign = (turns as i32 as u32) << 31;
    f32::from_bits(phase_sin(reduced).to_bits() ^ sign)
}

// Keep the phase lookup out of the arithmetic loop to allow SIMD.
crate::simd::kernel! {
    fn excite(channels: [&mut [f32; 300]; 6], phase: &[f32; 300], k: f32) {
        let [input, cos1, sin1, cos2, sin2, harmonics] = channels;
        for (j, &a) in phase.iter().enumerate() {
            let den = phase_sin(a);
            harmonics[j] = harmonic_sin(k * a) * harmonic_sin((k + 1.) * a)
                / if den == 0. { 1. } else { den }
                * 0.1;
            // Double the reduced angle instead of reducing the phase again.
            let cos_a = phase_sin(std::f32::consts::FRAC_PI_2 - a.abs());
            let s = 2. * den * cos_a;
            let c = 1. - 2. * den * den;
            let noise = input[j];
            cos1[j] = noise * c;
            sin1[j] = noise * s;
            cos2[j] = noise * (c * c - s * s);
            sin2[j] = noise * (2. * s * c);
        }
    }

}

pub struct Synth {
    main: Window,
    burst: Window,
}
impl Synth {
    pub fn new() -> Self {
        Self {
            main: Window::new(600, 150, 80),
            burst: Window::new(150, 75, 24),
        }
    }
    pub fn enable_noise_cache(&mut self) {
        self.main.enable_cache();
        self.burst.enable_cache();
    }
    pub fn render(&self, f: &[f32], o: &[f32], b: &[f32], seed: usize, parallel: bool) -> Vec<f32> {
        let n = f.len() * 300;
        let mut x: [Vec<f32>; 6] =
            std::array::from_fn(|i| if i == 0 { noise(n, seed) } else { vec![0.; n] });
        let mut cycles = 0f64;
        let starts: Vec<_> = f
            .iter()
            .map(|&v| {
                cycles += v as f64 / 80.;
                cycles.fract() as f32
            })
            .collect();
        for (r, &v) in f.iter().enumerate() {
            if v <= 10. {
                continue;
            }
            let k = ((11000. / v).ceil() - 1.).min(64.);
            let mut phase = [0.; 300];
            for (offset, angle) in phase.iter_mut().enumerate() {
                let j = r * 300 + offset;
                let p = (j as f32 + 0.5) / 300. - 0.5;
                let i = p as usize;
                let cyc = starts[i]
                    + (p - i as f32).max(0.) * (f.get(i + 1).copied().unwrap_or_default() / 80.);
                *angle = PI * (cyc - cyc.round_ties_even());
            }
            excite(
                x.each_mut()
                    .map(|channel| channel[r * 300..].first_chunk_mut().unwrap()),
                &phase,
                k,
            );
        }
        let mut y = vec![0.; n];
        self.main.overlap(&x, &mut y, o, f, seed, parallel);
        let mut noise = x.into_iter().next().unwrap();
        noise.reverse();
        let mut burst = vec![0.; n];
        self.burst
            .overlap(&[noise], &mut burst, b, f, seed, parallel);
        for (a, z) in y.iter_mut().zip(burst) {
            *a += z;
        }
        y
    }
}

pub const PCM_PADDING: usize = 5700;

// K-weighting with two biquads, followed by absolute and relative gating.
pub fn pcm(mut x: Vec<f32>) -> Result<Vec<i16>> {
    x.resize(x.len() + PCM_PADDING, 0.);
    x.rotate_right(1800);
    let mut peak = 0f32;
    let (mut a, mut b, mut c, mut d) = (0., 0., 0., 0.);
    let mut sums = Vec::new();
    for block in x.chunks(2400) {
        let mut sum = 0.;
        for &v in block {
            peak = peak.max(v.abs());
            let v = v as f64;
            let y = 1.4882072262438641 * v + a;
            a = -2.2484806333108724 * v + 1.3917702523418953 * y + b;
            b = 0.9061921336117813 * v - 0.5376889788866684 * y;
            let z = 0.9901252808218954 * y;
            let w = z + c;
            c = -2. * z + 1.9802015643872017 * w + d;
            d = z - 0.9802995589003801 * w;
            sum += w * w;
        }
        sums.push(sum);
    }
    ensure!(
        peak > 0. && sums.iter().all(|s| s.is_finite()),
        "Ungültiges Audio"
    );
    let count = ((x.len() as f64 / 2400.).round_ties_even() as usize)
        .saturating_sub(3)
        .max(1);
    sums.resize(count + 3, 0.);
    let energy: Vec<f64> = sums
        .windows(4)
        .map(|s| s.iter().sum::<f64>() / 9600.)
        .filter(|&v| v > 10f64.powf(-6.9309))
        .collect();
    ensure!(!energy.is_empty(), "Kein Sprachsignal");
    let gate = energy.iter().sum::<f64>() * 0.1 / energy.len() as f64;
    let (sum, n) = energy
        .iter()
        .filter(|&&e| e > gate)
        .fold((0., 0.), |(s, n), v| (s + v, n + 1.));
    let gain = ((10f64.powf(-2.0309) * n / sum).sqrt() as f32).min(0.89 / peak);
    Ok(x.into_iter()
        .map(|v| (v * gain * 32767.).round_ties_even() as i16)
        .collect())
}
#[cfg(test)]
pub fn vector(key: &str) -> Vec<f32> {
    std::fs::read(format!("target/vectors/{key}"))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f32::from_le_bytes(*p))
        .collect()
}
#[cfg(test)]
pub fn compare(key: &str, x: &[f32], limit: f64) {
    let y = vector(key);
    assert_eq!(x.len(), y.len());
    let power = |a: f32| (a as f64).powi(2);
    let snr = 10.
        * (y.iter().map(|&a| power(a)).sum::<f64>()
            / x.iter().zip(y).map(|(a, b)| power(a - b)).sum::<f64>())
        .log10();
    eprintln!("{key} {snr:.2} dB");
    assert!(snr > limit);
}
#[test]
#[ignore = "tools/export.py"]
fn spectrum() {
    let synth = Synth::new();
    let f = vector("f0");
    let o = vector("kopf.out");
    let b = vector("kopf.out_b");
    let start = std::time::Instant::now();
    let x = synth.render(&f, &o, &b, 19, false);
    eprintln!("{} s in {:?}", x.len() as f32 / 24000., start.elapsed());
    compare("audio", &x, 60.);
    pcm(x).unwrap();
}

#[test]
fn output_limits() {
    assert!(pcm(Vec::new()).is_err());
    assert!(pcm(vec![0.; 24000]).is_err());
    assert!(pcm(vec![f32::NAN; 24000]).is_err());
    let mut x = vec![0.; 24000];
    x[12000] = 1.;
    let samples = pcm(x).unwrap();
    assert_eq!(samples.len(), 24000 + 1800 + 3900);
    assert_eq!(samples[12000 + 1800], (0.89_f32 * 32767.).round() as i16);
}

#[test]
fn cached_spectra_match_uncached_audio() {
    let plain = Synth::new();
    let mut cached = Synth::new();
    cached.enable_noise_cache();
    for (frames, seed) in [
        (12, 19),
        (9, 19),
        (12, 20),
        (320, 20),
        (321, 20),
        (320, 20),
        (700, 19),
        (321, 19),
        (320, 19),
        (8, 21),
        (12, 19),
    ] {
        let f: Vec<_> = (0..frames)
            .map(|i| if i % 5 == 0 { 180. } else { 0. })
            .collect();
        let o = vec![0.1; frames * 2 * 641];
        let b = vec![0.2; frames * 4 * 24];
        let expected = plain.render(&f, &o, &b, seed, false);
        let got = cached.render(&f, &o, &b, seed, true);
        assert_eq!(got.len(), expected.len());
        assert!(
            got.iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{frames} frames, seed {seed}"
        );
    }
    assert!(cached.main.cache[0][2].get().is_some());
    assert!(cached.burst.cache[1][1].get().is_some());
}

#[test]
fn excitation_accuracy() {
    // Include integer cycles and their immediate neighbourhood, plus both
    // endpoints of the reduced phase and the highest supported harmonic.
    let mut phase = std::array::from_fn(|i| PI * (i as f32 / 299. - 0.5));
    phase[149..152].copy_from_slice(&[-1e-8, 0., 1e-8]);
    for k in 1..=64 {
        let k = k as f32;
        let mut channels = [[1.; 300]; 6];
        excite(channels.each_mut(), &phase, k);
        for (i, &a) in phase.iter().enumerate() {
            let (s, c) = (2. * a).sin_cos();
            let harmonic = if a == 0. {
                0.
            } else {
                (k * a).sin() * ((k + 1.) * a).sin() / a.sin() * 0.1
            };
            for (channel, expected) in
                channels[1..]
                    .iter()
                    .zip([c, s, c * c - s * s, 2. * s * c, harmonic])
            {
                assert!(
                    (channel[i] - expected).abs() < 3e-6,
                    "phase {a}, k {k}, got {} expected {expected}",
                    channel[i]
                );
            }
        }
    }
}

#[test]
fn window_divisors_match_overlap_add() {
    for window in [Window::new(600, 150, 80), Window::new(150, 75, 24)] {
        for frames in [1, 2, 9] {
            let len = frames * 300;
            let mut weights = vec![0.; len];
            for center in (0..=len).step_by(window.hop) {
                for (i, &w) in window.win.iter().enumerate() {
                    if let Some(weight) = weights.get_mut((center + i).wrapping_sub(window.n / 2)) {
                        *weight += w * w;
                    }
                }
            }
            for (i, w) in weights.into_iter().enumerate() {
                let table = if i < window.hop {
                    0
                } else if i >= len - window.hop {
                    2
                } else {
                    1
                };
                assert_eq!(window.divisors[table][i % window.hop], w * window.n as f32);
            }
        }
    }
}
