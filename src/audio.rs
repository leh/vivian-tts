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

// Split exp(x) into a power of two, a table value and exp(r).
// |r| <= ln(2)/256, so the quadratic remainder is below 4e-9.
#[cfg(any(test, all(target_arch = "arm", target_abi = "eabihf")))]
fn spectral_gains(values: &mut [f32]) {
    static TABLE: OnceLock<[u32; 128]> = OnceLock::new();
    let table =
        TABLE.get_or_init(|| std::array::from_fn(|i| ((i as f64 / 128.).exp2() as f32).to_bits()));
    for v in values {
        let x = v.clamp(-80., 6.);
        // At this offset the low bits encode the rounded integer directly.
        let biased = x * (128. * std::f32::consts::LOG2_E) + 12582912.;
        let bits = biased.to_bits();
        let k = biased - 12582912.;
        let r = (x - k * (0.6933594 / 128.)) + k * (0.00021219444 / 128.);
        let scale = table[(bits & 127) as usize].wrapping_add((bits >> 7) << 23);
        *v = f32::from_bits(scale) * (1. + r * (1. + 0.5 * r));
    }
}

#[test]
fn spectral_gain_accuracy() {
    for i in -810000..=70000 {
        let x = i as f32 / 10000.;
        let mut a = [x];
        spectral_gains(&mut a);
        assert!((a[0] / x.clamp(-80., 6.).exp() - 1.).abs() < 4e-7, "{x}");
    }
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
        let [a, b, c, d, h] = self.extra else {
            unreachable!()
        };
        let row: &[f32; 641] = self.row.try_into().unwrap();
        let [a, b, c, d, h] =
            [a, b, c, d, h].map(|s| -> &[C; 301] { s.as_slice().try_into().unwrap() });
        let noise: &[f32; 301] = self.noise_gain.try_into().unwrap();
        let harmonic: &[f32; 301] = self.harmonic_gain.try_into().unwrap();
        for (i, (&(j, t), y)) in self
            .window
            .map
            .iter()
            .zip(base)
            .take(301)
            .enumerate()
            .skip(start)
        {
            assert!(j < 79);
            let g = |k: usize| {
                let a = j + 80 * k;
                row[a] * (1. - t) + row[a + 1] * t
            };
            let u = C::new(g(1), g(2));
            let norm = u.norm_sqr().sqrt().max(1e-4);
            *y += a[i] * g(4);
            *y += b[i] * g(5);
            *y += c[i] * g(6);
            *y += d[i] * g(7);
            *y = *y * noise[i] + h[i] * harmonic[i] * (u / norm) * rot;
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
            // At 50% overlap, squared sine windows sum to unity.
            .map(|w| if n == 600 && hop == 300 { w.sqrt() } else { w })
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

    fn region<const BURST: bool>(
        &self,
        source: &Source,
        out: &mut [f32],
        coef: &[f32],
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
        let mut spec = vec![vec![C::default(); n / 2 + 1]; if BURST { 1 } else { 6 }];
        let len = source.noise.len();
        let f0 = source.f0;
        let end = offset + out.len();
        debug_assert_eq!(BURST, n == 150);
        debug_assert!(offset.is_multiple_of(hop) && out.len().is_multiple_of(hop));
        let mut pending = [0.; 75];
        let bank = if (19..=20).contains(&seed) {
            &cache[seed - 19][..]
        } else {
            &[]
        };
        let stride = if BURST { 24 } else { 641 };
        assert_eq!(coef.len(), stride * (len / hop));

        let mut gains = vec![0.; map.len() * 2];
        // Each worker reads the full signal and adds only frames that touch
        // its samples. Shared boundary frames retain the same addition order.
        let first = (offset + hop).saturating_sub(n / 2) / hop;
        let last = ((end - 1 + n / 2) / hop).min(len / hop);
        let mut excitation = Excitation::new((first * hop).saturating_sub(n / 2) / 300);
        for r in first..=last {
            let center = r * hop;
            let lo = center.saturating_sub(n / 2);
            let hi = len.min(center + n / 2);
            let voiced = !BURST && f0[lo / 300..hi.div_ceil(300)].iter().any(|&v| v > 10.);
            let interior = center >= n / 2 && center + n / 2 <= len;
            // Burst input is reversed. Its offset in the fixed bank counts
            // from the end of this segment. Reflected edges depend on length.
            let index = if BURST { len / hop - r } else { r };
            // Even long segments start with the same four seconds of noise.
            let bank_end = if BURST { len - lo } else { hi };
            let mut slot = if interior && bank_end <= BANK_SAMPLES {
                bank.get(index)
            } else {
                None
            };
            if !BURST {
                excitation.prepare(source, hi);
            }
            for (channel, z) in spec.iter_mut().take(if voiced { 6 } else { 1 }).enumerate() {
                let (x, origin) = if channel == 0 {
                    (source.noise, 0)
                } else {
                    (
                        excitation.channels[channel - 1].as_slice(),
                        excitation.start * 300,
                    )
                };
                // Only the first channel is independent of the pitch contour.
                let entry = slot.take();
                if let Some(saved) = entry.and_then(OnceLock::get) {
                    z.copy_from_slice(saved);
                    continue;
                }
                if interior && BURST {
                    for ((a, b), w) in frame
                        .iter_mut()
                        .zip(x[len - hi..len - lo].iter().rev())
                        .zip(win)
                    {
                        *a = b * w;
                    }
                } else if interior {
                    for ((a, b), w) in frame.iter_mut().zip(&x[lo - origin..hi - origin]).zip(win) {
                        *a = b * w;
                    }
                } else {
                    for i in 0..n {
                        let j = (center + i).abs_diff(n / 2);
                        let j = if j >= len {
                            (2 * len - 2).abs_diff(j)
                        } else {
                            j
                        };
                        frame[i] = x[if BURST { len - 1 - j } else { j - origin }] * win[i];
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
            let freq = f0[(center / 300).min(f0.len() - 1)].max(60.);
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
                #[cfg(all(target_arch = "arm", target_abi = "eabihf"))]
                spectral_gains(dst);
                #[cfg(not(all(target_arch = "arm", target_abi = "eabihf")))]
                for v in dst {
                    *v = crate::model::exp_small(v.min(6.));
                }
            };
            interpolate(noise_gain, if BURST { 0 } else { 3 * 80 });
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
            if BURST {
                // A 150-sample burst window covers exactly two hops. Finish
                // the previous hop before retaining the second half of this one.
                if r > first {
                    let dst = &mut out[center - offset - 75..center - offset];
                    for i in 0..75 {
                        dst[i] += (pending[i] + frame[i] * win[i]) / divisors[1][i];
                    }
                }
                for i in 0..75 {
                    pending[i] = frame[75 + i] * win[75 + i];
                }
                continue;
            }
            let left = lo.max(offset);
            let right = hi.min(end);
            let start = left + n / 2 - center;
            let dst = &mut out[left - offset..right - offset];
            for ((y, x), w) in dst.iter_mut().zip(&frame[start..]).zip(&win[start..]) {
                *y += x * w;
            }
        }
        if BURST {
            return;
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

// Both call sites stay within ±33 turns. At 1.5 * 2^23 the spacing
// is one, so two VFP instructions replace a call to rintf on ARMv6.
#[inline(always)]
fn nearest_turn(x: f32) -> f32 {
    if cfg!(all(target_arch = "arm", target_abi = "eabihf")) {
        (x + 12582912.) - 12582912.
    } else {
        x.round_ties_even()
    }
}

#[test]
fn phase_rounding_matches_ties_even() {
    for i in -34..=34 {
        let half = i as f32 + 0.5;
        for x in [half.next_down(), half, half.next_up()] {
            assert_eq!(nearest_turn(x), x.round_ties_even());
        }
    }
}

// The harmonic multiplier is at most 65. Split pi to keep the residual
// accurate when subtracting up to 33 half-turns.
#[inline(always)]
fn harmonic_sin(x: f32) -> f32 {
    let turns = nearest_turn(x * std::f32::consts::FRAC_1_PI);
    let reduced = (x - turns * 3.140625) - turns * 0.0009676536;
    let sign = (turns as i32 as u32) << 31;
    f32::from_bits(phase_sin(reduced).to_bits() ^ sign)
}

// Keep the phase lookup out of the arithmetic loop to allow SIMD.
crate::simd::kernel! {
    fn excite(input: &[f32;300], channels: [&mut [f32; 300]; 5], phase: &[f32; 300], k: f32) {
        let [cos1, sin1, cos2, sin2, harmonics] = channels;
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

// Keep only the pitch frames needed by the current worker. A 600-sample
// window can touch three frames, so retain the last two when sliding.
const BUFFER_FRAMES: usize = 8;
struct Excitation {
    channels: [[f32; BUFFER_FRAMES * 300]; 5],
    start: usize,
    next: usize,
}

impl Excitation {
    fn new(start: usize) -> Self {
        Self {
            channels: [[0.; BUFFER_FRAMES * 300]; 5],
            start,
            next: start,
        }
    }

    fn prepare(&mut self, source: &Source, hi: usize) {
        // Reflection at the first window can read sample 300.
        let needed = hi.max(301).min(source.noise.len()).div_ceil(300);
        while self.next < needed {
            if self.next - self.start == BUFFER_FRAMES {
                let advance = BUFFER_FRAMES - 2;
                for channel in &mut self.channels {
                    channel.copy_within(advance * 300.., 0);
                }
                self.start += advance;
            }
            let pos = (self.next - self.start) * 300;
            source.excite(
                self.next,
                self.channels
                    .each_mut()
                    .map(|x| x[pos..].first_chunk_mut().unwrap()),
            );
            self.next += 1;
        }
    }
}

struct Source<'a> {
    f0: &'a [f32],
    starts: &'a [f32],
    noise: &'a [f32],
}

impl Source<'_> {
    fn excite(&self, r: usize, mut channels: [&mut [f32; 300]; 5]) {
        let v = self.f0[r];
        if v <= 10. {
            for x in channels {
                x.fill(0.);
            }
            return;
        }
        let k = ((11000. / v).ceil() - 1.).min(64.);
        let mut phase = [0.; 300];
        // A pitch sample lies at the frame centre. Each half interpolates
        // from the same pair of samples, so only the fraction varies.
        for (half, dst) in phase.as_chunks_mut::<150>().0.iter_mut().enumerate() {
            let i = (r + half).saturating_sub(1);
            let start = self.starts[i];
            let step = self.f0.get(i + 1).copied().unwrap_or_default() / 80.;
            let first = r * 300 + half * 150;
            for (offset, angle) in dst.iter_mut().enumerate() {
                let p = ((first + offset) as f32 + 0.5) / 300. - 0.5;
                let cyc = start + (p - i as f32).max(0.) * step;
                *angle = PI * (cyc - nearest_turn(cyc));
            }
        }
        excite(
            self.noise[r * 300..].first_chunk().unwrap(),
            channels.each_mut().map(|x| &mut **x),
            &phase,
            k,
        );
        // At the last voiced frame centre, the next F0 is zero. Holding
        // the harmonic sum there for 150 samples can turn a glottal peak
        // into a 6.25 ms rectangular pulse. Fade only the periodic source
        // over the preceding millisecond, preserving the modulated noise.
        if self.f0.get(r + 1).copied().unwrap_or_default() == 0. {
            let harmonic = &mut channels[4];
            for (i, sample) in harmonic[126..150].iter_mut().enumerate() {
                let t = (23 - i) as f32 / 23.;
                *sample *= t * t * (3. - 2. * t);
            }
            harmonic[150..].fill(0.);
        }
    }
}

#[test]
fn voiced_offset_does_not_hold_a_glottal_peak() {
    // Phase at the end of “wurde” in “Der Filter wurde am Sonntag gewechselt.”
    let mut source = Source {
        f0: &[192.06104, 188.09535, 0.],
        starts: &[0.6586754, 0.009867286, 0.009867286],
        noise: &[1.; 900],
    };
    let mut ending = [[0.; 300]; 5];
    source.excite(1, ending.each_mut());
    assert_eq!(ending[4][149..], [0.; 151]);
    source.f0 = &[192.06104, 188.09535, 188.09535];
    let mut sustained = [[0.; 300]; 5];
    source.excite(1, sustained.each_mut());
    assert_eq!(ending[4][..126], sustained[4][..126]);
    assert!(sustained[4][150..].iter().any(|v| v.abs() > 1.));
    assert!(ending[0][150..].iter().all(|v| v.abs() > 0.9));
}

pub struct Synth {
    main: Window,
    burst: Window,
}
impl Synth {
    pub fn new(main_hop: usize) -> Self {
        Self {
            main: Window::new(600, main_hop, 80),
            burst: Window::new(150, 75, 24),
        }
    }
    pub fn enable_noise_cache(&mut self) {
        self.main.enable_cache();
        self.burst.enable_cache();
    }
    pub fn render(&self, f: &[f32], o: &[f32], b: &[f32], seed: usize, parallel: bool) -> Vec<f32> {
        let n = f.len() * 300;
        let noise = noise(n, seed);
        let mut cycles = 0f64;
        let starts: Vec<_> = f
            .iter()
            .map(|&v| {
                cycles += v as f64 / 80.;
                cycles.fract() as f32
            })
            .collect();
        let source = Source {
            f0: f,
            starts: &starts,
            noise: &noise,
        };
        // The first segment becomes the final PCM buffer after concatenation.
        let mut y = Vec::with_capacity(n + if seed == 19 { PCM_PADDING } else { 0 });
        y.resize(n, 0.);
        let render = |dst: &mut [f32], offset| {
            self.main.region::<false>(&source, dst, o, seed, offset);
            self.burst.region::<true>(&source, dst, b, seed, offset);
        };
        if parallel && n >= 2 * self.main.hop {
            let mid = n / (2 * self.main.hop) * self.main.hop;
            let (left, right) = y.split_at_mut(mid);
            std::thread::scope(|scope| {
                scope.spawn(|| render(right, mid));
                render(left, 0);
            });
        } else {
            render(&mut y, 0);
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
    let synth = Synth::new(150);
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
    for hop in [150, 300] {
        let plain = Synth::new(hop);
        let mut cached = Synth::new(hop);
        cached.enable_noise_cache();
        for (frames, seed) in [
            (1, 19),
            (2, 20),
            (8, 19),
            (9, 19),
            (15, 20),
            (12, 19),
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
                .map(|i| {
                    if frames <= 15 || i % 5 == 0 {
                        150. + (i % 23) as f32
                    } else {
                        0.
                    }
                })
                .collect();
            let o = vec![0.1; frames * (300 / hop) * 641];
            let b: Vec<_> = (0..frames * 4 * 24)
                .map(|i| (i as f32 * 0.11).sin())
                .collect();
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
        let [input, a, b, c, d, e] = &mut channels;
        excite(input, [a, b, c, d, e], &phase, k);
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
    for window in [
        Window::new(600, 300, 80),
        Window::new(600, 150, 80),
        Window::new(150, 75, 24),
    ] {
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
