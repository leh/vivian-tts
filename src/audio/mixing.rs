use super::{Mix, C};
use std::arch::aarch64::*;

// Four adjacent FFT bins interpolate between pairs drawn from at most
// eight mel coefficients. Store their byte offsets once per window.
pub(super) struct Group {
    start: usize,
    mask: [u8; 16],
    t: [f32; 4],
}

impl Group {
    pub(super) fn build(map: &[(usize, f32)], bands: usize) -> Vec<Self> {
        map.as_chunks::<4>()
            .0
            .iter()
            .map(|bins| {
                let start = bins[0].0.min(bands - 8);
                assert!(bins.iter().all(|&(j, _)| (start..start + 7).contains(&j)));
                let mask = std::array::from_fn(|b| (4 * (bins[b / 4].0 - start) + b % 4) as u8);
                Self {
                    start,
                    mask,
                    t: bins.map(|(_, t)| t),
                }
            })
            .collect()
    }

    #[inline(always)]
    fn get(&self, row: &[f32]) -> float32x4_t {
        let src = &row[self.start..self.start + 8];
        // SAFETY: eight contiguous coefficients occupy two NEON registers.
        // Each byte mask selects four floats and the adjacent four endpoints.
        unsafe {
            let table = vld1q_u8_x2(src.as_ptr().cast());
            let mask = vld1q_u8(self.mask.as_ptr());
            let a = vreinterpretq_f32_u8(vqtbl2q_u8(table, mask));
            let b = vreinterpretq_f32_u8(vqtbl2q_u8(table, vaddq_u8(mask, vdupq_n_u8(4))));
            let t = vld1q_f32(self.t.as_ptr());
            vaddq_f32(vmulq_f32(a, vsubq_f32(vdupq_n_f32(1.), t)), vmulq_f32(b, t))
        }
    }
}

pub(super) fn interpolate(dst: &mut [f32], row: &[f32], groups: &[Group]) -> usize {
    let chunks = dst.as_chunks_mut::<4>().0;
    assert_eq!(groups.len(), chunks.len());
    for (out, g) in chunks.iter_mut().zip(groups) {
        // SAFETY: out holds exactly four floats.
        unsafe { vst1q_f32(out.as_mut_ptr(), g.get(row)) }
    }
    chunks.len() * 4
}

impl Mix<'_> {
    pub(super) fn groups(&self, base: &mut [C]) -> (usize, C) {
        let mut rot = C::new(1., 0.);
        let blocks = base.as_chunks_mut::<4>().0;
        for (i, dst) in blocks.iter_mut().enumerate() {
            let group = &self.window.groups[i];
            let signals = |k: usize| &self.extra[k].as_chunks::<4>().0[i];
            // Keep the sequential phase recurrence, including its rounding.
            let phase: [C; 4] = std::array::from_fn(|_| {
                let r = rot;
                rot *= self.turn;
                r
            });
            // SAFETY: NEON is enabled. Complex32 is repr(C) with two f32s.
            // Each interleaved access covers exactly four complex samples.
            unsafe {
                let load = |z: &[C; 4]| vld2q_f32(z.as_ptr().cast());
                let g = |k: usize| group.get(&self.row[k * 80..]);
                let u = g(1);
                let v = g(2);
                let norm = vsqrtq_f32(vaddq_f32(vmulq_f32(u, u), vmulq_f32(v, v)));
                let d = vmaxnmq_f32(norm, vdupq_n_f32(1e-4));
                let unit = float32x4x2_t(vdivq_f32(u, d), vdivq_f32(v, d));
                let mut y = load(dst);
                for k in 0..4 {
                    let z = load(signals(k));
                    let gain = g(4 + k);
                    y.0 = vaddq_f32(y.0, vmulq_f32(z.0, gain));
                    y.1 = vaddq_f32(y.1, vmulq_f32(z.1, gain));
                }
                let mul = |a: float32x4x2_t, b: float32x4x2_t| {
                    float32x4x2_t(
                        vsubq_f32(vmulq_f32(a.0, b.0), vmulq_f32(a.1, b.1)),
                        vaddq_f32(vmulq_f32(a.0, b.1), vmulq_f32(a.1, b.0)),
                    )
                };
                let scale = |z: float32x4x2_t, gains: &[f32]| {
                    let gain = vld1q_f32(gains.as_chunks::<4>().0[i].as_ptr());
                    float32x4x2_t(vmulq_f32(z.0, gain), vmulq_f32(z.1, gain))
                };
                let noise = scale(y, self.noise_gain);
                let harmonic = scale(load(signals(4)), self.harmonic_gain);
                let h = mul(mul(harmonic, unit), load(&phase));
                let result = float32x4x2_t(vaddq_f32(noise.0, h.0), vaddq_f32(noise.1, h.1));
                vst2q_f32(dst.as_mut_ptr().cast(), result);
            }
        }
        (blocks.len() * 4, rot)
    }
}

#[test]
fn interpolation_matches_scalar_bands() {
    for window in [
        super::Window::new(600, 150, 80),
        super::Window::new(150, 75, 24),
    ] {
        let row: Vec<_> = (0..if window.n == 600 { 80 } else { 24 })
            .map(|j| (j as f32 * 0.79).sin())
            .collect();
        let mut dst = vec![f32::NAN; window.map.len()];
        let end = interpolate(&mut dst, &row, &window.groups);
        assert_eq!(end, window.map.len() / 4 * 4);
        for (i, &(j, t)) in window.map[..end].iter().enumerate() {
            let expected = row[j] * (1. - t) + row[j + 1] * t;
            assert_eq!(dst[i].to_bits(), expected.to_bits(), "bin {i}");
        }
        assert!(dst[end..].iter().all(|v| v.is_nan()));
    }
}

#[test]
fn voiced_mix_matches_scalar_including_last_bin() {
    let window = super::Window::new(600, 150, 80);
    let len = window.map.len();
    let signal = |channel: usize| {
        (0..len)
            .map(|i| C::from_polar(1. + channel as f32, (i + channel) as f32 * 0.13))
            .collect::<Vec<_>>()
    };
    let extra: Vec<_> = (1..=5).map(signal).collect();
    let noise: Vec<_> = (0..len).map(|i| 0.2 + i as f32 * 0.003).collect();
    let harmonic: Vec<_> = noise.iter().copied().rev().collect();
    for scale in [0., 1e-6, 1e-4, 1.] {
        let row: Vec<_> = (0..641).map(|j| (j as f32 * 0.17).cos() * scale).collect();
        for angle in [0., -0.75, 1.91] {
            let mix = Mix {
                window: &window,
                row: &row,
                extra: &extra,
                noise_gain: &noise,
                harmonic_gain: &harmonic,
                turn: C::from_polar(1., angle),
            };
            let mut reference = signal(0);
            let mut actual = reference.clone();
            mix.scalar(&mut reference, 0, C::new(1., 0.));
            mix.apply(&mut actual);
            for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                assert_eq!(
                    (a.re.to_bits(), a.im.to_bits()),
                    (b.re.to_bits(), b.im.to_bits()),
                    "bin {i}, scale {scale}, angle {angle}"
                );
            }
        }
    }
}
