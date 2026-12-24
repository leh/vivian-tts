//! Two signed byte products per activation keep the audio head close to FP32.
//! Pitch-sensitive decoder convolutions use three signed bytes per activation.
//! Weights use the model's original signed bytes and per-output scales.
use std::arch::aarch64::*;

pub struct Projection {
    weights: Vec<[i8; 32]>,
    scales: Vec<f32>,
    width: usize,
    precise: bool,
}

impl Projection {
    pub fn new(bytes: &[u8], scales: Vec<f32>, width: usize, precise: bool) -> Self {
        assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
        assert!(width.is_multiple_of(4) && (4..=896).contains(&width));
        assert_eq!(bytes.len(), width * scales.len());
        // Each SDOT lane consumes four consecutive signed bytes. Pad only
        // the final output tile, e.g. for the 1,282-channel projection.
        let mut weights = vec![[0; 32]; scales.len().div_ceil(8) * (width / 4)];
        for (i, row) in bytes.chunks_exact(width).enumerate() {
            let start = (i / 8) * (width / 4);
            let col = i % 8 * 4;
            for (dst, chunk) in weights[start..].iter_mut().zip(row.as_chunks::<4>().0) {
                dst[col..col + 4].copy_from_slice(&chunk.map(|v| v as i8));
            }
        }
        Self {
            weights,
            scales,
            width,
            precise,
        }
    }

    pub fn project(&self, x: &[f32], stride: usize, y: &mut [f32], bias: &[f32]) {
        assert_eq!(bias.len(), self.scales.len());
        assert!(y.len().is_multiple_of(bias.len()));
        // SAFETY: the only constructor checked dotprod at runtime.
        unsafe {
            if self.precise {
                self.run::<true>(x, stride, y, bias)
            } else {
                self.run::<false>(x, stride, y, bias)
            }
        }
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn run<const PRECISE: bool>(
        &self,
        x: &[f32],
        stride: usize,
        y: &mut [f32],
        bias: &[f32],
    ) {
        let n = bias.len();
        let k = self.width / 4;
        let mut panels = vec![[0i8; 32]; if PRECISE { 3 * k } else { 2 * k }];
        for (t, out) in y.chunks_mut(8 * n).enumerate() {
            let mut sx = [0.; 8];
            let (high, rest) = panels.split_at_mut(k);
            let (low, extra) = rest.split_at_mut(k);
            for (i, scale) in sx.iter_mut().take(out.len() / n).enumerate() {
                let begin = (t * 8 + i) * stride;
                let row = &x[begin..begin + self.width];
                *scale = encode::<PRECISE>(row, i, high, low, extra);
            }
            for (j, w) in self.weights.chunks_exact(k).enumerate() {
                let a = dot(high, w);
                let b = dot(low, w);
                let residual = if PRECISE { dot(extra, w) } else { [[0; 8]; 8] };
                let start = j * 8;
                let write = |dst: &mut [f32], i: usize, count: usize| {
                    for l in 0..count {
                        let c = start + l;
                        let mut sum = a[i][l] as f32
                            + b[i][l] as f32 * (if PRECISE { 1. / 256. } else { 1. / 254. });
                        if PRECISE {
                            sum += residual[i][l] as f32 * (1. / 65536.);
                        }
                        dst[c] = sum * sx[i] * self.scales[c] + bias[c];
                    }
                };
                if start + 8 <= n {
                    for (i, dst) in out.chunks_exact_mut(n).enumerate() {
                        write(dst, i, 8)
                    }
                } else {
                    for (i, dst) in out.chunks_exact_mut(n).enumerate() {
                        write(dst, i, n - start)
                    }
                }
            }
        }
    }
}

// One scale per frame keeps overlapping workers independent of tile boundaries.
fn encode<const PRECISE: bool>(
    row: &[f32],
    i: usize,
    high: &mut [[i8; 32]],
    low: &mut [[i8; 32]],
    extra: &mut [[i8; 32]],
) -> f32 {
    let groups = row.as_chunks::<4>().0;
    // SAFETY: this module requires NEON. Loads read exactly four floats.
    unsafe {
        let mut max = vdupq_n_f32(0.);
        for g in groups {
            max = vmaxq_f32(max, vabsq_f32(vld1q_f32(g.as_ptr())));
        }
        let peak = vmaxvq_f32(max).max(1e-20);
        for (idx, ((h, l), g)) in high.iter_mut().zip(low).zip(groups).enumerate() {
            let (q, r, e) = if PRECISE {
                // Three signed base-256 digits. Rounding each right shift
                // leaves the low byte in [-128, 127] after sign extension.
                let e = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(g.as_ptr()), (127. * 65536.) / peak));
                let r = vrshrq_n_s32::<8>(e);
                (vrshrq_n_s32::<8>(r), r, e)
            } else {
                let v = vmulq_n_f32(vld1q_f32(g.as_ptr()), 127. / peak);
                let q = vcvtnq_s32_f32(v);
                // The residual lies in [-0.5, 0.5], so scaling by 254 uses
                // the same signed range as the first pass.
                let d = vmulq_n_f32(vsubq_f32(v, vcvtq_f32_s32(q)), 254.);
                let r = vcvtnq_s32_f32(d);
                (q, r, vdupq_n_s32(0))
            };
            let narrow = |q| {
                let shorts = vcombine_s16(vmovn_s32(q), vdup_n_s16(0));
                vget_lane_s32::<0>(vreinterpret_s32_s8(vmovn_s16(shorts)))
                    .to_ne_bytes()
                    .map(|x| x as i8)
            };
            h[4 * i..4 * i + 4].copy_from_slice(&narrow(q));
            l[4 * i..4 * i + 4].copy_from_slice(&narrow(r));
            if PRECISE {
                extra[idx][4 * i..4 * i + 4].copy_from_slice(&narrow(e));
            }
        }
        peak / 127.
    }
}

#[target_feature(enable = "dotprod")]
fn dot(inputs: &[[i8; 32]], weights: &[[i8; 32]]) -> [[i32; 8]; 8] {
    // SAFETY: both 16-byte halves of each 32-byte block are present.
    // The accumulator is bounded by 896 * 128 * 128, well inside i32.
    unsafe {
        let mut lo = [vdupq_n_s32(0); 8];
        let mut hi = lo;
        for (a, b) in inputs.iter().zip(weights) {
            let l = vld1q_s8(b.as_ptr());
            let h = vld1q_s8(b.as_ptr().add(16));
            for offset in [0, 4] {
                let v = vld1q_s8(a.as_ptr().add(4 * offset));
                macro_rules! accum {
                    ($lane:literal) => {{
                        let idx = offset + $lane;
                        lo[idx] = vdotq_laneq_s32::<$lane>(lo[idx], l, v);
                        hi[idx] = vdotq_laneq_s32::<$lane>(hi[idx], h, v);
                    }};
                }
                accum!(0);
                accum!(1);
                accum!(2);
                accum!(3);
            }
        }
        let mut tile = [[0; 8]; 8];
        for i in 0..8 {
            let dst = tile[i].as_mut_ptr();
            vst1q_s32(dst, lo[i]);
            vst1q_s32(dst.add(4), hi[i]);
        }
        tile
    }
}

#[test]
fn matches_scalar_two_pass_including_partial_tiles() {
    if !crate::model::supports_int8() {
        return;
    }
    for (width, stride, n) in [(896, 128, 160), (160, 160, 1282), (480, 480, 160)] {
        let bytes: Vec<_> = (0..n * width).map(|i| (i * 37 + i / 13) as u8).collect();
        let scales: Vec<_> = (0..n).map(|i| (i + 1) as f32 * 0.00001).collect();
        let bias: Vec<_> = (0..n).map(|i| (i as f32).cos()).collect();
        let projection = Projection::new(&bytes, scales.clone(), width, false);
        for m in [1, 7, 8, 9, 17] {
            let mut input: Vec<_> = (0..(m - 1) * stride + width)
                .map(|i| (i as f32 * 0.311).sin())
                .collect();
            input[..width].fill(0.);
            let mut actual = vec![f32::NAN; m * n];
            projection.project(&input, stride, &mut actual, &bias);
            for (i, dst) in actual.chunks_exact(n).enumerate() {
                let row = &input[i * stride..i * stride + width];
                let peak = row.iter().fold(1e-20f32, |a, x| a.max(x.abs()));
                let q: Vec<_> = row
                    .iter()
                    .map(|x| {
                        let v = x * (127. / peak);
                        let h = v.round_ties_even();
                        (h as i32, ((v - h) * 254.).round_ties_even() as i32)
                    })
                    .collect();
                for (j, w) in bytes.chunks_exact(width).enumerate() {
                    let mut high = 0;
                    let mut low = 0;
                    for (&b, &(h, l)) in w.iter().zip(&q) {
                        high += b as i8 as i32 * h;
                        low += b as i8 as i32 * l;
                    }
                    let sum = high as f32 + low as f32 * (1. / 254.);
                    let expected = sum * (peak / 127.) * scales[j] + bias[j];
                    assert_eq!(dst[j], expected, "width={width}, m={m}, i={i}, j={j}");
                }
            }
        }
    }
}

#[test]
fn three_pass_matches_signed_base_256() {
    if !crate::model::supports_int8() {
        return;
    }
    let (width, stride, n) = (560, 112, 112);
    let bytes: Vec<_> = (0..n * width).map(|i| (i * 37 + i / 11) as u8).collect();
    let scales = vec![0.0123; n];
    let bias = vec![0.01; n];
    let proj = Projection::new(&bytes, scales.clone(), width, true);
    let mut x: Vec<_> = (0..width + 8 * stride)
        .map(|i| (i as f32 * 0.075).cos())
        .collect();
    x[..width].fill(0.);
    let mut actual = vec![f32::NAN; 9 * n];
    proj.project(&x, stride, &mut actual, &bias);
    for (row, dst) in x.windows(width).step_by(stride).zip(actual.chunks_exact(n)) {
        let peak = row.iter().fold(1e-20f32, |a, x| a.max(x.abs()));
        let digits: Vec<_> = row
            .iter()
            .map(|x| {
                let value = (x * ((127. * 65536.) / peak)).round_ties_even() as i32;
                let low = value as i8 as i32;
                let rest = (value - low) / 256;
                let mid = rest as i8 as i32;
                [(rest - mid) / 256, mid, low]
            })
            .collect();
        for (j, w) in bytes.chunks_exact(width).enumerate() {
            let mut sum = [0; 3];
            for (&b, d) in w.iter().zip(&digits) {
                for i in 0..3 {
                    sum[i] += b as i8 as i32 * d[i];
                }
            }
            let v = sum[0] as f32 + sum[1] as f32 / 256. + sum[2] as f32 / 65536.;
            assert_eq!(dst[j], v * (peak / 127.) * scales[j] + bias[j]);
        }
    }
}
