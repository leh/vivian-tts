//! ARMv6 dual signed halfword multiply-accumulate, with one scale per input window.
fn pair(x: i16, y: i16) -> u32 {
    x as u16 as u32 | ((y as u32) << 16)
}

fn weights(w: &[u8], k: usize) -> Vec<[u32; 2]> {
    let mut result = Vec::with_capacity(w.len() / 4);
    for row in w.chunks_exact(k) {
        let l1: u64 = row.iter().map(|&v| (v as i8).unsigned_abs() as u64).sum();
        assert!(l1 * 32768 <= i32::MAX as u64);
    }
    for rows in w.chunks_exact(2 * k) {
        for j in (0..k).step_by(2) {
            let at = |i: usize| pair(rows[i] as i8 as i16, rows[i + 1] as i8 as i16);
            result.push([at(j), at(j + k)]);
        }
    }
    result
}

#[inline(never)]
fn dot(a: &[[u32; 2]], b: &[[u32; 2]]) -> [i32; 4] {
    assert_eq!(a.len(), b.len());
    assert!(!a.is_empty());
    let (mut aa, mut ab, mut ba, mut bb) = (0i32, 0i32, 0i32, 0i32);
    // SAFETY: Each step reads two words from each aligned slice.
    // PLD is a non-faulting hint. Row L1 checks bound every partial sum.
    unsafe {
        std::arch::asm!(
            "2:",
            "pld [{a}, #96]",
            "pld [{b}, #96]",
            "ldmia {a}!, {{r0,r1}}",
            "ldmia {b}!, {{r2,r3}}",
            "subs {n}, {n}, #1",
            "smlad {aa}, r0, r2, {aa}",
            "smlad {ba}, r1, r2, {ba}",
            "smlad {ab}, r0, r3, {ab}",
            "smlad {bb}, r1, r3, {bb}",
            "bne 2b",
            a=inout(reg) a.as_ptr()=>_, b=inout(reg) b.as_ptr()=>_,
            n=inout(reg) a.len()=>_,
            aa=inout(reg) aa, ab=inout(reg) ab, ba=inout(reg) ba, bb=inout(reg) bb,
            out("r0") _,out("r1") _,out("r2") _,out("r3") _,
            options(nostack,readonly)
        );
    }
    [aa, ab, ba, bb]
}

pub struct Projection {
    w: Vec<[u32; 2]>,
    scales: Vec<f32>,
}
impl Projection {
    pub fn new(raw: &[u8], scales: Vec<f32>, k: usize) -> Self {
        assert!(k > 0 && k.is_multiple_of(2));
        assert!(!scales.is_empty() && scales.len().is_multiple_of(2));
        assert_eq!(raw.len(), k * scales.len());
        Self {
            w: weights(raw, k),
            scales,
        }
    }
    pub fn project(&self, x: &[f32], stride: usize, y: &mut [f32], bias: &[f32]) {
        self.batched::<4>(x, stride, y, bias)
    }
    pub fn batched<const PAIRS: usize>(
        &self,
        x: &[f32],
        stride: usize,
        y: &mut [f32],
        bias: &[f32],
    ) {
        let Self { w, scales } = self;
        let n = bias.len();
        assert_eq!(n, scales.len());
        assert!(y.len().is_multiple_of(n));
        let k = w.len() * 4 / n;
        let mut panel = vec![[0u32; 2]; PAIRS * k / 2];
        let mut factors = [[0.; 2]; PAIRS];
        for (t, batch) in y.chunks_mut(2 * PAIRS * n).enumerate() {
            let pairs = (batch.len() / n).div_ceil(2);
            for (u, (p, f)) in panel
                .chunks_exact_mut(k / 2)
                .zip(&mut factors)
                .take(pairs)
                .enumerate()
            {
                for (i, factor) in f.iter_mut().enumerate() {
                    let start = (t * 2 * PAIRS + (u * 2 + i).min(batch.len() / n - 1)) * stride;
                    let input = &x[start..start + k];
                    let peak = input.iter().fold(0f32, |m, v| m.max(v.abs()));
                    *factor = peak / 32767.;
                    let gain = if peak == 0. { 0. } else { 32767. / peak };
                    // Round to the nearest integer using the unit spacing around 1.5 * 2^23.
                    let q = |a: f32| (a * gain + 12582912.).to_bits() as i16;
                    for (p, s) in p.iter_mut().zip(input.as_chunks::<2>().0) {
                        p[i] = pair(q(s[0]), q(s[1]));
                    }
                }
            }
            for (c, b) in w.chunks_exact(k / 2).enumerate() {
                for ((rows, p), f) in batch
                    .chunks_mut(2 * n)
                    .zip(panel.chunks_exact(k / 2))
                    .zip(&factors)
                {
                    let acc = dot(p, b);
                    for (i, row) in rows.chunks_exact_mut(n).enumerate() {
                        for j in 0..2 {
                            let col = 2 * c + j;
                            row[col] = acc[2 * i + j] as f32 * f[i] * scales[col] + bias[col];
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn overlapping_windows_match_scalar_quantization() {
    let weights = [127i8, -128, 3, 7, -1, 2, -18, 21, 0, 9, 48, 127];
    let scales = [0.5, 0.125];
    let bias = [0.25, -0.75];
    let projection = Projection::new(&weights.map(|v| v as u8), scales.to_vec(), 6);
    let x = [
        0., 0., 0., 0., 0., 0., 1., -1., 2., -3., 0.1, 0.12, 8., -2., 1., 0., 2., 0., -2., 0., 3.,
        5., 1., -4., 6., -7.,
    ];
    let mut y = [0.; 22];
    projection.project(&x, 2, &mut y, &bias);
    for (input, output) in x.windows(6).step_by(2).zip(y.as_chunks::<2>().0) {
        let peak = input.iter().fold(0f32, |p, v| p.max(v.abs()));
        let gain = if peak == 0. { 0. } else { 32767. / peak };
        for (c, w) in weights.as_chunks::<6>().0.iter().enumerate() {
            let acc: i32 = input
                .iter()
                .zip(w)
                .map(|(v, a)| (v * gain).round_ties_even() as i32 * i32::from(*a))
                .sum();
            assert_eq!(
                output[c],
                acc as f32 * (peak / 32767.) * scales[c] + bias[c]
            );
        }
    }
}

#[test]
#[should_panic(expected = "l1")]
fn rejects_possible_accumulator_overflow() {
    Projection::new(&[128; 1024], vec![1.; 2], 512);
}
