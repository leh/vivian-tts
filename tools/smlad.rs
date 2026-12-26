//! Standalone ARMv6 experiment. No change to production synthesis.
#[path = "../src/packed.rs"]
mod packed;

use std::hint::black_box;
use std::time::Instant;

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

fn project<const PAIRS: usize>(
    x: &[f32],
    stride: usize,
    w: &[[u32; 2]],
    scales: &[f32],
    bias: &[f32],
    y: &mut [f32],
) {
    let n = bias.len();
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
                for (p, s) in p.iter_mut().zip(input.chunks_exact(2)) {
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

fn timed(mut f: impl FnMut()) -> f64 {
    let start = Instant::now();
    f();
    start.elapsed().as_secs_f64() * 1000.
}
fn main() {
    for name in std::env::args().skip(1) {
        let bytes = std::fs::read(&name).unwrap();
        let [m, k, n, stride] = std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize
        });
        assert!(m > 0 && k > 0 && n > 0 && k % 2 == 0 && n % 2 == 0);
        let (raw, rest) = bytes[16..].split_at(n * k);
        let values: Vec<_> = rest
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes(p.try_into().unwrap()))
            .collect();
        let (scales, rest) = values.split_at(n);
        let (bias, x) = rest.split_at(n);
        assert_eq!(x.len(), (m - 1) * stride + k);
        let w = weights(raw, k);
        let mut float: Vec<_> = raw
            .iter()
            .enumerate()
            .map(|(i, &v)| v as i8 as f32 * scales[i / k])
            .collect();
        packed::pack(&mut float, k);
        let mut reference = vec![0.; n * m];
        let mut actual = reference.clone();
        let mut fp = || {
            packed::project(
                black_box(x),
                stride,
                &float,
                black_box(&mut reference),
                bias,
            )
        };
        let mut blocked = actual.clone();
        let mut batched = || {
            project::<4>(
                black_box(x),
                stride,
                &w,
                scales,
                bias,
                black_box(&mut blocked),
            )
        };
        let mut dsp = || {
            project::<1>(
                black_box(x),
                stride,
                &w,
                scales,
                bias,
                black_box(&mut actual),
            )
        };
        fp();
        dsp();
        batched();
        let mut times = Vec::new();
        let mut f = Vec::new();
        let mut d = Vec::new();
        for i in 0..7 {
            if i % 2 == 0 {
                f.push(timed(&mut fp));
                d.push(timed(&mut dsp));
                times.push(timed(&mut batched));
            } else {
                times.push(timed(&mut batched));
                d.push(timed(&mut dsp));
                f.push(timed(&mut fp));
            }
        }
        f.sort_by(f64::total_cmp);
        d.sort_by(f64::total_cmp);
        times.sort_by(f64::total_cmp);
        assert_eq!(blocked, actual);
        let mut signal = 0.;
        let mut error = 0.;
        for (&a, b) in reference.iter().zip(actual) {
            signal += (a as f64).powi(2);
            error += ((a - b) as f64).powi(2);
        }
        let snr = 10. * (signal / error).log10();
        println!(
            "{name} {m}x{k}x{n} FP32 {:.2} ms SMLAD {:.2} ms {:.3}x projection SNR {:.2} dB",
            f[3],
            d[3],
            f[3] / d[3],
            snr
        );
        println!("8 frames {:.2} ms {:.3}x", times[3], f[3] / times[3]);
        assert!(snr > 60.);
    }
}
