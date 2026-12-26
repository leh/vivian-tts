//! Standalone ARMv6 experiment. Compare production kernels on captured inputs.
#[path = "../src/packed.rs"]
mod packed;

use std::hint::black_box;
use std::time::Instant;

#[path = "../src/smlad.rs"]
mod smlad;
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
        let w = smlad::Projection::new(raw, scales.to_vec(), k);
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
        let mut batched = || w.project(black_box(x), stride, black_box(&mut blocked), bias);
        let mut dsp = || w.batched::<1>(black_box(x), stride, black_box(&mut actual), bias);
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
