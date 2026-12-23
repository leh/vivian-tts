//! ARM64 projections with fixed weights packed once at model load time.
use std::arch::aarch64::*;

pub fn pack(weights: &mut [f32], k: usize) {
    let mut tile = vec![0.; k * 8];
    for block in weights.chunks_exact_mut(k * 8) {
        for (i, dst) in tile.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            for j in 0..8 {
                dst[j] = block[j * k + i];
            }
        }
        block.copy_from_slice(&tile);
    }
}

pub fn project(x: &[f32], stride: usize, weights: &[f32], y: &mut [f32], bias: &[f32]) {
    let n = bias.len();
    let k = weights.len() / n;
    assert!(n.is_multiple_of(8) && weights.len() == n * k);
    assert!(y.len().is_multiple_of(n));
    let mut panel = vec![[0.; 8]; k];
    for (t, out) in y.chunks_mut(8 * n).enumerate() {
        let rows = out.len() / n;
        let start = t * 8 * stride;
        let x = &x[start..start + (rows - 1) * stride + k];
        let inputs: [&[f32]; 8] = std::array::from_fn(|j| {
            let start = j.min(rows - 1) * stride;
            &x[start..start + k]
        });
        for (i, col) in panel.iter_mut().enumerate() {
            for j in 0..8 {
                col[j] = inputs[j][i];
            }
        }
        for (c, block) in weights.as_chunks::<8>().0.chunks_exact(k).enumerate() {
            let mut tile = [[0.; 8]; 8];
            // Match matrixmultiply 0.3.11's reduction boundaries exactly.
            for (a, b) in panel.chunks(256).zip(block.chunks(256)) {
                outer(a, b, &mut tile);
            }
            let bias = &bias[c * 8..c * 8 + 8];
            for (dst, row) in out.chunks_exact_mut(n).zip(tile) {
                let dst = &mut dst[c * 8..c * 8 + 8];
                for j in 0..8 {
                    dst[j] = row[j] + bias[j];
                }
            }
        }
    }
}

#[inline(always)]
fn outer(a: &[[f32; 8]], b: &[[f32; 8]], tile: &mut [[f32; 8]; 8]) {
    // SAFETY: NEON is enabled for this module. Each load/store covers
    // either the first or the second four lanes of an eight-element array.
    unsafe {
        let mut lo = [vdupq_n_f32(0.); 8];
        let mut hi = lo;
        for (a, b) in a.iter().zip(b) {
            let l = vld1q_f32(b.as_ptr());
            let h = vld1q_f32(b.as_ptr().add(4));
            for offset in [0, 4] {
                let v = vld1q_f32(a.as_ptr().add(offset));
                lo[offset] = vfmaq_laneq_f32::<0>(lo[offset], l, v);
                hi[offset] = vfmaq_laneq_f32::<0>(hi[offset], h, v);
                lo[offset + 1] = vfmaq_laneq_f32::<1>(lo[offset + 1], l, v);
                hi[offset + 1] = vfmaq_laneq_f32::<1>(hi[offset + 1], h, v);
                lo[offset + 2] = vfmaq_laneq_f32::<2>(lo[offset + 2], l, v);
                hi[offset + 2] = vfmaq_laneq_f32::<2>(hi[offset + 2], h, v);
                lo[offset + 3] = vfmaq_laneq_f32::<3>(lo[offset + 3], l, v);
                hi[offset + 3] = vfmaq_laneq_f32::<3>(hi[offset + 3], h, v);
            }
        }
        for i in 0..8 {
            let p = tile[i].as_mut_ptr();
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), lo[i]));
            vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), hi[i]));
        }
    }
}

#[test]
fn matches_sgemm_with_bias() {
    // Include short and partial panels, overlapping windows, and lengths
    // on either side of the reference kernel's reduction boundary.
    let values = |len| {
        (0..len)
            .map(|i| (i as f32 * 0.123).sin())
            .collect::<Vec<_>>()
    };
    for (k, stride) in [
        (112, 112),
        (246, 82),
        (255, 255),
        (256, 256),
        (257, 257),
        (480, 480),
        (560, 112),
        (896, 128),
    ] {
        let n = 16;
        let bias = values(n);
        let weights = values(n * k);
        let mut packed = weights.clone();
        pack(&mut packed, k);
        for m in [1, 7, 8, 9, 15, 16, 19] {
            let input = values((m - 1) * stride + k);
            let mut reference = vec![0.; m * n];
            // SAFETY: input has m windows of k values, weights has n rows
            // of k values, and reference is a separate m by n allocation.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    1.,
                    input.as_ptr(),
                    stride as isize,
                    1,
                    weights.as_ptr(),
                    1,
                    k as isize,
                    0.,
                    reference.as_mut_ptr(),
                    n as isize,
                    1,
                );
            }
            for (dst, b) in reference.iter_mut().zip(bias.iter().cycle()) {
                *dst += b;
            }
            let mut result = vec![f32::NAN; m * n];
            project(&input, stride, &packed, &mut result, &bias);
            assert_eq!(result, reference, "m={m}, k={k}, stride={stride}");
        }
    }
}
