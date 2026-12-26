//! Packed projections for AArch64 NEON and 32-bit ARM hard-float.
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
const TILE: usize = 8;
#[cfg(target_arch = "arm")]
const TILE: usize = 4;

pub fn pack(weights: &mut Vec<f32>, k: usize) {
    // The final spectral projection has 1282 outputs. Pad only its
    // stored weights, keeping the model and output dimensions intact.
    weights.resize(weights.len().next_multiple_of(k * TILE), 0.);
    let mut tile = vec![0.; k * TILE];
    for block in weights.chunks_exact_mut(k * TILE) {
        for (i, dst) in tile.as_chunks_mut::<TILE>().0.iter_mut().enumerate() {
            for j in 0..TILE {
                dst[j] = block[j * k + i];
            }
        }
        block.copy_from_slice(&tile);
    }
}

pub fn project(x: &[f32], stride: usize, weights: &[f32], y: &mut [f32], bias: &[f32]) {
    let n = bias.len();
    let padded = n.next_multiple_of(TILE);
    let k = weights.len() / padded;
    assert_eq!(weights.len(), padded * k);
    assert!(y.len().is_multiple_of(n));
    let mut panel = vec![[0.; TILE]; k];
    for (t, out) in y.chunks_mut(TILE * n).enumerate() {
        let rows = out.len() / n;
        let start = t * TILE * stride;
        let x = &x[start..start + (rows - 1) * stride + k];
        let inputs: [&[f32]; TILE] = std::array::from_fn(|j| {
            let start = j.min(rows - 1) * stride;
            &x[start..start + k]
        });
        for (i, col) in panel.iter_mut().enumerate() {
            for j in 0..TILE {
                col[j] = inputs[j][i];
            }
        }
        for (c, block) in weights.as_chunks::<TILE>().0.chunks_exact(k).enumerate() {
            let mut tile = [[0.; TILE]; TILE];
            // Match matrixmultiply 0.3.11's reduction boundaries exactly.
            for (a, b) in panel.chunks(256).zip(block.chunks(256)) {
                outer(a, b, &mut tile);
            }
            let start = c * TILE;
            let end = (start + TILE).min(n);
            let bias = &bias[start..end];
            for (dst, row) in out.chunks_exact_mut(n).zip(tile) {
                let dst = &mut dst[start..end];
                for j in 0..bias.len() {
                    dst[j] = row[j] + bias[j];
                }
            }
        }
    }
}

// The generic 8×4 kernel needs 32 accumulators, leaving no VFPv2
// registers for its inputs. Keep the 4×4 partial sums in registers.
#[cfg(target_arch = "arm")]
#[inline(never)]
fn outer(a: &[[f32; 4]], b: &[[f32; 4]], tile: &mut [[f32; 4]; 4]) {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return;
    }
    let mut sums = [[0.; 4]; 4];
    // SAFETY: Each iteration reads one four-float row per slice. Both
    // have count rows. The only writes cover the 16 local accumulators.
    unsafe {
        std::arch::asm!(
            "vldmia {out}, {{s0-s15}}",
            "2:",
            "pld [{w}, #96]",
            "pld [{x}, #96]",
            "vldmia {x}!, {{s16-s19}}",
            "vldmia {w}!, {{s20-s23}}",
            "subs {count}, {count}, #1",
            "vmla.f32 s0, s16, s20",
            "vmla.f32 s1, s16, s21",
            "vmla.f32 s2, s16, s22",
            "vmla.f32 s3, s16, s23",
            "vmla.f32 s4, s17, s20",
            "vmla.f32 s5, s17, s21",
            "vmla.f32 s6, s17, s22",
            "vmla.f32 s7, s17, s23",
            "vmla.f32 s8, s18, s20",
            "vmla.f32 s9, s18, s21",
            "vmla.f32 s10, s18, s22",
            "vmla.f32 s11, s18, s23",
            "vmla.f32 s12, s19, s20",
            "vmla.f32 s13, s19, s21",
            "vmla.f32 s14, s19, s22",
            "vmla.f32 s15, s19, s23",
            "bne 2b",
            "vstmia {out}, {{s0-s15}}",
            out = in(reg) sums.as_mut_ptr(),
            x = inout(reg) a.as_ptr() => _,
            w = inout(reg) b.as_ptr() => _,
            count = inout(reg) a.len() => _,
            out("d0") _, out("d1") _, out("d2") _, out("d3") _,
            out("d4") _, out("d5") _, out("d6") _, out("d7") _,
            out("d8") _, out("d9") _, out("d10") _, out("d11") _,
            options(nostack)
        );
    }
    for (dst, value) in tile.as_flattened_mut().iter_mut().zip(sums.as_flattened()) {
        *dst += value;
    }
}

#[cfg(target_arch = "aarch64")]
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
        let n = if k == 246 { 18 } else { 16 };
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
