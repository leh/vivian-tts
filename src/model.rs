use crate::audio::Synth;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use crate::dotprod::Projection;
#[cfg(all(target_arch = "arm", target_abi = "eabihf"))]
use crate::smlad::Projection;
use serde_json::Value;
use std::collections::HashMap;

pub type Features = Vec<[usize; 7]>;
struct Tensor {
    v: Vec<f32>,
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "arm", target_abi = "eabihf")
    ))]
    packed: bool,
    #[cfg(any(
        all(target_arch = "arm", target_abi = "eabihf"),
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    quantized: Option<Projection>,
    width: usize,
    rows: usize,
    k: usize,
}
pub struct Model {
    weights: HashMap<String, Tensor>,
    synth: Synth,
    profile: bool,
    nano: bool,
    #[cfg(test)]
    trace: bool,
}
// SiLU and GELU only need exp within ±80. Reduce the argument to
// ±ln(2)/2 and use a seventh-order Taylor polynomial and an exact power of two.
// This avoids a separate libm call for each channel.
#[inline(always)]
pub(crate) fn exp_small(x: f32) -> f32 {
    let x = x.clamp(-80., 80.);
    let n = (x * std::f32::consts::LOG2_E + 12582912.) - 12582912.;
    let r = (x - n * 0.6933594) + n * 0.00021219444;
    let p = 1.
        + r * (1.
            + r * (0.5
                + r * (1. / 6. + r * (1. / 24. + r * (1. / 120. + r * (1. / 720. + r / 5040.))))));
    p * f32::from_bits((n + 12583039.).to_bits() << 23)
}
crate::simd::kernel! {
    fn apply(x: &mut [f32], gelu: bool) {
        for v in x {
            let a = *v;
            let z = if gelu {
                1.5957692 * a * (1. + 0.044715 * a * a)
            } else {
                a
            };
            *v = a / (1. + exp_small(-z));
        }
    }
}

fn activate(mut x: Vec<f32>, gelu: bool) -> Vec<f32> {
    apply(&mut x, gelu);
    x
}
#[test]
fn activation_accuracy() {
    for i in -80000..=80000 {
        let x = i as f32 / 1000.;
        assert!((exp_small(x) / x.exp() - 1.).abs() < 4e-7, "{x}");
    }
}
// Independent accumulators let the compiler vectorize both reductions.
// Preserve the two-pass variance calculation for nearly constant rows.
#[inline(always)]
fn sum_lanes(row: &[f32], map: impl Fn(f32) -> f32) -> f32 {
    let (blocks, tail) = row.as_chunks::<8>();
    let mut sums = [0.; 8];
    for block in blocks {
        for i in 0..8 {
            sums[i] += map(block[i]);
        }
    }
    sums.iter().sum::<f32>() + tail.iter().copied().map(map).sum::<f32>()
}

crate::simd::kernel! {
    fn normalize_rows(y: &mut [f32], w: &[f32], b: &[f32]) {
        let d = w.len();
        assert_eq!(b.len(), d);
        for row in y.chunks_exact_mut(d) {
            let mean = sum_lanes(row, |v| v) / d as f32;
            let var = sum_lanes(row, |v| (v - mean) * (v - mean)) / d as f32;
            let inv = (var + 1e-5).sqrt().recip();
            for i in 0..d {
                row[i] = (row[i] - mean) * inv * w[i] + b[i]
            }
        }
    }
}

crate::simd::kernel! {
    fn depthwise(x: &[f32], weights: &[f32], y: &mut [f32], n: usize, k: usize, dilation: usize) {
        let m = y.len() / n;
        for t in 0..m {
            for s in 0..k {
                let pos = (t + s * dilation).wrapping_sub(k / 2 * dilation);
                if pos < m {
                    let row = &mut y[t * n..(t + 1) * n];
                    let input = &x[pos * n..(pos + 1) * n];
                    let weights = &weights[s * n..(s + 1) * n];
                    for i in 0..n {
                        row[i] += input[i] * weights[i]
                    }
                }
            }
        }
    }
}

pub fn supports_int8() -> bool {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Fp32,
    Head,
    Decoder,
    Smlad,
}

impl Precision {
    pub fn supported(self) -> bool {
        match self {
            Self::Fp32 => true,
            Self::Smlad => cfg!(all(target_arch = "arm", target_abi = "eabihf")),
            Self::Head | Self::Decoder => supports_int8(),
        }
    }
    fn quantize(self, key: &str, rows: usize, width: usize) -> bool {
        let head = key.starts_with("kopf.") || key.starts_with("nano.");
        let adapter = key.starts_with("adapter.net.");
        match self {
            Self::Fp32 => false,
            // Quantizing text.spectral can flip voicing on ARMv6.
            Self::Smlad => (head || adapter) && rows.is_multiple_of(2) && width.is_multiple_of(2),
            Self::Head | Self::Decoder => {
                width.is_multiple_of(4)
                    && width <= 896
                    && (head
                        || (self == Self::Decoder
                            && (adapter
                                || (key.starts_with("text.spectral.")
                                    && key.ends_with(".conv.weight")))))
            }
        }
    }
}

impl Model {
    pub fn new(meta: &Value, precision: Precision) -> Self {
        assert!(precision.supported());
        let mut data = &include_bytes!("../assets/model.bin")[..];
        let mut weights = HashMap::new();
        for layer in meta["layers"].as_array().unwrap() {
            let key = layer[0].as_str().unwrap();
            let shape: Vec<_> = layer[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|n| n.as_u64().unwrap() as usize)
                .collect();
            let rows = shape[0];
            let mut v: Vec<_> = data[..rows * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|p| f32::from_le_bytes(*p))
                .collect();
            data = &data[rows * 4..];
            let width = shape[1..].iter().product::<usize>();
            #[cfg(any(
                all(target_arch = "arm", target_abi = "eabihf"),
                all(target_arch = "aarch64", target_feature = "neon")
            ))]
            let mut quantized = None;
            if shape.len() > 1 {
                let size = width * rows;
                // Duration prediction and depthwise filters always stay in FP32.
                if shape[1] > 1 && precision.quantize(key, rows, width) {
                    #[cfg(any(
                        all(target_arch = "arm", target_abi = "eabihf"),
                        all(target_arch = "aarch64", target_feature = "neon")
                    ))]
                    {
                        quantized = Some(Projection::new(
                            &data[..size],
                            std::mem::take(&mut v),
                            width,
                            #[cfg(target_arch = "aarch64")]
                            key.starts_with("text."),
                        ));
                    }
                } else {
                    v = data[..size]
                        .chunks_exact(width)
                        .zip(v)
                        .flat_map(|(row, s)| row.iter().map(move |&a| a as i8 as f32 * s))
                        .collect();
                }
                data = &data[size..];
            }
            // Store depthwise filter coefficients contiguously at each time step for SIMD.
            if shape.len() == 3 && shape[1] == 1 {
                let old = v.clone();
                for i in 0..rows {
                    for j in 0..shape[2] {
                        v[j * rows + i] = old[i * shape[2] + j];
                    }
                }
            }
            #[cfg(any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "arm", target_abi = "eabihf")
            ))]
            let packed = {
                #[cfg(target_arch = "aarch64")]
                let eligible = quantized.is_none() && rows.is_multiple_of(8);
                #[cfg(target_arch = "arm")]
                let eligible = quantized.is_none() && rows >= 4;
                // Embeddings are indexed directly, never projected.
                let dense = shape.len() >= 2
                    && shape[1] >= 64
                    && !matches!(
                        key,
                        "text.phoneme.weight" | "text.stress.weight" | "text.style.weight"
                    );
                if eligible && dense {
                    crate::packed::pack(&mut v, width);
                }
                eligible && dense
            };
            weights.insert(
                key.to_string(),
                Tensor {
                    v,
                    #[cfg(any(
                        all(target_arch = "aarch64", target_feature = "neon"),
                        all(target_arch = "arm", target_abi = "eabihf")
                    ))]
                    packed,
                    #[cfg(any(
                        all(target_arch = "arm", target_abi = "eabihf"),
                        all(target_arch = "aarch64", target_feature = "neon")
                    ))]
                    quantized,
                    width,
                    rows,
                    k: *shape.get(2).unwrap_or(&1),
                },
            );
        }
        assert!(data.is_empty());
        let nano = weights.contains_key("nano.start.weight");
        let hop = if nano {
            match weights["nano.output.1.weight"].rows {
                1380 => 150,
                740 => 300,
                rows => panic!("Unexpected Nano output width {rows}"),
            }
        } else {
            150
        };
        Self {
            nano,
            weights,
            synth: Synth::new(hop),
            profile: std::env::var_os("VIVIAN_PROFILE").is_some(),
            #[cfg(test)]
            trace: false,
        }
    }
    fn w(&self, k: &str) -> &[f32] {
        &self.weights[k].v
    }
    fn check(&self, _k: &str, x: Vec<f32>) -> Vec<f32> {
        #[cfg(test)]
        if self.trace {
            crate::audio::compare(_k, &x, 65.)
        }
        x
    }
    fn norm(&self, x: &[f32], key: &str) -> Vec<f32> {
        let w = self.w(&format!("{key}.weight"));
        let b = self.w(&format!("{key}.bias"));
        let mut y = x.to_vec();
        normalize_rows(&mut y, w, b);
        self.check(key, y)
    }
    fn linear(&self, x: &[f32], key: &str) -> Vec<f32> {
        self.conv(x, key, 1)
    }
    fn conv(&self, x: &[f32], key: &str, dilation: usize) -> Vec<f32> {
        let w = &self.weights[&format!("{key}.weight")];
        let b = self.w(&format!("{key}.bias"));
        let n = w.rows;
        let k = w.width;
        let dw = w.k > 1 && k == w.k;
        let channels = if dw { n } else { k / w.k };
        assert_eq!(x.len() % channels, 0);
        let m = x.len() / channels;
        let mut y = vec![0.; m * n];
        if dw {
            depthwise(x, &w.v, &mut y, n, k, dilation);
        } else {
            // Compute convolution as a matrix product with window columns in time order.
            let mut buf;
            let stride = if dilation == 1 { channels } else { k };
            let a = if w.k == 1 {
                x
            } else if dilation == 1 {
                // Overlapping windows share one padded copy.
                buf = vec![0.; (m + w.k - 1) * channels];
                let start = w.k / 2 * channels;
                buf[start..start + x.len()].copy_from_slice(x);
                &buf
            } else {
                buf = vec![0.; m * k];
                for (t, row) in buf.chunks_exact_mut(k).enumerate() {
                    for (s, chunk) in row.chunks_exact_mut(channels).enumerate() {
                        let pos = (t + s * dilation).wrapping_sub((w.k / 2) * dilation);
                        if pos < m {
                            chunk.copy_from_slice(&x[pos * channels..(pos + 1) * channels]);
                        }
                    }
                }
                &buf
            };
            #[cfg(any(
                all(target_arch = "arm", target_abi = "eabihf"),
                all(target_arch = "aarch64", target_feature = "neon")
            ))]
            if let Some(projection) = &w.quantized {
                projection.project(a, stride, &mut y, b);
                return self.check(key, y);
            }
            #[cfg(any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "arm", target_abi = "eabihf")
            ))]
            if w.packed {
                assert_eq!(b.len(), n);
                crate::packed::project(a, stride, &w.v, &mut y, b);
                return self.check(key, y);
            }
            assert_eq!(w.v.len(), n * k);
            // SAFETY: a holds m windows of width k, w is n×k and y is a separate m×n buffer.
            unsafe {
                matrixmultiply::sgemm(
                    m,
                    k,
                    n,
                    1.,
                    a.as_ptr(),
                    stride as isize,
                    1,
                    w.v.as_ptr(),
                    1,
                    k as isize,
                    0.,
                    y.as_mut_ptr(),
                    n as isize,
                    1,
                )
            }
        }
        for row in y.chunks_exact_mut(n) {
            for (a, b) in row.iter_mut().zip(b) {
                *a += b;
            }
        }
        self.check(key, y)
    }
    fn layers(&self, mut x: Vec<f32>, key: &str) -> Vec<f32> {
        for (i, d) in [1, 2, 4, 1].into_iter().enumerate() {
            let k = format!("{key}.{i}");
            let z = self.conv(
                &self.norm(&x, &format!("{k}.norm")),
                &format!("{k}.conv"),
                d,
            );
            let y = self.linear(&activate(z, false), &format!("{k}.out.2"));
            for (a, b) in x.iter_mut().zip(y) {
                *a += b;
            }
        }
        x
    }
    fn expand(&self, inp: &Features) -> Vec<f32> {
        let style = self.w("text.style.weight");
        let other: Vec<_> = inp
            .iter()
            .flat_map(|r| r[2..].iter().map(|&v| v as f32))
            .collect();
        let mut h = self.linear(&other, "text.other");
        for (row, r) in h.as_chunks_mut::<112>().0.iter_mut().zip(inp) {
            let p = &self.w("text.phoneme.weight")[r[0] * 112..];
            let s = &self.w("text.stress.weight")[r[1] * 112..];
            for i in 0..112 {
                row[i] = p[i] + 0.35 * s[i] + row[i] + 0.4 * style[i];
            }
        }
        let h = self.layers(h, "text.text");
        let hidden = self.linear(&self.norm(&h, "text.dur.0"), "text.dur.1");
        let dur = self.linear(&activate(hidden, false), "text.dur.3");
        let mut total = 0f64;
        let mut frames = Vec::new();
        for (i, v) in dur.into_iter().enumerate() {
            let start = total.round_ties_even() as usize;
            total += (v + 1.6)
                .clamp(0., 3.8)
                .exp_m1()
                .max((inp[i][0] > 3) as u8 as f32) as f64;
            let width = total.round_ties_even() as usize - start;
            let w = width as f32;
            for j in 0..width {
                let l = j as f32 + 0.5;
                frames.extend((0..112).map(|a| h[112 * i + a] + style[a] * 0.3));
                frames.extend([
                    l / w - 0.5,
                    w.ln() - 0.5,
                    l.min(8.) / 8.,
                    (w - l).min(8.) / 8.,
                ]);
            }
        }
        frames
    }

    fn nano_outputs(&self, frames: &[f32]) -> Vec<f32> {
        let mut h = self.linear(frames, "nano.start");
        for (i, d) in [1, 2, 4, 2, 1, 1].into_iter().enumerate() {
            let key = format!("nano.blocks.{i}");
            let dw = self.conv(&h, &format!("{key}.dw"), d);
            let norm = self.norm(&dw, &format!("{key}.mix.0"));
            let expanded = self.linear(&norm, &format!("{key}.mix.1"));
            let residual = self.linear(&activate(expanded, false), &format!("{key}.mix.3"));
            for (v, r) in h.iter_mut().zip(residual) {
                *v += r;
            }
        }
        self.linear(&self.norm(&h, "nano.output.0"), "nano.output.1")
    }

    fn nano_head(&self, frames: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = frames.len() / 116;
        let mut pitch = Vec::with_capacity(n);
        let width = self.weights["nano.output.1.weight"].rows;
        let main_end = if width == 740 { 643 } else { 1284 };
        let mut main = Vec::with_capacity(n * (main_end - 2));
        let mut burst = Vec::with_capacity(n * 96);
        for row in self.nano_outputs(frames).chunks_exact(width) {
            pitch.push(if row[0] > 0. {
                200. * (row[1].clamp(-2.5, 2.5) / 5.).exp()
            } else {
                0.
            });
            main.extend_from_slice(&row[2..main_end]);
            burst.extend_from_slice(&row[main_end..main_end + 96]);
        }
        (pitch, main, burst)
    }

    fn decode(&self, frames: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let y = self.layers(self.linear(frames, "text.frame"), "text.spectral");
        let out = self.linear(&self.norm(&y, "text.out.0"), "text.out.1");
        let mut f = Vec::new();
        let mut z = Vec::new();
        for r in out.as_chunks::<82>().0 {
            let voiced = r[80] > 0.;
            let logf = r[81].clamp(-2.5, 2.5);
            f.push(if voiced { 200. * (logf / 5.).exp() } else { 0. });
            z.extend_from_slice(&r[..80]);
            z.extend([voiced as u8 as f32, if voiced { logf } else { 0. }]);
        }
        for key in ["adapter.net.0", "adapter.net.2"] {
            z = activate(self.linear(&z, key), false)
        }
        (self.linear(&z, "adapter.net.4"), self.check("f0", f))
    }
    fn split_decode(&self, frames: &[f32]) -> (Vec<f32>, Vec<f32>) {
        // Four width-5 convolutions at dilations 1, 2, 4 and 1, followed by
        // two width-3 adapter convolutions. Keep the true segment boundaries.
        const CONTEXT: usize = 2 * (1 + 2 + 4 + 1) + 2;
        let mid = frames.len() / 116 / 2;
        std::thread::scope(|scope| {
            let task = scope.spawn(|| self.decode(&frames[(mid - CONTEXT) * 116..]));
            let (mut z, mut f) = self.decode(&frames[..(mid + CONTEXT) * 116]);
            let (z2, f2) = task.join().unwrap();
            z.truncate(mid * 128);
            f.truncate(mid);
            z.extend_from_slice(&z2[CONTEXT * 128..]);
            f.extend_from_slice(&f2[CONTEXT..]);
            (z, f)
        })
    }

    // SourceFilterHead2, Paradee by Sahil Mahendrakar, Apache-2.0.
    fn head(&self, z: &[f32], trim_left: usize, trim_right: usize) -> (Vec<f32>, Vec<f32>) {
        // Each width-7 convolution consumes three context frames per cut
        // side. Discard these before the expensive frame-local projections.
        let crop = |len: usize| trim_left * 160..len - trim_right * 160;
        let input = self.linear(z, "kopf.inp");
        let mut hidden = self.norm(&input[crop(input.len())], "kopf.norm0");
        let mut h = hidden.as_mut_slice();
        for i in 0..4 {
            let k = format!("kopf.blocks.{i}");
            let dw = self.linear(h, &format!("{k}.dw"));
            let v = self.norm(&dw[crop(dw.len())], &format!("{k}.norm"));
            let a = self.linear(&v, &format!("{k}.pw1"));
            let b = self.linear(&activate(a, true), &format!("{k}.pw2"));
            let gamma = self.w(&format!("{k}.gamma"));
            let keep = crop(h.len());
            h = &mut h[keep];
            for (j, a) in h.iter_mut().enumerate() {
                *a += gamma[j % 160] * b[j]
            }
        }
        let h = self.norm(h, "kopf.norm1");
        (self.linear(&h, "kopf.out"), self.linear(&h, "kopf.out_b"))
    }

    fn split_head(&self, z: &[f32]) -> (Vec<f32>, Vec<f32>) {
        // One input convolution plus four depthwise layers.
        const RADIUS: usize = 3;
        const CONTEXT: usize = 5 * RADIUS;
        let mid = z.len() / 128 / 2;
        std::thread::scope(|scope| {
            let task = scope.spawn(|| self.head(&z[(mid - CONTEXT) * 128..], RADIUS, 0));
            let (mut o, mut b) = self.head(&z[..(mid + CONTEXT) * 128], 0, RADIUS);
            let (o2, b2) = task.join().unwrap();
            o.extend(o2);
            b.extend(b2);
            (o, b)
        })
    }

    pub fn enable_noise_cache(&mut self) {
        self.synth.enable_noise_cache();
    }
    pub fn render(&self, inp: &Features, seed: usize, can_split: impl Fn() -> bool) -> Vec<f32> {
        use std::time::Instant;
        let t = Instant::now();
        let frames = self.expand(inp);
        if self.nano {
            let a = Instant::now();
            let (f, o, b) = self.nano_head(&frames);
            let h = Instant::now();
            let y = self
                .synth
                .render(&f, &o, &b, seed, f.len() >= 80 && can_split());
            if self.profile {
                eprintln!(
                    "{} Frames, Text {:?}, Nano {:?}, Spektrum {:?}",
                    f.len(),
                    a - t,
                    h - a,
                    h.elapsed()
                );
            }
            return y;
        }
        let (z, f) = if frames.len() >= 128 * 116 && can_split() {
            self.split_decode(&frames)
        } else {
            self.decode(&frames)
        };
        drop(frames);
        let a = Instant::now();
        // A second worker may have finished its segment during acoustic inference.
        let parallel = f.len() >= 80 && can_split();
        let (o, b) = if parallel {
            self.split_head(&z)
        } else {
            self.head(&z, 0, 0)
        };
        drop(z);
        let h = Instant::now();
        let y = self.synth.render(&f, &o, &b, seed, parallel);
        if self.profile {
            eprintln!(
                "{} Frames, Akustik {:?}, Kopf {:?}, Spektrum {:?}",
                f.len(),
                a - t,
                h - a,
                h.elapsed()
            )
        }
        y
    }
}
#[test]
#[ignore = "tools/export.py"]
fn layers() {
    let mut model = Model::new(&crate::meta(), Precision::Fp32);
    model.trace = true;
    let inp = crate::audio::vector("input")
        .as_chunks::<7>()
        .0
        .iter()
        .map(|r| std::array::from_fn(|i| r[i] as usize))
        .collect();
    let y = model.render(&inp, 19, || false);
    crate::audio::compare("audio", &y, 40.);
    for mode in [Precision::Head, Precision::Smlad] {
        if !mode.supported() {
            continue;
        }
        let quantized = Model::new(&crate::meta(), mode);
        model.trace = false;
        let frames = model.expand(&inp);
        assert_eq!(frames, quantized.expand(&inp));
        if mode == Precision::Smlad {
            assert_eq!(model.decode(&frames).1, quantized.decode(&frames).1);
        } else {
            assert_eq!(model.decode(&frames), quantized.decode(&frames));
            let decoder = Model::new(&crate::meta(), Precision::Decoder);
            assert_eq!(frames, decoder.expand(&inp));
            let (_, pitch) = model.decode(&frames);
            let (_, approx) = decoder.decode(&frames);
            assert_eq!(pitch.len(), approx.len());
            for (a, b) in pitch.iter().zip(approx) {
                assert_eq!(*a > 0., b > 0.);
                assert!((a - b).abs() < 0.01);
            }
        }
        let actual = quantized.render(&inp, 19, || true);
        assert_eq!(actual.len(), y.len());
        let signal = y.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
        let error = y
            .iter()
            .zip(actual)
            .map(|(&a, b)| f64::from(a - b).powi(2))
            .sum::<f64>();
        let snr = 10. * (signal / error).log10();
        eprintln!("{mode:?} vs FP32 before normalization: {snr:.2} dB");
        assert!(snr > 65.);
    }
}

#[test]
fn embedded_voice() {
    let meta = crate::meta();
    let model = Model::new(&meta, Precision::Fp32);
    let vocab = meta["vocab"].as_object().unwrap();
    assert_eq!(model.weights["text.phoneme.weight"].rows, vocab.len());
    for (id, symbol) in ["<pad>", "<unk>", "<start>", "<ende>"].iter().enumerate() {
        assert_eq!(vocab[*symbol], id);
    }
    for (name, width) in [
        ("text.style.weight", 1),
        ("text.out.1.weight", 82),
        ("adapter.net.4.weight", 128),
        ("kopf.out.weight", 1282),
    ] {
        assert_eq!(model.weights[name].rows, width);
    }
    assert!(model
        .weights
        .values()
        .all(|w| w.v.iter().all(|a| a.is_finite())));
}

#[test]
fn normalization_matches_scalar_rows() {
    for d in [1, 7, 8, 15, 112, 160] {
        let w: Vec<_> = (0..d).map(|i| (i + 1) as f32 / d as f32).collect();
        let b = vec![-0.2; d];
        let mut y = vec![0.25; d];
        y.extend((0..d).map(|i| (i as f32).sin()));
        y.extend((0..d).map(|i| 0.5 + (i % 3) as f32 * 0.0001));
        let input = y.clone();
        normalize_rows(&mut y, &w, &b);
        for (src, dst) in input.chunks_exact(d).zip(y.chunks_exact(d)) {
            let mean = src.iter().map(|&x| x as f64).sum::<f64>() / d as f64;
            let var = src.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            for i in 0..d {
                let reference =
                    (src[i] as f64 - mean) / (var + 1e-5).sqrt() * w[i] as f64 + b[i] as f64;
                assert!(
                    (dst[i] as f64 - reference).abs() < 5e-5,
                    "width {d}, index {i}"
                );
            }
        }
    }
}

#[test]
fn split_head_matches_whole_segment() {
    for mode in [Precision::Fp32, Precision::Head, Precision::Smlad] {
        if !mode.supported() {
            continue;
        }
        let model = Model::new(&crate::meta(), mode);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if mode == Precision::Head {
            assert_eq!(
                model
                    .weights
                    .values()
                    .filter(|w| w.quantized.is_some())
                    .count(),
                11
            );
        }
        #[cfg(all(target_arch = "arm", target_abi = "eabihf"))]
        if mode == Precision::Smlad {
            assert_eq!(
                model
                    .weights
                    .values()
                    .filter(|w| w.quantized.is_some())
                    .count(),
                14
            );
        }
        for frames in [80, 81, 173, 321] {
            let z: Vec<_> = (0..frames * 128)
                .map(|i| (i as f32 * 0.013).sin())
                .collect();
            let full = model.head(&z, 0, 0);
            let split = model.split_head(&z);
            assert!(full == split, "head changed at {frames} frames");
        }
    }
}

#[test]
fn split_decoder_matches_whole_segment() {
    for mode in [Precision::Fp32, Precision::Decoder, Precision::Smlad] {
        if !mode.supported() {
            continue;
        }
        let model = Model::new(&crate::meta(), mode);
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if mode == Precision::Decoder {
            assert_eq!(
                model
                    .weights
                    .values()
                    .filter(|w| w.quantized.is_some())
                    .count(),
                17
            );
        }
        for frames in [128, 129, 173, 321] {
            let input: Vec<_> = (0..frames * 116)
                .map(|i| (i as f32 * 0.013).sin())
                .collect();
            let full = model.decode(&input);
            let split = model.split_decode(&input);
            assert!(full == split, "decoder changed at {frames} frames");
        }
    }
}

#[test]
fn dilated_depthwise_keeps_channels_and_zero_pads() {
    let x = [1., 10., 2., 20., 3., 30., 4., 40., 5., 50.];
    let mut y = [0.; 10];
    depthwise(&x, &[1., 2., 3., 4., 5., 6.], &mut y, 2, 3, 2);
    assert_eq!(y, [18., 220., 26., 320., 35., 440., 14., 200., 18., 260.]);
}
