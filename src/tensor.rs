//! Small dense tensor helpers for the CPU reference path.
//!
//! Everything is row-major `Vec<f32>` with an explicit `(rows, cols)` shape. The wgpu
//! kernels will replace these, so nothing here is allowed to be clever: each function
//! is the most literal transcription of the PyTorch op it stands for, which is what
//! makes a numerical diff against the baseline meaningful.

use rayon::prelude::*;

/// `y = x @ w^T + bias`, with `w` stored as `[out, in]` (PyTorch's `nn.Linear` layout).
///
/// Hand-rolled rather than delegated to a BLAS wrapper: this is the CPU *reference*
/// path, and owning the summation order keeps the diff against PyTorch attributable
/// to the model rather than to whichever kernel a library happened to pick.
///
/// The inner loop accumulates **four outputs at a time**. That is not a numerical
/// change — each output still sums over `i` in increasing order, so the result is
/// bit-identical to the naive form — but it gives the FPU four independent dependency
/// chains instead of one, which is worth ~2.5x on this machine. A single dot product
/// is latency-bound, not throughput-bound: the multiply-add chain cannot start the
/// next element until the previous one has landed.
///
/// Production runs [`linear_t`], whose weights are transposed at load; this
/// row-major form is kept as the readable statement of the contract, and the
/// `linear_t_is_bit_identical_to_linear` test holds the two together. Same
/// status as [`matmul`].
#[allow(dead_code)]
pub fn linear(x: &[f32], rows: usize, cols: usize, w: &[f32], out: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * out];
    if rows == 0 || out == 0 {
        return y;
    }
    // Four x rows share one pass over the weights: each weight value is loaded
    // once for four independent dot products. Every output still sums over `i`
    // ascending with a separate multiply and add, so the result is bit-identical
    // to the one-row form. Measured on an M4, single thread, at
    // (m=380, k=512, n=512) and (m=380, k=512, n=2048): 13.6 -> 30.0 GFLOP/s.
    // Eight rows is *slower* (12.1 GFLOP/s: register pressure), and a transposed
    // weight is slower still (10.3), so four is the shape to keep.
    y.par_chunks_mut(out * 4).enumerate().for_each(|(chunk, block)| {
        let first = chunk * 4;
        let nrows = block.len() / out;
        let mut yrows: Vec<&mut [f32]> = block.chunks_mut(out).collect();
        if nrows == 4 {
            let xs = [
                &x[first * cols..(first + 1) * cols],
                &x[(first + 1) * cols..(first + 2) * cols],
                &x[(first + 2) * cols..(first + 3) * cols],
                &x[(first + 3) * cols..(first + 4) * cols],
            ];
            let [y0, y1, y2, y3] =
                <[&mut [f32]; 4]>::try_from(yrows).expect("four rows and four outputs");
            linear_four(xs, cols, w, out, [y0, y1, y2, y3], bias);
        } else {
            for (j, yrow) in yrows.iter_mut().enumerate() {
                linear_one(
                    &x[(first + j) * cols..(first + j + 1) * cols],
                    cols,
                    w,
                    out,
                    yrow,
                    bias,
                );
            }
        }
    });
    y
}

/// One row of [`linear`]. The four-output unroll keeps each output's own
/// ascending-`i` chain; it only interleaves four of them.
#[allow(dead_code)]
fn linear_one(xrow: &[f32], cols: usize, w: &[f32], out: usize, yrow: &mut [f32], bias: Option<&[f32]>) {
    let mut o = 0;
    while o + 4 <= out {
        let w0 = &w[o * cols..o * cols + cols];
        let w1 = &w[(o + 1) * cols..(o + 1) * cols + cols];
        let w2 = &w[(o + 2) * cols..(o + 2) * cols + cols];
        let w3 = &w[(o + 3) * cols..(o + 3) * cols + cols];
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..cols {
            let v = xrow[i];
            a0 += v * w0[i];
            a1 += v * w1[i];
            a2 += v * w2[i];
            a3 += v * w3[i];
        }
        yrow[o] = a0 + bias.map_or(0.0, |b| b[o]);
        yrow[o + 1] = a1 + bias.map_or(0.0, |b| b[o + 1]);
        yrow[o + 2] = a2 + bias.map_or(0.0, |b| b[o + 2]);
        yrow[o + 3] = a3 + bias.map_or(0.0, |b| b[o + 3]);
        o += 4;
    }
    while o < out {
        let wrow = &w[o * cols..(o + 1) * cols];
        let mut acc = 0.0f32;
        for i in 0..cols {
            acc += xrow[i] * wrow[i];
        }
        yrow[o] = acc + bias.map_or(0.0, |b| b[o]);
        o += 1;
    }
}

/// Four rows against one weight pass. Each `acc[k][j]` still accumulates over
/// `i` ascending with one multiply and one add per step.
#[allow(dead_code)]
fn linear_four(
    xs: [&[f32]; 4],
    cols: usize,
    w: &[f32],
    out: usize,
    ys: [&mut [f32]; 4],
    bias: Option<&[f32]>,
) {
    let [y0, y1, y2, y3] = ys;
    let mut o = 0;
    while o + 4 <= out {
        let w0 = &w[o * cols..o * cols + cols];
        let w1 = &w[(o + 1) * cols..(o + 1) * cols + cols];
        let w2 = &w[(o + 2) * cols..(o + 2) * cols + cols];
        let w3 = &w[(o + 3) * cols..(o + 3) * cols + cols];
        let mut acc = [[0.0f32; 4]; 4];
        for i in 0..cols {
            let a = w0[i];
            let b = w1[i];
            let c = w2[i];
            let d = w3[i];
            for (k, xrow) in xs.iter().enumerate() {
                let v = xrow[i];
                acc[k][0] += v * a;
                acc[k][1] += v * b;
                acc[k][2] += v * c;
                acc[k][3] += v * d;
            }
        }
        for (k, yrow) in [&mut *y0, &mut *y1, &mut *y2, &mut *y3].into_iter().enumerate() {
            yrow[o] = acc[k][0] + bias.map_or(0.0, |b| b[o]);
            yrow[o + 1] = acc[k][1] + bias.map_or(0.0, |b| b[o + 1]);
            yrow[o + 2] = acc[k][2] + bias.map_or(0.0, |b| b[o + 2]);
            yrow[o + 3] = acc[k][3] + bias.map_or(0.0, |b| b[o + 3]);
        }
        o += 4;
    }
    while o < out {
        let wrow = &w[o * cols..(o + 1) * cols];
        let mut acc = [0.0f32; 4];
        for i in 0..cols {
            let wi = wrow[i];
            for (k, xrow) in xs.iter().enumerate() {
                acc[k] += xrow[i] * wi;
            }
        }
        let b = bias.map_or(0.0, |b| b[o]);
        y0[o] = acc[0] + b;
        y1[o] = acc[1] + b;
        y2[o] = acc[2] + b;
        y3[o] = acc[3] + b;
        o += 1;
    }
}

/// Transpose a `[out, cols]` weight into the `[cols, out]` layout [`linear_t`]
/// consumes. A pure permutation: no arithmetic, so no bits move.
pub fn transpose(w: &[f32], out: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0f32; out * cols];
    t.par_chunks_mut(out).enumerate().for_each(|(i, ti)| {
        for (o, slot) in ti.iter_mut().enumerate() {
            *slot = w[o * cols + i];
        }
    });
    t
}

/// `y = x @ w + b` with `w` stored transposed (`[cols, out]`, see [`transpose`]).
///
/// The arithmetic is exactly [`linear`]'s: every output sums over `i` ascending
/// with a separate multiply and add. Three things change and none of them is the
/// summation order:
///
/// * four `x` rows share one pass over `w`, so each weight is loaded once for
///   four dot products;
/// * four adjacent outputs read one contiguous `vec4` instead of four strided
///   scalars;
/// * `par_chunks_mut` hands each rayon task four rows, not one.
///
/// Measured on an M4 against [`linear`] at `(m=380, k=512)`: 12.7 -> 43.0 GFLOP/s
/// at `n=512` and 12.7 -> 35.5 at `n=2048`, single thread.
pub fn linear_t(x: &[f32], rows: usize, cols: usize, wt: &[f32], out: usize, bias: Option<&[f32]>) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * out];
    if rows == 0 || out == 0 {
        return y;
    }
    y.par_chunks_mut(out * 4).enumerate().for_each(|(chunk, block)| {
        let first = chunk * 4;
        let nrows = block.len() / out;
        let mut yrows: Vec<&mut [f32]> = block.chunks_mut(out).collect();
        if nrows == 4 {
            let xs = [
                &x[first * cols..(first + 1) * cols],
                &x[(first + 1) * cols..(first + 2) * cols],
                &x[(first + 2) * cols..(first + 3) * cols],
                &x[(first + 3) * cols..(first + 4) * cols],
            ];
            let [y0, y1, y2, y3] =
                <[&mut [f32]; 4]>::try_from(yrows).expect("four rows and four outputs");
            linear_t_four(xs, cols, wt, out, [y0, y1, y2, y3], bias);
        } else {
            for (j, yrow) in yrows.iter_mut().enumerate() {
                linear_t_one(
                    &x[(first + j) * cols..(first + j + 1) * cols],
                    cols,
                    wt,
                    out,
                    yrow,
                    bias,
                );
            }
        }
    });
    y
}

fn linear_t_one(xrow: &[f32], cols: usize, wt: &[f32], out: usize, yrow: &mut [f32], bias: Option<&[f32]>) {
    let mut o = 0;
    while o + 4 <= out {
        let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (i, &v) in xrow.iter().enumerate().take(cols) {
            let wv = &wt[i * out + o..i * out + o + 4];
            a0 += v * wv[0];
            a1 += v * wv[1];
            a2 += v * wv[2];
            a3 += v * wv[3];
        }
        yrow[o] = a0 + bias.map_or(0.0, |b| b[o]);
        yrow[o + 1] = a1 + bias.map_or(0.0, |b| b[o + 1]);
        yrow[o + 2] = a2 + bias.map_or(0.0, |b| b[o + 2]);
        yrow[o + 3] = a3 + bias.map_or(0.0, |b| b[o + 3]);
        o += 4;
    }
    while o < out {
        let mut acc = 0.0f32;
        for (i, &v) in xrow.iter().enumerate().take(cols) {
            acc += v * wt[i * out + o];
        }
        yrow[o] = acc + bias.map_or(0.0, |b| b[o]);
        o += 1;
    }
}

fn linear_t_four(
    xs: [&[f32]; 4],
    cols: usize,
    wt: &[f32],
    out: usize,
    ys: [&mut [f32]; 4],
    bias: Option<&[f32]>,
) {
    let [y0, y1, y2, y3] = ys;
    let mut o = 0;
    while o + 4 <= out {
        let mut acc = [[0.0f32; 4]; 4];
        for i in 0..cols {
            let wv = &wt[i * out + o..i * out + o + 4];
            for (k, xrow) in xs.iter().enumerate() {
                let v = xrow[i];
                acc[k][0] += v * wv[0];
                acc[k][1] += v * wv[1];
                acc[k][2] += v * wv[2];
                acc[k][3] += v * wv[3];
            }
        }
        let b = [0, 1, 2, 3].map(|j| bias.map_or(0.0, |b| b[o + j]));
        for (k, yrow) in [&mut *y0, &mut *y1, &mut *y2, &mut *y3].into_iter().enumerate() {
            yrow[o] = acc[k][0] + b[0];
            yrow[o + 1] = acc[k][1] + b[1];
            yrow[o + 2] = acc[k][2] + b[2];
            yrow[o + 3] = acc[k][3] + b[3];
        }
        o += 4;
    }
    while o < out {
        let mut acc = [0.0f32; 4];
        for i in 0..cols {
            let wi = wt[i * out + o];
            for (k, xrow) in xs.iter().enumerate() {
                acc[k] += xrow[i] * wi;
            }
        }
        let b = bias.map_or(0.0, |b| b[o]);
        y0[o] = acc[0] + b;
        y1[o] = acc[1] + b;
        y2[o] = acc[2] + b;
        y3[o] = acc[3] + b;
        o += 1;
    }
}

/// `y = a @ b` for row-major `[m, k] @ [k, n] -> [m, n]`, four columns at a time.
///
/// Only its unit test drives it today; the CPU reference path calls [`linear`] and
/// the GPU path has its own kernel. Kept because it is the readable statement of the
/// contract those two are checked against.
#[allow(dead_code)]
pub fn matmul(a: &[f32], m: usize, k: usize, b: &[f32], n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(r, crow)| {
        let arow = &a[r * k..(r + 1) * k];
        let mut j = 0;
        while j + 4 <= n {
            let b0 = &b[j..];
            let b1 = &b[n + j..];
            let b2 = &b[2 * n + j..];
            let b3 = &b[3 * n + j..];
            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for i in 0..k {
                let v = arow[i];
                a0 += v * b0[i * n];
                a1 += v * b1[i * n];
                a2 += v * b2[i * n];
                a3 += v * b3[i * n];
            }
            crow[j] = a0;
            crow[j + 1] = a1;
            crow[j + 2] = a2;
            crow[j + 3] = a3;
            j += 4;
        }
        while j < n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += arow[i] * b[i * n + j];
            }
            crow[j] = acc;
            j += 1;
        }
    });
    c
}

/// `torch.nn.LayerNorm` over the last dim, eps 1e-5 (PyTorch's default).
pub fn layer_norm(x: &[f32], rows: usize, cols: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * cols];
    y.par_chunks_mut(cols).enumerate().for_each(|(r, row)| {
        let src = &x[r * cols..(r + 1) * cols];
        let mean = src.iter().sum::<f32>() / cols as f32;
        let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..cols {
            row[i] = (src[i] - mean) * inv * w[i] + b[i];
        }
    });
    y
}

/// GELU, exact erf form — `ACT2FN["gelu"]` is `GELUActivation` with
/// `approximate="none"`, i.e. `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn gelu(x: &[f32], len: usize) -> Vec<f32> {
    use libm::erff;
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    x[..len]
        .par_iter()
        .map(|&v| 0.5 * v * (1.0 + erff(v * INV_SQRT2)))
        .collect()
}

/// ReLU, for the classification head's `act_fn`.
pub fn relu(x: &[f32], len: usize) -> Vec<f32> {
    x[..len].par_iter().map(|&v| v.max(0.0)).collect()
}

/// Numerically stable softmax over the last dim, computed in f32 like the reference
/// (`softmax(..., dtype=torch.float32)` in `eager_attention_forward`).
pub fn softmax_last(x: &mut [f32], _rows: usize, cols: usize) {
    x.par_chunks_mut(cols).for_each(|row| {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return;
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_hand_computation() {
        // [[1,2,3],[4,5,6]] (2x3) @ [[1,0],[0,1],[0,0]] (3x2) -> [[1,2],[4,5]]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let c = matmul(&a, 2, 3, &b, 2);
        assert_eq!(c, vec![1.0, 2.0, 4.0, 5.0]);
    }

    #[test]
    fn linear_matches_hand_computation() {
        // 2x3 input, 2x3 weight, no bias
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let y = linear(&x, 2, 3, &w, 2, None);
        assert_eq!(&y[0..2], &[1.0, 2.0]);
        assert_eq!(&y[2..4], &[4.0, 5.0]);
    }

    /// The transposed path is the one the CPU forward runs; `linear` is the
    /// row-major form it replaced. They have to agree to the bit, on shapes with
    /// and without a remainder row and with and without a bias.
    #[test]
    fn linear_t_is_bit_identical_to_linear() {
        for (rows, cols, out) in [
            (1usize, 3usize, 2usize),
            (3, 5, 9),
            (4, 64, 64),
            (7, 17, 33),
            (8, 512, 512),
            (5, 512, 2048),
        ] {
            let x: Vec<f32> = (0..rows * cols)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
                .collect();
            let w: Vec<f32> = (0..out * cols)
                .map(|i| ((i * 53 % 97) as f32 - 48.0) * 0.007)
                .collect();
            let wt = transpose(&w, out, cols);
            let b: Vec<f32> = (0..out).map(|i| i as f32 * 0.01).collect();
            assert_eq!(
                linear(&x, rows, cols, &w, out, Some(&b)),
                linear_t(&x, rows, cols, &wt, out, Some(&b)),
                "bias, rows={rows} cols={cols} out={out}"
            );
            assert_eq!(
                linear(&x, rows, cols, &w, out, None),
                linear_t(&x, rows, cols, &wt, out, None),
                "no bias, rows={rows} cols={cols} out={out}"
            );
        }
    }

    #[test]
    fn layer_norm_normalises() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0, 1.0, 1.0, 1.0];
        let b = [0.0, 0.0, 0.0, 0.0];
        let y = layer_norm(&x, 1, 4, &w, &b);
        let mean = y.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-5, "mean should be ~0, got {mean}");
        let var = y.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((var - 1.0).abs() < 1e-3, "var should be ~1, got {var}");
    }

    #[test]
    fn gelu_matches_known_values() {
        // exact erf form: 0.5*x*(1 + erf(x/sqrt(2)))
        //   gelu(0)  = 0
        //   gelu(1)  = 0.5*(1 + erf(0.70711)) = 0.8413447
        //   gelu(-1) = 0.5*(1 - erf(0.70711)) = -0.1586553
        let g = gelu(&[0.0, 1.0, -1.0], 3);
        assert!(g[0].abs() < 1e-6);
        assert!((g[1] - 0.841_344_7).abs() < 1e-6, "gelu(1) = {}", g[1]);
        assert!((g[2] + 0.158_655_3).abs() < 1e-6, "gelu(-1) = {}", g[2]);
    }

    #[test]
    fn softmax_sums_to_one_and_is_stable() {
        let mut x = vec![1000.0, 1000.0, 1000.0, -1e30];
        softmax_last(&mut x, 1, 4);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "sum {s}");
        assert!(x[3] < 1e-6, "masked entry should vanish, got {}", x[3]);
    }
}
