//! Elementwise hot spots of the transformer block, parallelised.
//!
//! `candle`'s unary ops run single-threaded over the whole tensor, and the exact
//! GELU (`0.5 x (1 + erf(x/√2))`) evaluates a f64 `erf` per element — on the
//! largest tensor of the block (`4 * n_embd` per position).  A Sudoku eval at
//! batch 64 evaluates ~340M of them, which made the MLP the second largest cost
//! after attention.
//!
//! The math here is **identical** to `Tensor::gelu_erf` (`candle`'s own formula,
//! same f64 `erf`, same rounding), the only difference is that the elements are
//! split across rayon.  Results stay bit-for-bit identical, so the parity tests
//! against PyTorch are unaffected.

use anyhow::Result;
use candle_core::{CpuStorage, CustomOp1, DType, Layout, Shape, Tensor};

/// `NCM_NO_FASTOPS=1` disables the three parallel/fused kernels, so the same
/// binary can be measured with and without them (used for the report figures).
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("NCM_NO_FASTOPS").is_err())
}

/// Elements per rayon task: large enough to amortise the dispatch, small enough
/// for good load balancing.
const CHUNK: usize = 8192;

struct GeluErfParallel;

#[inline(always)]
fn gelu(v: f32) -> f32 {
    // exactly candle's `UnaryOpT for GeluErf::f32` (f32 erf, same rounding order)
    (candle_core::cpu::erf::erf_f32(v * std::f32::consts::FRAC_1_SQRT_2) + 1.0) * 0.5 * v
}

impl CustomOp1 for GeluErfParallel {
    fn name(&self) -> &'static str {
        "ncm_gelu_erf"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        let src = s.as_slice::<f32>()?;
        let (start, end) = match l.contiguous_offsets() {
            Some(v) => v,
            None => candle_core::bail!("ncm_gelu_erf: input must be contiguous"),
        };
        let data = &src[start..end];
        let mut out = vec![0f32; data.len()];
        use rayon::prelude::*;
        out.par_chunks_mut(CHUNK)
            .zip(data.par_chunks(CHUNK))
            .for_each(|(dst, src)| {
                for (o, v) in dst.iter_mut().zip(src.iter()) {
                    *o = gelu(*v);
                }
            });
        Ok((CpuStorage::F32(out), l.shape().clone()))
    }
}

/// Exact GELU, parallelised.  Falls back to `Tensor::gelu_erf` for anything
/// that is not f32/contiguous.
pub fn gelu_erf(x: &Tensor) -> Result<Tensor> {
    if enabled() && x.dtype() == DType::F32 && x.is_contiguous() && x.rank() > 0 {
        return Ok(x.apply_op1_no_bwd(&GeluErfParallel)?);
    }
    Ok(x.gelu_erf()?)
}

/// `rope(rms_norm(x, w))` in a single pass, `x` = `(B, H, T, D)`.
///
/// The generic path is `rms_norm` (7 elementwise ops) followed by `apply_rope`
/// (2 narrows, neg, cat, 2 muls, add) on `q` **and** `k` — the widest tensors of
/// the attention.  One parallel pass replaces ~13 traversals, and the per-head
/// row (64 f32) stays in cache.
struct QkNormRope;

impl candle_core::CustomOp3 for QkNormRope {
    fn name(&self) -> &'static str {
        "ncm_qk_norm_rope"
    }

    fn cpu_fwd(
        &self,
        s1: &candle_core::CpuStorage,
        l1: &Layout,
        s2: &candle_core::CpuStorage,
        l2: &Layout,
        s3: &candle_core::CpuStorage,
        l3: &Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, Shape)> {
        let x = s1.as_slice::<f32>()?;
        let cs = s2.as_slice::<f32>()?;
        let w = s3.as_slice::<f32>()?;
        let (x_off, _) = match l1.contiguous_offsets() {
            Some(o) => o,
            None => candle_core::bail!("qk_norm_rope: x must be contiguous"),
        };
        let (cs_off, _) = match l2.contiguous_offsets() {
            Some(o) => o,
            None => candle_core::bail!("qk_norm_rope: rope table must be contiguous"),
        };
        let (w_off, _) = match l3.contiguous_offsets() {
            Some(o) => o,
            None => candle_core::bail!("qk_norm_rope: weight must be contiguous"),
        };
        let dims = l1.dims();
        let (b, h, t, d) = (dims[0], dims[1], dims[2], dims[3]);
        let half = d / 2;
        let x = &x[x_off..];
        let cs = &cs[cs_off..];
        let w = &w[w_off..];

        let mut out = vec![0f32; b * h * t * d];
        use rayon::prelude::*;
        out.par_chunks_mut(t * d)
            .enumerate()
            .for_each(|(task, dst)| {
                // task == (batch, head); the rope row only depends on t
                let src = &x[task * t * d..task * t * d + t * d];
                for ti in 0..t {
                    let row = &src[ti * d..(ti + 1) * d];
                    // rms over the head dim, same order/rounding as candle's RMSNorm
                    let mut ss = 0f32;
                    for v in row.iter() {
                        ss += v * v;
                    }
                    let rms = (ss / d as f32 + 1e-6).sqrt().recip();
                    let base = ti * 2 * d; // [cos (d) | sin (d)]
                    let (cos, sin) = (&cs[base..base + d], &cs[base + d..base + 2 * d]);
                    let out_row = &mut dst[ti * d..(ti + 1) * d];
                    for i in 0..half {
                        let x1 = row[i] * rms * w[i];
                        let x2 = row[i + half] * rms * w[i + half];
                        out_row[i] = x1 * cos[i] - x2 * sin[i];
                        out_row[i + half] = x2 * cos[i + half] + x1 * sin[i + half];
                    }
                }
            });
        Ok((candle_core::CpuStorage::F32(out), l1.shape().clone()))
    }
}

/// Fused `rope(rms_norm(x, w))`; `table` is `(1, 1, T, 2*D)` = `[cos | sin]`.
pub fn qk_norm_rope(x: &Tensor, table: &Tensor, w: &Tensor) -> Option<Result<Tensor>> {
    if !enabled() {
        return None;
    }
    if x.dtype() != DType::F32 || table.dtype() != DType::F32 || w.dtype() != DType::F32 {
        return None;
    }
    if x.rank() != 4 || !x.is_contiguous() || !table.is_contiguous() || !w.is_contiguous() {
        return None;
    }
    let (_, _, t, d) = x.dims4().ok()?;
    let td = table.dims();
    if td.len() != 4 || td[2] != t || td[3] != 2 * d || d % 2 != 0 || w.dims() != [d] {
        return None;
    }
    Some(
        x.apply_op3_no_bwd(table, w, &QkNormRope)
            .map_err(Into::into),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_candle_bit_for_bit() {
        let dev = Device::Cpu;
        let v: Vec<f32> = (0..5000).map(|i| (i as f32 * 0.013) - 32.5).collect();
        let x = Tensor::from_vec(v, (50, 100), &dev).unwrap();
        let fast = gelu_erf(&x).unwrap();
        let slow = x.gelu_erf().unwrap();
        let a = fast.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = slow.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(a, b, "gelu must stay bit-identical");

        // also on a non-contiguous tensor (fallback path)
        let y = x.transpose(0, 1).unwrap();
        let fast = gelu_erf(&y).unwrap();
        let slow = y.gelu_erf().unwrap();
        assert_eq!(
            fast.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            slow.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }
}

struct SoftmaxLastDim;

impl CustomOp1 for SoftmaxLastDim {
    fn name(&self) -> &'static str {
        "ncm_softmax_last_dim"
    }

    fn cpu_fwd(&self, s: &CpuStorage, l: &Layout) -> candle_core::Result<(CpuStorage, Shape)> {
        let src = s.as_slice::<f32>()?;
        let (start, end) = match l.contiguous_offsets() {
            Some(v) => v,
            None => candle_core::bail!("ncm_softmax: input must be contiguous"),
        };
        let data = &src[start..end];
        let dims = l.dims();
        let n = *dims.last().unwrap_or(&0);
        if n == 0 {
            candle_core::bail!("ncm_softmax: empty last dimension");
        }
        let mut out = vec![0f32; data.len()];
        use rayon::prelude::*;
        out.par_chunks_mut(n)
            .zip(data.par_chunks(n))
            .for_each(|(dst, src)| {
                // same operations/order as candle-nn's softmax:
                // max, (x - max).exp(), sum, divide
                let mut max = f32::NEG_INFINITY;
                for v in src.iter() {
                    max = max.max(*v);
                }
                let mut sum = 0f32;
                for (o, v) in dst.iter_mut().zip(src.iter()) {
                    let e = (*v - max).exp();
                    *o = e;
                    sum += e;
                }
                for o in dst.iter_mut() {
                    *o /= sum;
                }
            });
        Ok((CpuStorage::F32(out), l.shape().clone()))
    }
}

/// Softmax over the last dimension, parallel over the rows (candle runs it
/// single-threaded; the attention softmax is the largest elementwise tensor of
/// the block, `B*H*T*S` elements of `exp`).  Same arithmetic as
/// `candle_nn::ops::softmax`, so results are bit-identical.
pub fn softmax_last(x: &Tensor) -> Result<Tensor> {
    if enabled() && x.dtype() == DType::F32 && x.is_contiguous() && x.rank() > 0 {
        return Ok(x.apply_op1_no_bwd(&SoftmaxLastDim)?);
    }
    Ok(candle_nn::ops::softmax(x, x.rank() - 1)?)
}

#[cfg(test)]
mod softmax_tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_candle_bit_for_bit() {
        let dev = Device::Cpu;
        let v: Vec<f32> = (0..4096)
            .map(|i| ((i as f32) * 0.011).sin() * 7.0)
            .collect();
        let x = Tensor::from_vec(v, (4, 8, 128), &dev).unwrap();
        let fast = softmax_last(&x).unwrap();
        let slow = candle_nn::ops::softmax(&x, 2).unwrap();
        assert_eq!(
            fast.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            slow.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }
}

#[cfg(test)]
mod rope_tests {
    use super::*;
    use crate::ops;
    use candle_core::Device;

    /// fused `rope(rms_norm(x, w))` vs the two-step path used before
    #[test]
    fn matches_rms_norm_then_rope() {
        let dev = Device::Cpu;
        let (b, h, t, d) = (2usize, 3usize, 5usize, 8usize);
        let x: Vec<f32> = (0..b * h * t * d)
            .map(|i| (i as f32 * 0.03).sin() * 1.7)
            .collect();
        let w: Vec<f32> = (0..d).map(|i| 0.5 + i as f32 * 0.1).collect();
        let xt = Tensor::from_vec(x, (b, h, t, d), &dev).unwrap();
        let wt = Tensor::from_vec(w, (d,), &dev).unwrap();
        let (cos, sin) = ops::rope_tables(&[0.0, 1.0, 2.0, 3.0, 4.0], d, 10000.0);
        let cos = Tensor::from_vec(cos, (1, 1, t, d), &dev).unwrap();
        let sin = Tensor::from_vec(sin, (1, 1, t, d), &dev).unwrap();
        let table = Tensor::cat(&[&cos, &sin], 3).unwrap();

        let fast = qk_norm_rope(&xt, &table, &wt).unwrap().unwrap();
        let slow = ops::apply_rope(&ops::rms_norm(&xt, &wt, 1e-6).unwrap(), &cos, &sin).unwrap();

        let a = fast.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let r = slow.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let diff = a
            .iter()
            .zip(r.iter())
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max);
        assert!(diff < 1e-6, "max diff {diff:e}");
    }
}
