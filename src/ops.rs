//! Small tensor-op helpers on top of `candle-core`, matching the numerics of
//! the PyTorch reference (layer norm / RMS norm / group norm / SDPA / PyTorch
//! `interpolate` formulas).

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};

/// `x @ w` (no transpose) with the leading dimensions flattened into rows.
pub fn matmul_right(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let (in_features, out_features) = w.dims2()?;
    let dims = x.dims().to_vec();
    if dims.last() != Some(&in_features) {
        bail!(
            "matmul_right: expected {in_features} input features, got {:?}",
            dims
        );
    }
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.reshape((rows, in_features))?;
    if x2.is_contiguous() && w.is_contiguous() {
        if let Some(y) = crate::blas::matmul_f32(&x2, w) {
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(out_features);
            return Ok(y?.reshape(out_dims)?);
        }
    }
    let y = x2.matmul(w)?;
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(out_features);
    Ok(y.reshape(out_dims)?)
}

/// `x @ w^T + b` for `x` of shape `(B, ..., in)`.
///
/// Every leading dimension is flattened into the rows of a single 2-D GEMM:
/// `broadcast_matmul` would instead materialize the weight once per batch
/// element (a 25x copy of a 512x1536 matrix per call in the Sudoku model).
pub fn linear(x: &Tensor, w: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    let (out_features, in_features) = w.dims2()?;
    let dims = x.dims().to_vec();
    if dims.last() != Some(&in_features) {
        bail!(
            "linear: expected {in_features} input features, got {:?}",
            dims
        );
    }
    let rows: usize = dims[..dims.len() - 1].iter().product();
    let x2 = x.reshape((rows, in_features))?;
    // optional dynamic BLAS (weights kept in their (out, in) layout)
    if x2.is_contiguous() && w.is_contiguous() {
        if let Some(y) = crate::blas::linear_f32(&x2, w) {
            let mut out_dims = dims[..dims.len() - 1].to_vec();
            out_dims.push(out_features);
            let y = y?.reshape(out_dims)?;
            return match b {
                Some(b) => Ok(y.broadcast_add(b)?),
                None => Ok(y),
            };
        }
    }
    let y = x2.matmul(&w.transpose(0, 1)?.contiguous()?)?;
    let mut out_dims = dims[..dims.len() - 1].to_vec();
    out_dims.push(out_features);
    let y = y.reshape(out_dims)?;
    match b {
        Some(b) => Ok(y.broadcast_add(b)?),
        None => Ok(y),
    }
}

/// `F.layer_norm(x, (C,), w, b, eps)` over the last dimension.
pub fn layer_norm(x: &Tensor, w: &Tensor, b: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    let dim = x.rank() - 1;
    let mean = x.mean_keepdim(dim)?;
    let center = x.broadcast_sub(&mean)?;
    let var = center.sqr()?.mean_keepdim(dim)?;
    let std = var.affine(1.0, eps)?.sqrt()?;
    let y = center.broadcast_div(&std)?;
    let y = y.broadcast_mul(w)?;
    match b {
        Some(b) => Ok(y.broadcast_add(b)?),
        None => Ok(y),
    }
}

/// `models.common.RMSNorm`: fp32 statistics, weight applied after the cast.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let dim = x.rank() - 1;
    let ms = x
        .sqr()?
        .mean_keepdim(dim)?
        .affine(1.0, eps)?
        .sqrt()?
        .recip()?;
    Ok(x.broadcast_mul(&ms)?.broadcast_mul(w)?)
}

pub fn group_norm(x: &Tensor, groups: usize, eps: f64) -> Result<Tensor> {
    let (b, c, l) = x.dims3()?;
    if c % groups != 0 {
        bail!("group_norm: {c} channels not divisible by {groups} groups");
    }
    let g = groups;
    let cg = c / g;
    let flat = x.reshape((b, g, cg * l))?;
    let mean = flat.mean_keepdim(2)?;
    let center = flat.broadcast_sub(&mean)?;
    let var = center.sqr()?.mean_keepdim(2)?;
    let y = center.broadcast_div(&var.affine(1.0, eps)?.sqrt()?)?;
    Ok(y.reshape((b, c, l))?)
}

/// Scaled dot-product attention on `(B, H, T, D)` tensors with an additive mask.
pub fn sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    scale: f64,
) -> Result<Tensor> {
    // (a fully fused scores+softmax+PV custom op was tried and is not used: it
    //  gained ~10% on the attention bucket at batch 64 and nothing overall, see
    //  docs/PORT-NOTES.md §4 — the generic path below is kept)
    let scores = match crate::bmm::try_bmm(q, k, true) {
        Some(out) => out?,
        None => q.matmul(&k.transpose(2, 3)?.contiguous()?)?,
    };
    let scores = scores.affine(scale, 0.0)?;
    let scores = match mask {
        Some(m) => scores.broadcast_add(m)?,
        None => scores,
    };
    let probs = crate::fastops::softmax_last(&scores)?;
    match crate::bmm::try_bmm(&probs, v, false) {
        Some(out) => Ok(out?),
        None => Ok(probs.matmul(v)?),
    }
}

/// Reference implementation of `F.interpolate(..., mode="area")`; the hot paths
/// use the precomputed matrices in `model.rs` instead (kept for tests).
#[allow(dead_code)]
pub fn area_interp(x: &Tensor, out_len: usize) -> Result<Tensor> {
    let (_, _, l_in) = x.dims3()?;
    if out_len == l_in {
        return Ok(x.clone());
    }
    if out_len > l_in {
        bail!("area_interp only supports downsampling ({l_in} -> {out_len})");
    }
    let mut parts = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let start = i * l_in / out_len;
        let end = ((i + 1) * l_in).div_ceil(out_len);
        let seg = x.narrow(2, start, end - start)?;
        parts.push(seg.mean_keepdim(2)?);
    }
    Ok(Tensor::cat(&parts, 2)?)
}

/// Reference implementation of linear interpolation (`align_corners=False`).
#[allow(dead_code)]
pub fn linear_interp(x: &Tensor, out_len: usize) -> Result<Tensor> {
    let (_, _, l_in) = x.dims3()?;
    if out_len == l_in {
        return Ok(x.clone());
    }
    let scale = l_in as f64 / out_len as f64;
    let mut parts = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = ((i as f64 + 0.5) * scale - 0.5).clamp(0.0, (l_in - 1) as f64);
        let lo = src.floor() as usize;
        let frac = src - lo as f64;
        let hi = (lo + 1).min(l_in - 1);
        let a = x.narrow(2, lo, 1)?.affine(1.0 - frac, 0.0)?;
        let b = x.narrow(2, hi, 1)?.affine(frac, 0.0)?;
        parts.push(a.add(&b)?);
    }
    Ok(Tensor::cat(&parts, 2)?)
}

pub fn conv1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    padding: usize,
    stride: usize,
) -> Result<Tensor> {
    let y = x.conv1d(w, padding, stride, 1, 1)?;
    match b {
        Some(b) => {
            let c_out = b.dims()[0];
            Ok(y.broadcast_add(&b.reshape((1, c_out, 1))?)?)
        }
        None => Ok(y),
    }
}

pub fn conv_transpose1d(
    x: &Tensor,
    w: &Tensor,
    b: Option<&Tensor>,
    stride: usize,
) -> Result<Tensor> {
    let y = x.conv_transpose1d(w, 0, 0, stride, 1, 1)?;
    match b {
        Some(b) => {
            let c_out = b.dims()[0];
            Ok(y.broadcast_add(&b.reshape((1, c_out, 1))?)?)
        }
        None => Ok(y),
    }
}

/// Embedding lookup for `(B, T)` ids on a `(V, D)` table.
pub fn embed(table: &Tensor, ids: &Tensor, device: &Device) -> Result<Tensor> {
    let (b, t) = ids.dims2()?;
    let flat = ids.flatten_all()?.to_dtype(DType::U32)?;
    let rows = table.index_select(&flat, 0)?;
    let _ = device;
    Ok(rows.reshape((b, t, table.dims()[1]))?)
}

/// `precompute_rope_cos_sin` from `models/common.py`.
pub fn rope_tables(positions: &[f64], head_dim: usize, base: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f64> = (0..half)
        .map(|j| 1.0 / base.powf(j as f64 / half as f64))
        .collect();
    let mut cos = Vec::with_capacity(positions.len() * head_dim);
    let mut sin = Vec::with_capacity(positions.len() * head_dim);
    let mut c = vec![0f32; half];
    let mut s = vec![0f32; half];
    for p in positions {
        for (j, freq) in inv_freq.iter().enumerate() {
            let angle = p * freq;
            c[j] = angle.cos() as f32;
            s[j] = angle.sin() as f32;
        }
        cos.extend_from_slice(&c);
        cos.extend_from_slice(&c);
        sin.extend_from_slice(&s);
        sin.extend_from_slice(&s);
    }
    (cos, sin)
}

/// `apply_rotary_emb` broadcast over `(B, H, T, D)`.
pub fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let d = x.dims()[3];
    let half = d / 2;
    let x1 = x.narrow(3, 0, half)?;
    let x2 = x.narrow(3, half, half)?;
    let rotated = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
    let a = x.broadcast_mul(cos)?;
    let b = rotated.broadcast_mul(sin)?;
    Ok(a.add(&b)?)
}

/// Categorical sample from one row of (already filtered) logits.
pub fn categorical(weights: &[f32], u: f64) -> usize {
    let mut total = 0f64;
    for w in weights {
        total += *w as f64;
    }
    if !(total > 0.0) {
        return 0;
    }
    let target = u * total;
    let mut acc = 0f64;
    for (i, w) in weights.iter().enumerate() {
        acc += *w as f64;
        if acc >= target {
            return i;
        }
    }
    weights.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Tensor {
        let v: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_vec(v, (1, 1, n), &Device::Cpu).unwrap()
    }

    #[test]
    fn area_interp_matches_pytorch() {
        // torch: F.interpolate(arange(8).view(1,1,8), size=(3,), mode="area") == [1, 3.5, 6]
        let y = area_interp(&ramp(8), 3).unwrap();
        let v = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(v, vec![1.0, 3.5, 6.0]);
    }

    #[test]
    fn linear_interp_matches_pytorch() {
        // torch: F.interpolate(arange(8).view(1,1,8), size=(3,), mode="linear")
        //        == [0.8333333, 3.5, 6.1666665]
        let y = linear_interp(&ramp(8), 3).unwrap();
        let v = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!((v[0] - 0.8333333).abs() < 1e-6);
        assert!((v[1] - 3.5).abs() < 1e-6);
        assert!((v[2] - 6.1666665).abs() < 1e-6);
    }

    #[test]
    fn rope_table_shape_and_values() {
        let (cos, sin) = rope_tables(&[0.0, 1.0], 4, 10000.0);
        assert_eq!(cos.len(), 2 * 4);
        assert_eq!(sin.len(), 2 * 4);
        // position 0 -> cos = 1, sin = 0 (both halves)
        assert!((cos[0] - 1.0).abs() < 1e-6);
        assert!((sin[0] - 0.0).abs() < 1e-6);
    }
}
