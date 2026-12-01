//! Batched matmul `(B, H, M, K) @ (B, H, K, N)` exposed as a candle custom op.
//!
//! Why this exists: `Tensor::matmul` loops over the batch dimension **in
//! series** and hands every small matrix to `gemm` with `Parallelism::Rayon`,
//! i.e. it pays a thread-pool wake-up per matrix of ~1 MFLOP and never uses
//! more than one core.  An NCM level does exactly that shape: Sudoku attention
//! is 200 products of `89x64x89` per block (~38k per puzzle batch), TinyStories
//! 12-96 products of `128x64x128`.
//!
//! Here the batch is spread over rayon and each product runs single-threaded.
//! Only f32/4-D/contiguous inputs are handled; anything else returns `None` so
//! the caller falls back to the regular candle path.
//!
//! **Measured, hence opt-in** (`NCM_BMM=1`): -7% wall clock on the Sudoku eval
//! (batch 64, 200-500 tasks of `89x64x89`) but +20% on TinyStories (batch 8,
//! 96 tasks of `128x64x128`, where `gemm`'s own threading threshold already
//! kicks in and rayon over the batch just adds overhead).  Default: off.

use candle_core::{CpuStorage, CustomOp2, DType, Layout, Result, Shape, Tensor};

/// `out[b] = a[b] @ b[b]` (or `a[b] @ b[b]^T` when `transposed_rhs`).
struct BatchedMatMul {
    transposed_rhs: bool,
}

impl CustomOp2 for BatchedMatMul {
    fn name(&self) -> &'static str {
        "ncm_bmm"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let a = s1.as_slice::<f32>()?;
        let b = s2.as_slice::<f32>()?;
        let (a_start, _) = match l1.contiguous_offsets() {
            Some(v) => v,
            None => candle_core::bail!("ncm_bmm: lhs must be contiguous"),
        };
        let (b_start, _) = match l2.contiguous_offsets() {
            Some(v) => v,
            None => candle_core::bail!("ncm_bmm: rhs must be contiguous"),
        };
        let a_dims = l1.dims();
        let b_dims = l2.dims();
        let (batch, heads, m, k) = (a_dims[0], a_dims[1], a_dims[2], a_dims[3]);
        let n = if self.transposed_rhs {
            b_dims[2]
        } else {
            b_dims[3]
        };

        let a = &a[a_start..];
        let b = &b[b_start..];
        let mut dst = vec![0f32; batch * heads * m * n];

        use rayon::prelude::*;
        let a_stride = m * k;
        let b_stride = if self.transposed_rhs { n * k } else { k * n };
        dst.par_chunks_mut(m * n)
            .enumerate()
            .for_each(|(task, out)| {
                let lhs = &a[task * a_stride..task * a_stride + a_stride];
                let rhs = &b[task * b_stride..task * b_stride + b_stride];
                // row-major (m, n) destination, row-major (m, k) lhs
                let (dst_cs, dst_rs) = (1isize, n as isize);
                let (lhs_cs, lhs_rs) = (1isize, k as isize);
                let (rhs_cs, rhs_rs) = if self.transposed_rhs {
                    // logical (k, n) matrix stored as (n, k)
                    (k as isize, 1isize)
                } else {
                    (1isize, n as isize)
                };
                unsafe {
                    gemm::gemm(
                        m,
                        n,
                        k,
                        out.as_mut_ptr(),
                        dst_cs,
                        dst_rs,
                        false,
                        lhs.as_ptr(),
                        lhs_cs,
                        lhs_rs,
                        rhs.as_ptr(),
                        rhs_cs,
                        rhs_rs,
                        0f32,
                        1f32,
                        false,
                        false,
                        false,
                        gemm::Parallelism::None,
                    );
                }
            });

        Ok((
            CpuStorage::F32(dst),
            Shape::from_dims(&[batch, heads, m, n]),
        ))
    }
}

/// `(B,H,M,K) @ (B,H,K,N)` or `(B,H,M,K) @ (B,H,N,K)^T`.
///
/// Returns `None` when the inputs are not f32/4-D/contiguous, so the caller can
/// fall back to `Tensor::matmul`.
pub fn try_bmm(a: &Tensor, b: &Tensor, transposed_rhs: bool) -> Option<Result<Tensor>> {
    // opt-in: `NCM_BMM=1` (see the module docs for the measurements)
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ENABLED.get_or_init(|| std::env::var("NCM_BMM").is_ok()) {
        return None;
    }
    bmm(a, b, transposed_rhs)
}

/// Shape/dtype checks + dispatch, without the environment switch (used by tests).
pub fn bmm(a: &Tensor, b: &Tensor, transposed_rhs: bool) -> Option<Result<Tensor>> {
    if a.dtype() != DType::F32 || b.dtype() != DType::F32 {
        return None;
    }
    if a.rank() != 4 || b.rank() != 4 {
        return None;
    }
    if !a.is_contiguous() || !b.is_contiguous() {
        return None;
    }
    let (ab, ah, am, ak) = match a.dims4() {
        Ok(v) => v,
        Err(_) => return None,
    };
    let (bb, bh, b1, b2) = match b.dims4() {
        Ok(v) => v,
        Err(_) => return None,
    };
    if ab != bb || ah != bh {
        return None;
    }
    // transposed rhs is stored as (B, H, N, K), plain rhs as (B, H, K, N)
    let ok = if transposed_rhs {
        b2 == ak && b1 > 0
    } else {
        b1 == ak && b2 > 0
    };
    if !ok || am == 0 || b1 == 0 {
        return None;
    }
    Some(a.apply_op2_no_bwd(b, &BatchedMatMul { transposed_rhs }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_naive_matmul() {
        let dev = Device::Cpu;
        let (bb, hh, m, k, n) = (3usize, 2usize, 5usize, 4usize, 6usize);
        let a: Vec<f32> = (0..bb * hh * m * k)
            .map(|i| (i as f32 * 0.01).sin())
            .collect();
        let b: Vec<f32> = (0..bb * hh * k * n)
            .map(|i| (i as f32 * 0.02).cos())
            .collect();
        let at = Tensor::from_vec(a, (bb, hh, m, k), &dev).unwrap();
        let bt = Tensor::from_vec(b, (bb, hh, k, n), &dev).unwrap();
        let max_diff = |x: &Tensor, y: &Tensor| -> f32 {
            let a = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let b = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            assert_eq!(a.len(), b.len());
            a.iter()
                .zip(b.iter())
                .map(|(p, q)| (p - q).abs())
                .fold(0f32, f32::max)
        };

        let fast = bmm(&at, &bt, false).unwrap().unwrap();
        let slow = at.matmul(&bt).unwrap();
        assert_eq!(fast.dims(), slow.dims());
        let d = max_diff(&fast, &slow);
        assert!(d < 1e-5, "max diff {d}");

        let bt_t = bt.transpose(2, 3).unwrap().contiguous().unwrap();
        let fast_t = bmm(&at, &bt_t, true).unwrap().unwrap();
        let slow_t = at.matmul(&bt_t.transpose(2, 3).unwrap()).unwrap();
        let d = max_diff(&fast_t, &slow_t);
        assert!(d < 1e-5, "max diff transposed {d}");
    }

    #[test]
    fn falls_back_on_unsupported_inputs() {
        let dev = Device::Cpu;
        let a = Tensor::zeros((2, 2, 3, 4), DType::F64, &dev).unwrap();
        let b = Tensor::zeros((2, 2, 4, 5), DType::F64, &dev).unwrap();
        assert!(bmm(&a, &b, false).is_none());
        let a = Tensor::zeros((2, 2, 3, 4), DType::F32, &dev).unwrap();
        let b = Tensor::zeros((2, 2, 4, 5), DType::F32, &dev).unwrap();
        assert!(bmm(&a, &b, false).is_some());
    }
}
