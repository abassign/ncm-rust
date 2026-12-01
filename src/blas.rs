//! Optional dynamic-BLAS backend (`--features openblas`).
//!
//! `candle`'s default CPU matmul uses the portable `gemm` crate.  With this
//! feature the projections (`ops::linear` / `ops::matmul_right`, which are most
//! of the FLOPs) are dispatched to the system `libopenblas` through CBLAS —
//! blocked micro-kernels plus its own threading, i.e. the same class of kernels
//! PyTorch-class runtimes use on CPU.
//!
//! The feature is **opt-in** so the default build has no native dependency:
//! `cargo build --release --features openblas` needs `libopenblas-dev` at link
//! time and `libopenblas.so.0` at run time (Debian/Ubuntu: `libopenblas0`).
//!
//! Implementation notes
//! * the matmul is a `CustomOp2`, so the operands are borrowed straight from
//!   candle's storage (no `to_vec` copy of the weights per call);
//! * the weight keeps its checkpoint layout `(out, in)`: we ask CBLAS for a
//!   *transposed* right-hand side (`transb=Trans`, `ldb=in`) instead of
//!   transposing it on every call;
//! * anything that is not f32/2-D/contiguous returns `None` and the caller
//!   falls back to candle, so correctness never depends on this module.

use candle_core::{Result, Tensor};

/// `x @ w^T` for `x: (rows, in)` and `w: (out, in)` (checkpoint layout).
pub fn linear_f32(x: &Tensor, w: &Tensor) -> Option<Result<Tensor>> {
    #[cfg(feature = "openblas")]
    {
        return imp::matmul(x, w, true);
    }
    #[cfg(not(feature = "openblas"))]
    {
        let _ = (x, w);
        None
    }
}

/// `x @ w` for `x: (rows, in)` and `w: (in, out)` (e.g. a codebook matrix).
pub fn matmul_f32(x: &Tensor, w: &Tensor) -> Option<Result<Tensor>> {
    #[cfg(feature = "openblas")]
    {
        return imp::matmul(x, w, false);
    }
    #[cfg(not(feature = "openblas"))]
    {
        let _ = (x, w);
        None
    }
}

#[cfg(feature = "openblas")]
mod imp {
    use candle_core::{CpuStorage, CustomOp2, DType, Layout, Result, Shape, Tensor};

    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;

    #[link(name = "openblas")]
    extern "C" {
        fn cblas_sgemm(
            layout: i32,
            transa: i32,
            transb: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    struct BlasMatmul {
        transposed_rhs: bool,
    }

    impl CustomOp2 for BlasMatmul {
        fn name(&self) -> &'static str {
            "ncm_blas_matmul"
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
            let (a_off, _) = match l1.contiguous_offsets() {
                Some(v) => v,
                None => candle_core::bail!("blas_matmul: lhs must be contiguous"),
            };
            let (b_off, _) = match l2.contiguous_offsets() {
                Some(v) => v,
                None => candle_core::bail!("blas_matmul: rhs must be contiguous"),
            };
            let a_dims = l1.dims();
            let b_dims = l2.dims();
            let (rows, k) = (a_dims[0], a_dims[1]);
            let out = if self.transposed_rhs {
                b_dims[0]
            } else {
                b_dims[1]
            };
            if rows == 0 || k == 0 || out == 0 {
                candle_core::bail!("blas_matmul: empty operand");
            }
            // leading dimension of the right-hand side:
            //  - rhs stored as (out, in) and transposed  -> ldb = in
            //  - rhs stored as (in, out), plain           -> ldb = out
            let ldb = if self.transposed_rhs { k } else { out };
            let a = &a[a_off..];
            let b = &b[b_off..];
            let mut c = vec![0f32; rows * out];
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    CBLAS_NO_TRANS,
                    if self.transposed_rhs {
                        CBLAS_TRANS
                    } else {
                        CBLAS_NO_TRANS
                    },
                    rows as i32,
                    out as i32,
                    k as i32,
                    1.0,
                    a.as_ptr(),
                    k as i32,
                    b.as_ptr(),
                    ldb as i32,
                    0.0,
                    c.as_mut_ptr(),
                    out as i32,
                );
            }
            Ok((CpuStorage::F32(c), Shape::from_dims(&[rows, out])))
        }
    }

    pub fn matmul(x: &Tensor, w: &Tensor, transposed_rhs: bool) -> Option<Result<Tensor>> {
        if x.dtype() != DType::F32 || w.dtype() != DType::F32 {
            return None;
        }
        if x.rank() != 2 || w.rank() != 2 || !x.is_contiguous() || !w.is_contiguous() {
            return None;
        }
        let k = x.dims()[1];
        let w_dims = w.dims();
        // rhs is (out, in) when transposed, (in, out) otherwise
        let ok = if transposed_rhs {
            w_dims[1] == k
        } else {
            w_dims[0] == k
        };
        if !ok || w_dims[0] == 0 || w_dims[1] == 0 {
            return None;
        }
        Some(x.apply_op2_no_bwd(w, &BlasMatmul { transposed_rhs }))
    }
}

#[cfg(all(test, feature = "openblas"))]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn matches_candle_matmul() {
        let dev = Device::Cpu;
        let (m, k, n) = (7usize, 5usize, 9usize);
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.03).sin()).collect();
        let w: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.05).cos()).collect();
        let at = Tensor::from_vec(a, (m, k), &dev).unwrap();
        let wt = Tensor::from_vec(w, (n, k), &dev).unwrap();
        let fast = linear_f32(&at, &wt).unwrap().unwrap();
        let slow = ops_linear(&at, &wt);
        let d = max_diff(&fast, &slow);
        assert!(d < 1e-5, "max diff {d}");

        // plain rhs: (m, k) @ (k, n), ldb = n
        let wn: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.07).sin()).collect();
        let wnt = Tensor::from_vec(wn, (k, n), &dev).unwrap();
        let fast = matmul_f32(&at, &wnt).unwrap().unwrap();
        let slow = at.matmul(&wnt).unwrap();
        let d = max_diff(&fast, &slow);
        assert!(d < 1e-5, "max diff plain rhs {d}");
    }

    fn ops_linear(x: &Tensor, w: &Tensor) -> Tensor {
        x.matmul(&w.transpose(0, 1).unwrap()).unwrap()
    }

    fn max_diff(x: &Tensor, y: &Tensor) -> f32 {
        let a = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(p, q)| (p - q).abs())
            .fold(0f32, f32::max)
    }
}

#[cfg(all(test, feature = "openblas"))]
mod throughput {
    use super::*;
    use candle_core::{Device, Tensor};
    use std::time::Instant;

    /// Direct GEMM comparison: throughput of both backends on the shapes of the
    /// model (rows = batch x level positions, K=512, N=2048).
    #[test]
    fn gemm_rate() {
        let dev = Device::Cpu;
        for rows in [64usize, 384, 1856, 5696] {
            let (k, n) = (512usize, 2048usize);
            let x: Vec<f32> = (0..rows * k).map(|i| (i as f32 * 0.001).sin()).collect();
            let w: Vec<f32> = (0..n * k).map(|i| (i as f32 * 0.002).cos()).collect();
            let xt = Tensor::from_vec(x, (rows, k), &dev).unwrap();
            let wt = Tensor::from_vec(w, (n, k), &dev).unwrap();
            let flops = 2.0 * rows as f64 * k as f64 * n as f64;

            let t = Instant::now();
            for _ in 0..5 {
                let _ = linear_f32(&xt, &wt).unwrap().unwrap();
            }
            let blas = t.elapsed().as_secs_f64() / 5.0;

            let t = Instant::now();
            let wt_t = wt.transpose(0, 1).unwrap().contiguous().unwrap();
            for _ in 0..5 {
                let _ = xt.matmul(&wt_t).unwrap();
            }
            let gemm = t.elapsed().as_secs_f64() / 5.0;
            println!(
                "rows {rows:>5}: openblas {:6.1} GFLOPS ({:.1} ms) | candle gemm {:6.1} GFLOPS ({:.1} ms)",
                flops / blas / 1e9,
                blas * 1e3,
                flops / gemm / 1e9,
                gemm * 1e3
            );
        }
    }
}
