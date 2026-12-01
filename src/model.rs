//! Rust port of the NCM inference stack:
//!
//! * `models/vae.rs`       -> [`VqVae`] encoder / decoder blocks
//! * `models/quant.py`     -> multiscale residual VQ (codebooks, quant_resi, learned L1 resampling)
//! * `models/next_concept.py` -> [`Generator`] (coarse-to-fine transformer)
//!
//! Only the architecture used by the released TinyStories checkpoint is
//! implemented; anything else is rejected explicitly instead of guessed.

use anyhow::{bail, Context, Result};
use candle_core::{DType, Tensor};
use rand::Rng;

use crate::config::{GenerationSettings, ModelConfig, QuantResiConfig, VqVaeConfig};
use crate::ops;
use crate::pt::TensorFile;

const LN_EPS: f64 = 1e-6;

/// Nano-secondi spesi nelle parti del blocco, per `NCM_PROFILE=2`.
pub static PROF_ATTN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_MLP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_REST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_QKV_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_HEADS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_NORMROPE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_SDPA_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static PROF_OUT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn prof_on() -> bool {
    std::env::var("NCM_PROFILE")
        .map(|v| v == "2")
        .unwrap_or(false)
}

fn prof_add(counter: &std::sync::atomic::AtomicU64, d: std::time::Duration) {
    counter.fetch_add(d.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

// ---------------------------------------------------------------------------
// transformer block (models/common.py + models/vae.py, shared layout)
// ---------------------------------------------------------------------------

pub struct Block {
    ln1_w: Tensor,
    ln1_b: Option<Tensor>,
    c_attn_w: Tensor,
    c_attn_b: Option<Tensor>,
    c_proj_w: Tensor,
    c_proj_b: Option<Tensor>,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    ln2_w: Tensor,
    ln2_b: Option<Tensor>,
    fc_w: Tensor,
    fc_b: Option<Tensor>,
    out_w: Tensor,
    out_b: Option<Tensor>,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    n_embd: usize,
}

impl Block {
    #[allow(clippy::too_many_arguments)]
    fn load(
        tf: &TensorFile,
        prefix: &str,
        n_embd: usize,
        n_head: usize,
        n_kv_head: usize,
        bias: bool,
        qk_norm: bool,
        mlp_hidden: usize,
    ) -> Result<Self> {
        let head_dim = n_embd / n_head;
        let kv_dim = n_kv_head * head_dim;
        let get_opt = |name: String, shape: &[usize]| -> Result<Option<Tensor>> {
            if bias {
                Ok(Some(tf.get_shaped(&name, shape)?.clone()))
            } else {
                Ok(None)
            }
        };
        let (q_norm, k_norm) = if qk_norm {
            (
                Some(
                    tf.get_shaped(&format!("{prefix}.attn.q_norm.weight"), &[head_dim])?
                        .clone(),
                ),
                Some(
                    tf.get_shaped(&format!("{prefix}.attn.k_norm.weight"), &[head_dim])?
                        .clone(),
                ),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            ln1_w: tf
                .get_shaped(&format!("{prefix}.ln_1.weight"), &[n_embd])?
                .clone(),
            ln1_b: get_opt(format!("{prefix}.ln_1.bias"), &[n_embd])?,
            c_attn_w: tf
                .get_shaped(
                    &format!("{prefix}.attn.c_attn.weight"),
                    &[n_embd + 2 * kv_dim, n_embd],
                )?
                .clone(),
            c_attn_b: get_opt(format!("{prefix}.attn.c_attn.bias"), &[n_embd + 2 * kv_dim])?,
            c_proj_w: tf
                .get_shaped(&format!("{prefix}.attn.c_proj.weight"), &[n_embd, n_embd])?
                .clone(),
            c_proj_b: get_opt(format!("{prefix}.attn.c_proj.bias"), &[n_embd])?,
            q_norm,
            k_norm,
            ln2_w: tf
                .get_shaped(&format!("{prefix}.ln_2.weight"), &[n_embd])?
                .clone(),
            ln2_b: get_opt(format!("{prefix}.ln_2.bias"), &[n_embd])?,
            fc_w: tf
                .get_shaped(&format!("{prefix}.mlp.c_fc.weight"), &[mlp_hidden, n_embd])?
                .clone(),
            fc_b: get_opt(format!("{prefix}.mlp.c_fc.bias"), &[mlp_hidden])?,
            out_w: tf
                .get_shaped(
                    &format!("{prefix}.mlp.c_proj.weight"),
                    &[n_embd, mlp_hidden],
                )?
                .clone(),
            out_b: get_opt(format!("{prefix}.mlp.c_proj.bias"), &[n_embd])?,
            n_head,
            n_kv_head,
            head_dim,
            n_embd,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        rope: Option<(&Tensor, &Tensor, Option<&Tensor>)>,
        past_kv: Option<&(Tensor, Tensor)>,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let (b, t, c) = x.dims3()?;
        if c != self.n_embd {
            bail!("block: expected {} features, got {c}", self.n_embd);
        }
        let prof = prof_on();
        let t_block = std::time::Instant::now();
        let normed = ops::layer_norm(x, &self.ln1_w, self.ln1_b.as_ref(), LN_EPS)?;
        let qkv = ops::linear(&normed, &self.c_attn_w, self.c_attn_b.as_ref())?;
        let t_qkv = t_block.elapsed();
        let kv_dim = self.n_kv_head * self.head_dim;
        let q = qkv.narrow(2, 0, self.n_embd)?;
        let k = qkv.narrow(2, self.n_embd, kv_dim)?;
        let v = qkv.narrow(2, self.n_embd + kv_dim, kv_dim)?;
        let (h, d) = (self.n_head, self.head_dim);
        let mut q = q.reshape((b, t, h, d))?.transpose(1, 2)?.contiguous()?;
        let k = k
            .reshape((b, t, self.n_kv_head, d))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = v
            .reshape((b, t, self.n_kv_head, d))?
            .transpose(1, 2)?
            .contiguous()?;
        // GQA: `repeat_interleave` K/V heads when n_kv_heads < n_head
        let (mut k, v) = if self.n_kv_head != self.n_head {
            let rep = self.n_head / self.n_kv_head;
            let expand = |t: &Tensor| -> Result<Tensor> {
                let (b, nkv, len, hd) = t.dims4()?;
                let t = t.reshape((b, nkv, 1, len, hd))?;
                let t = t.broadcast_as((b, nkv, rep, len, hd))?;
                Ok(t.reshape((b, nkv * rep, len, hd))?)
            };
            (expand(&k)?, expand(&v)?)
        } else {
            (k, v)
        };
        let t_heads = t_block.elapsed();
        // rms-norm (QK-norm) + RoPE: one fused parallel pass when both are on,
        // otherwise the classic two-step path
        let mut fused_norm_rope = false;
        if let (Some((_, _, Some(table))), Some(qw), Some(kw)) = (rope, &self.q_norm, &self.k_norm)
        {
            let qn = crate::fastops::qk_norm_rope(&q, table, qw);
            let kn = crate::fastops::qk_norm_rope(&k, table, kw);
            if let (Some(qn), Some(kn)) = (qn, kn) {
                q = qn?;
                k = kn?;
                fused_norm_rope = true;
            }
        }
        if !fused_norm_rope {
            if let Some(w) = &self.q_norm {
                q = ops::rms_norm(&q, w, 1e-6)?;
            }
            if let Some(w) = &self.k_norm {
                k = ops::rms_norm(&k, w, 1e-6)?;
            }
            if let Some((cos, sin, _)) = rope {
                q = ops::apply_rope(&q, cos, sin)?;
                k = ops::apply_rope(&k, cos, sin)?;
            }
        }
        let t_normrope = t_block.elapsed();
        let new_kv = (k.clone(), v.clone());
        let (k_all, v_all) = match past_kv {
            Some((pk, pv)) => (Tensor::cat(&[pk, &k], 2)?, Tensor::cat(&[pv, &v], 2)?),
            None => (k, v),
        };
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let y = ops::sdpa(&q, &k_all, &v_all, mask, scale)?;
        let t_sdpa = t_block.elapsed();
        let y = y
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, self.n_embd))?;
        let y = ops::linear(&y, &self.c_proj_w, self.c_proj_b.as_ref())?;
        let t_attn = t_block.elapsed();
        let x = x.add(&y)?;
        let t_mlp0 = std::time::Instant::now();
        let h2 = ops::layer_norm(&x, &self.ln2_w, self.ln2_b.as_ref(), LN_EPS)?;
        let h2 = ops::linear(&h2, &self.fc_w, self.fc_b.as_ref())?;
        let h2 = crate::fastops::gelu_erf(&h2)?;
        let h2 = ops::linear(&h2, &self.out_w, self.out_b.as_ref())?;
        let out = x.add(&h2)?;
        if prof {
            let t_mlp = t_mlp0.elapsed();
            prof_add(&PROF_MLP_NS, t_mlp);
            prof_add(&PROF_ATTN_NS, t_attn);
            prof_add(
                &PROF_REST_NS,
                t_block.elapsed().saturating_sub(t_attn + t_mlp),
            );
            prof_add(&PROF_QKV_NS, t_qkv);
            prof_add(&PROF_HEADS_NS, t_heads.saturating_sub(t_qkv));
            prof_add(&PROF_NORMROPE_NS, t_normrope.saturating_sub(t_heads));
            prof_add(&PROF_SDPA_NS, t_sdpa.saturating_sub(t_normrope));
            prof_add(&PROF_OUT_NS, t_attn.saturating_sub(t_sdpa));
        }
        Ok((out, Some(new_kv)))
    }
}

// ---------------------------------------------------------------------------
// multiscale residual VQ-VAE tokenizer
// ---------------------------------------------------------------------------

pub struct VqVae {
    pub levels: Vec<usize>,
    pub embed_dim: usize,
    #[allow(dead_code)]
    pub vocab_sizes: Vec<usize>,
    pub context_length: usize,

    enc_wte: Tensor,
    enc_wpe: Option<Tensor>,
    pre_quant_groups: Option<usize>,

    embeddings: Vec<Tensor>,
    /// `Phi` blend conv per level (`quant_resi[i]`), or `None` for identity.
    quant_resi: Vec<Option<(Tensor, Tensor)>>,
    up_l1: Vec<(Tensor, Tensor)>,
    down_l1: Vec<(Tensor, Tensor)>,
    learned_l1: bool,
    learned_all: bool,

    /// `full -> levels[k]` (area) and `levels[k] -> full` (linear), per level.
    area_mats: Vec<Option<Tensor>>,
    lin_mats: Vec<Option<Tensor>>,
    dec_blocks: Vec<Block>,
    dec_lnf_w: Tensor,
    dec_lnf_b: Option<Tensor>,
    dec_out_w: Tensor,
    dec_pos: Option<Tensor>,
}

/// Interpolation matrices: one matmul instead of hundreds of micro-ops per
/// level.  `area`: `out[o] = mean(x[floor(o*in/out) .. ceil((o+1)*in/out)])`
/// (PyTorch `mode="area"`).  `linear`: `mode="linear"`, `align_corners=False`.
fn area_matrix(in_len: usize, out_len: usize) -> Result<Tensor> {
    let mut m = vec![0f32; in_len * out_len];
    for o in 0..out_len {
        let start = o * in_len / out_len;
        let end = ((o + 1) * in_len).div_ceil(out_len).min(in_len);
        if end > start {
            let w = 1.0 / (end - start) as f32;
            for r in start..end {
                m[r * out_len + o] = w;
            }
        }
    }
    Ok(Tensor::from_vec(
        m,
        (in_len, out_len),
        &candle_core::Device::Cpu,
    )?)
}

fn linear_matrix(in_len: usize, out_len: usize) -> Result<Tensor> {
    let mut m = vec![0f32; in_len * out_len];
    let scale = in_len as f64 / out_len as f64;
    for o in 0..out_len {
        let src = ((o as f64 + 0.5) * scale - 0.5).clamp(0.0, (in_len - 1) as f64);
        let lo = src.floor() as usize;
        let frac = src - lo as f64;
        let hi = (lo + 1).min(in_len - 1);
        m[lo * out_len + o] += (1.0 - frac) as f32;
        m[hi * out_len + o] += frac as f32;
    }
    Ok(Tensor::from_vec(
        m,
        (in_len, out_len),
        &candle_core::Device::Cpu,
    )?)
}

/// `(B, L, C)` -> `(B, out, C)` through a precomputed `(L, out)` matrix.
fn resample(x: &Tensor, matrix: &Tensor) -> Result<Tensor> {
    let (b, l, c) = x.dims3()?;
    if matrix.dims()[0] != l {
        bail!("resample matrix expects {l} rows, has {}", matrix.dims()[0]);
    }
    let out_len = matrix.dims()[1];
    let flat = x.transpose(1, 2)?.contiguous()?.reshape((b * c, l))?;
    let y = flat.broadcast_matmul(matrix)?;
    Ok(y.reshape((b, c, out_len))?.transpose(1, 2)?.contiguous()?)
}

fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    if n == 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f64;
    (0..n)
        .map(|i| {
            if i == n - 1 {
                stop
            } else {
                start + step * i as f64
            }
        })
        .collect()
}

/// `PhiNonShared.__getitem__` / `PhiPartiallyShared.__getitem__` index selection.
fn resi_index(k: usize, at: f64) -> usize {
    let ticks = if k == 4 {
        let s = 1.0 / 3.0 / k as f64;
        linspace(s, 1.0 - s, k)
    } else {
        let s = 1.0 / 2.0 / k as f64;
        linspace(s, 1.0 - s, k)
    };
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, t) in ticks.iter().enumerate() {
        let d = (t - at).abs();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best
}

fn plan_cascade_strides(total_stride: usize, base: usize) -> Vec<usize> {
    let mut s = total_stride;
    let mut strides = Vec::new();
    while s > 1 {
        let mut f = base.min(s);
        while f > 1 && s % f != 0 {
            f -= 1;
        }
        if f <= 1 {
            strides.push(s);
            s = 1;
        } else {
            strides.push(f);
            s /= f;
        }
    }
    if strides.is_empty() {
        strides.push(1);
    }
    strides
}

fn ratio_value(cfg: &QuantResiConfig, n: usize) -> Result<Vec<f64>> {
    match &cfg.ratio {
        serde_yaml::Value::Number(num) => {
            let v = num.as_f64().context("quant_resi.ratio")?;
            Ok(vec![v; n])
        }
        serde_yaml::Value::Sequence(seq) => {
            if seq.len() != n {
                bail!("quant_resi.ratio list must have {n} entries");
            }
            seq.iter()
                .map(|v| v.as_f64().context("quant_resi.ratio entry"))
                .collect()
        }
        other => bail!("unsupported quant_resi.ratio {other:?}"),
    }
}

impl VqVae {
    pub fn load(tf: &TensorFile, cfg: &VqVaeConfig) -> Result<Self> {
        let levels = cfg
            .vector_quantizer_config
            .levels
            .manual_levels
            .clone()
            .context("only `levels.use_manual_levels` codecs are supported")?;
        if levels.len() != cfg.vqvae_vocab_size.len() {
            bail!("vqvae_vocab_size and levels length mismatch");
        }
        if cfg.compression_factor != 1 {
            bail!("compression_factor != 1 is not implemented");
        }
        if cfg.enc_layers.unwrap_or(0) != 0 {
            bail!("encoder attention layers (enc_layers>0) are not implemented");
        }
        if cfg.dec_layers.unwrap_or(1) != 1 {
            bail!("dec_layers != 1 is not implemented");
        }
        if cfg.enc_positional == Some(false) {
            bail!("enc_positional=false is not implemented");
        }
        if cfg.dec_positional == Some(true) {
            bail!("dec_positional=true is not implemented");
        }
        if cfg.pre_quant_dropout.unwrap_or(0.0) != 0.0 {
            bail!("pre_quant_dropout is a training-only feature");
        }
        if let Some(t) = &cfg.pre_quant_norm_type {
            if t != "group" {
                bail!("pre_quant_norm_type={t} is not implemented");
            }
        }
        let vq = &cfg.vector_quantizer_config;
        if vq.clss != "multiscale_residual_vector_quantizer" {
            bail!("unsupported vector quantizer {}", vq.clss);
        }
        if vq.learned_all_sampling {
            bail!("learned_all_sampling is not implemented");
        }
        if vq.learned_l1_cascade_norm || vq.learned_l1_cascade_norm_final {
            bail!("cascade normalisation is not implemented");
        }

        let d = cfg.embed_dim;
        let n_heads = cfg.n_layers;

        let enc_wte = tf
            .get_shaped("model.encoder.wte.weight", &[cfg.in_vocab_size, d])?
            .clone();
        let enc_wpe = if cfg.enc_positional == Some(false) {
            None
        } else {
            Some(
                tf.get_shaped("model.encoder.wpe.weight", &[cfg.context_length, d])?
                    .clone(),
            )
        };

        let mut embeddings = Vec::with_capacity(levels.len());
        for (i, v) in cfg.vqvae_vocab_size.iter().enumerate() {
            embeddings.push(
                tf.get_shaped(&format!("model.vq.embeddings.{i}.weight"), &[*v, d])?
                    .clone(),
            );
        }

        // quantitative residual blends
        let mut quant_resi = Vec::new();
        match &vq.quant_resi {
            None => quant_resi = vec![None; levels.len()],
            Some(qr) if !qr.enabled => quant_resi = vec![None; levels.len()],
            Some(qr) => {
                if qr.learnable_ratio {
                    bail!("quant_resi.learnable_ratio is not implemented");
                }
                if qr.arch != "blend" {
                    bail!("quant_resi.arch={} is not implemented", qr.arch);
                }
                let ratios = ratio_value(qr, levels.len())?;
                match qr.share_mode {
                    0 => {
                        for (i, r) in ratios.iter().enumerate() {
                            if r.abs() <= 1e-6 {
                                quant_resi.push(None);
                            } else {
                                quant_resi.push(Some((
                                    tf.get_shaped(
                                        &format!("model.vq.quant_resi.{i}.weight"),
                                        &[d, d, qr.kernel_size],
                                    )?
                                    .clone(),
                                    tf.get_shaped(&format!("model.vq.quant_resi.{i}.bias"), &[d])?
                                        .clone(),
                                )));
                            }
                        }
                    }
                    mode => bail!("quant_resi.share_mode={mode} is not implemented"),
                }
            }
        }

        // learned first-level resampling (cascade of strided conv / conv-transpose)
        let mut up_l1 = Vec::new();
        let mut down_l1 = Vec::new();
        if vq.learned_l1_sampling {
            let total = levels[levels.len() - 1] / levels[0];
            if levels[levels.len() - 1] % levels[0] != 0 {
                bail!("learned_l1_sampling needs levels[-1] divisible by levels[0]");
            }
            let down_strides = plan_cascade_strides(total, vq.learned_l1_cascade_base);
            let mut up_strides = down_strides.clone();
            up_strides.reverse();
            if !vq.learned_l1_cascade {
                if down_strides.len() != 1 {
                    bail!("non-cascade learned_l1_sampling expects a single stride");
                }
            }
            for (i, s) in down_strides.iter().enumerate() {
                down_l1.push((
                    tf.get_shaped(&format!("model.vq.learned_down_l1.{i}.weight"), &[d, d, *s])?
                        .clone(),
                    tf.get_shaped(&format!("model.vq.learned_down_l1.{i}.bias"), &[d])?
                        .clone(),
                ));
            }
            for (i, s) in up_strides.iter().enumerate() {
                up_l1.push((
                    tf.get_shaped(&format!("model.vq.learned_up_l1.{i}.weight"), &[d, d, *s])?
                        .clone(),
                    tf.get_shaped(&format!("model.vq.learned_up_l1.{i}.bias"), &[d])?
                        .clone(),
                ));
            }
        }

        // interpolation matrices (replaces the per-position interpolation loops)
        let full = *levels.last().unwrap();
        let mut area_mats = Vec::with_capacity(levels.len());
        let mut lin_mats = Vec::with_capacity(levels.len());
        for (k, len) in levels.iter().enumerate() {
            area_mats.push(Some(area_matrix(full, *len)?));
            lin_mats.push(if k == levels.len() - 1 {
                None
            } else {
                Some(linear_matrix(*len, full)?)
            });
        }

        // decoder
        let mut dec_blocks = Vec::new();
        let mlp_hidden = 4 * d;
        dec_blocks.push(Block::load(
            tf,
            "model.decoder.middle_block",
            d,
            n_heads,
            n_heads,
            true,
            cfg.use_qk_norm,
            mlp_hidden,
        )?);
        let dec_lnf_w = tf.get_shaped("model.decoder.ln_f.weight", &[d])?.clone();
        let dec_lnf_b = tf.optional("model.decoder.ln_f.bias").cloned();
        let dec_out_w = tf
            .get_shaped("model.decoder.output_layer.weight", &[cfg.in_vocab_size, d])?
            .clone();
        let dec_pos = None;

        Ok(Self {
            levels,
            embed_dim: d,
            vocab_sizes: cfg.vqvae_vocab_size.clone(),
            context_length: cfg.context_length,
            enc_wte,
            enc_wpe,
            pre_quant_groups: cfg.pre_quant_groupnorm,
            embeddings,
            quant_resi,
            up_l1,
            down_l1,
            learned_l1: vq.learned_l1_sampling,
            learned_all: vq.learned_all_sampling,
            area_mats,
            lin_mats,
            dec_blocks,
            dec_lnf_w,
            dec_lnf_b,
            dec_out_w,
            dec_pos,
        })
    }

    /// `Encoder` with `raw_token_prefix` semantics: embedding lookup only.
    pub fn raw_token_embed(&self, ids: &Tensor) -> Result<Tensor> {
        let device = ids.device();
        ops::embed(&self.enc_wte, ids, device)
    }

    /// `VQVAE.encode_z`: wte + wpe (+ group norm).
    pub fn encode_z(&self, ids: &Tensor) -> Result<Tensor> {
        let (_, l) = ids.dims2()?;
        let device = ids.device();
        let mut x = ops::embed(&self.enc_wte, ids, device)?;
        if let Some(wpe) = &self.enc_wpe {
            if l > wpe.dims()[0] {
                bail!(
                    "prompt of {l} tokens exceeds the codec context of {}",
                    wpe.dims()[0]
                );
            }
            let pos = (0..l as u32).collect::<Vec<u32>>();
            let pos = Tensor::from_vec(pos, (1, l), device)?;
            x = x.add(&ops::embed(wpe, &pos, device)?)?;
        }
        if let Some(g) = self.pre_quant_groups {
            let z = x.transpose(1, 2)?.contiguous()?;
            let z = ops::group_norm(&z, g, 1e-5)?;
            x = z.transpose(1, 2)?.contiguous()?;
        }
        Ok(x)
    }

    /// `_up_to_full`: learned cascade for level 0, linear interpolation above.
    pub fn up_to_full(&self, q: &Tensor, level: usize) -> Result<Tensor> {
        if level == 0 && self.learned_l1 {
            let mut h = q.transpose(1, 2)?.contiguous()?;
            for (w, b) in self.up_l1.iter() {
                let stride = w.dims()[2];
                h = ops::conv_transpose1d(&h, w, Some(b), stride)?;
            }
            return Ok(h.transpose(1, 2)?.contiguous()?);
        }
        match &self.lin_mats[level] {
            // `resample` works on (B, L, C)
            Some(matrix) => resample(q, matrix),
            None => bail!("no upsampling matrix for level {level}"),
        }
    }

    /// `z_hat` (full length) downsampled to `levels[k]` with area pooling.
    fn downsample(&self, z_hat: &Tensor, k: usize) -> Result<Tensor> {
        match &self.area_mats[k] {
            Some(matrix) => resample(z_hat, matrix),
            None => Ok(z_hat.clone()),
        }
    }

    pub fn apply_quant_resi(&self, h: &Tensor, level: usize) -> Result<Tensor> {
        let k = self.levels.len();
        let at = level as f64 / (k.saturating_sub(1)).max(1) as f64;
        let idx = resi_index(k, at);
        let Some((w, b)) = &self.quant_resi[idx] else {
            return Ok(h.clone());
        };
        // Phi: h * (1 - r) + conv(h) * r, with r = 0.5 for the released codecs.
        let r = 0.5f64;
        let h_bcl = h.transpose(1, 2)?.contiguous()?;
        let conv = ops::conv1d(&h_bcl, w, Some(b), w.dims()[2] / 2, 1)?;
        let blended = h_bcl.affine(1.0 - r, 0.0)?.add(&conv.affine(r, 0.0)?)?;
        Ok(blended.transpose(1, 2)?.contiguous()?)
    }

    /// `get_next_autoregressive_input`: accumulate a level and downsample with area pooling.
    pub fn next_autoregressive_input(
        &self,
        level_idx: usize,
        z_hat: &mut Tensor,
        z_q_level: &Tensor,
    ) -> Result<Tensor> {
        let n = self.levels.len();
        if level_idx != n - 1 {
            let up = self.up_to_full(z_q_level, level_idx)?;
            let up = self.apply_quant_resi(&up, level_idx)?;
            *z_hat = z_hat.add(&up)?;
            Ok(self.downsample(z_hat, level_idx + 1)?)
        } else {
            let q = self.apply_quant_resi(z_q_level, level_idx)?;
            *z_hat = z_hat.add(&q)?;
            Ok(z_hat.clone())
        }
    }

    /// `z_to_idx`: encoder output -> concatenated code indices.
    pub fn z_to_idx(&self, z: &Tensor) -> Result<Tensor> {
        let (b, _, c) = z.dims3()?;
        let mut indices = Vec::new();
        let mut z_hat = Tensor::zeros(
            (b, self.levels[self.levels.len() - 1], c),
            DType::F32,
            z.device(),
        )?;
        let mut z_rest = z.clone();
        let n = self.levels.len();
        for i in 0..n {
            let level_len = self.levels[i];
            let flat_input = if i != n - 1 {
                if i == 0 && self.learned_l1 {
                    let mut h = z_rest.transpose(1, 2)?.contiguous()?;
                    for (w, b) in self.down_l1.iter() {
                        let stride = w.dims()[2];
                        h = ops::conv1d(&h, w, Some(b), 0, stride)?;
                    }
                    h.transpose(1, 2)?.contiguous()?
                } else {
                    if self.learned_all {
                        bail!("learned_all_sampling down sampler is not implemented");
                    }
                    let _ = level_len;
                    self.downsample(&z_rest, i)?
                }
            } else {
                z_rest.clone()
            };
            let idx = nearest_code(&self.embeddings[i], &flat_input)?;
            let q = ops::embed(&self.embeddings[i], &idx, z.device())?;
            let quantized = if i != n - 1 {
                let up = self.up_to_full(&q, i)?;
                self.apply_quant_resi(&up, i)?
            } else {
                self.apply_quant_resi(&q, i)?
            };
            z_hat = z_hat.add(&quantized)?;
            z_rest = z_rest.sub(&quantized)?;
            indices.push(idx);
        }
        Ok(Tensor::cat(&indices.iter().collect::<Vec<_>>(), 1)?)
    }

    /// Decoder logits `(B, L, in_vocab)`.
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let mut x = z.clone();
        if let Some(pos) = &self.dec_pos {
            let l = x.dims()[1];
            let p = (0..l as u32).collect::<Vec<u32>>();
            let p = Tensor::from_vec(p, (1, l), x.device())?;
            x = x.add(&ops::embed(pos, &p, x.device())?)?;
        }
        for block in &self.dec_blocks {
            x = block.forward(&x, None, None, None).map(|(x, _)| x)?;
        }
        let x = ops::layer_norm(&x, &self.dec_lnf_w, self.dec_lnf_b.as_ref(), LN_EPS)?;
        ops::linear(&x, &self.dec_out_w, None)
    }

    pub fn decode_ids(&self, z: &Tensor) -> Result<Tensor> {
        let logits = self.decode(z)?;
        Ok(logits.argmax(2)?.to_dtype(DType::U32)?)
    }

    /// `idx_to_z_q`: concatenated code indices -> quantized latent.
    pub fn idx_to_z_q(&self, indices: &Tensor) -> Result<Tensor> {
        let (b, _) = indices.dims2()?;
        let device = indices.device();
        let mut z_hat = Tensor::zeros(
            (b, *self.levels.last().unwrap(), self.embed_dim),
            DType::F32,
            device,
        )?;
        let mut offset = 0usize;
        let n = self.levels.len();
        for level_idx in 0..n {
            let len = self.levels[level_idx];
            let slice = indices.narrow(1, offset, len)?.contiguous()?;
            let q = ops::embed(&self.embeddings[level_idx], &slice, device)?;
            let q = if level_idx != n - 1 {
                self.up_to_full(&q, level_idx)?
            } else {
                q
            };
            let q = self.apply_quant_resi(&q, level_idx)?;
            z_hat = z_hat.add(&q)?;
            offset += len;
        }
        Ok(z_hat)
    }
}

fn nearest_code(table: &Tensor, x: &Tensor) -> Result<Tensor> {
    // argmin over ||x - e||^2, using the same formulation as `_distances`
    let (b, l, c) = x.dims3()?;
    let (_v, d) = table.dims2()?;
    if c != d {
        bail!("codebook dim {d} != latent dim {c}");
    }
    let flat = x.reshape((b * l, c))?;
    let x_sq = flat.sqr()?.sum_keepdim(1)?;
    let e_sq = table.sqr()?.sum(1)?.reshape((1, table.dims()[0]))?;
    let cross = flat.matmul(&table.transpose(0, 1)?.contiguous()?)?;
    let dist = x_sq
        .broadcast_add(&e_sq)?
        .broadcast_sub(&cross.affine(2.0, 0.0)?)?;
    let idx = dist.argmin(1)?.to_dtype(DType::U32)?;
    Ok(idx.reshape((b, l))?)
}

// ---------------------------------------------------------------------------
// next-concept generator
// ---------------------------------------------------------------------------

enum Head {
    /// `_TiedCodebookHead`: `((2 z.E^T - E_sq) / d_scale) * exp(log_inv_T)`
    Tied {
        proj_w: Tensor,
        log_inv_t: f64,
        e: Tensor,
        /// `E_sq / d_scale`
        e_sq_scaled: Tensor,
        /// `2 / d_scale`
        inv_scale: f64,
    },
    /// plain `nn.Linear(n_embd, vocab, bias=untied_head_bias)`
    Linear { w: Tensor, b: Option<Tensor> },
}

impl Head {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Head::Tied {
                proj_w,
                log_inv_t,
                e,
                e_sq_scaled,
                inv_scale,
            } => {
                let z = ops::linear(x, proj_w, None)?;
                let prod = ops::linear(&z, e, None)?;
                let neg_d2 = prod.affine(*inv_scale, 0.0)?.broadcast_sub(e_sq_scaled)?;
                Ok(neg_d2.affine(log_inv_t.exp(), 0.0)?)
            }
            Head::Linear { w, b } => ops::linear(x, w, b.as_ref()),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
}

pub struct Generator {
    wte_w: Tensor,
    wte_b: Option<Tensor>,
    wle: Option<Tensor>,
    blocks: Vec<Block>,
    lnf_w: Tensor,
    lnf_b: Option<Tensor>,
    heads: Vec<Head>,
    /// learned level-0 queries (`query_level0`)
    l0_queries: Option<Tensor>,
    /// per head: (cos, sin) as `(1, 1, P + level_len, head_dim)`
    rope_gen: Vec<(Tensor, Tensor)>,
    /// same tables packed as `[cos | sin]` on the last dim, for the fused
    /// qk-norm + rope kernel
    rope_cs: Vec<Tensor>,
    pub prefix_len: usize,
    pub codec_levels: Vec<usize>,
    pub query_level0: bool,
    lvl_first: usize,
    n_embd: usize,
    prefix_pad_id: Option<i64>,
}

impl Generator {
    pub fn load(tf: &TensorFile, cfg: &ModelConfig, codec: &VqVae) -> Result<Self> {
        if cfg.shared_output_head {
            bail!("shared_output_head is not implemented");
        }
        if cfg.shared_head_mlp {
            bail!("shared_head_mlp is not implemented");
        }
        if cfg.tie_heads_trainable || cfg.tie_heads_bias {
            bail!("trainable / biased tied heads are not implemented");
        }
        if cfg.predict_level0 {
            bail!("predict_level0 (a separate level-0 head) is not implemented");
        }
        if cfg.l0_autoregressive {
            bail!("l0_autoregressive is not implemented");
        }
        if cfg.use_flex_attention {
            bail!("use_flex_attention is not implemented");
        }
        if cfg.use_swiglu || cfg.use_geglu || cfg.use_relu2 {
            bail!("gated/relu2 MLPs are not implemented");
        }
        if cfg.parallel_block || cfg.normformer || cfg.use_layerscale || cfg.use_rezero {
            bail!("parallel/normformer/layerscale/rezero blocks are not implemented");
        }
        if cfg.mlp_ratio.is_some() {
            bail!("mlp_ratio != 4 is not implemented");
        }
        if let Some(ctx) = &cfg.ctx_encoder {
            if ctx.enabled {
                bail!("ctx_encoder is not implemented");
            }
        }
        if let Some(puc) = &cfg.post_upsample_conv {
            if puc.enabled {
                bail!("post_upsample_conv is not implemented");
            }
        }
        if !cfg.use_rope {
            bail!("checkpoints without RoPE are not implemented");
        }
        if cfg.attn_pattern != "block_diagonal" {
            bail!("only attn_pattern=block_diagonal is implemented");
        }
        let query_level0 = cfg.query_level0;
        let lvl_first = if query_level0 { 0 } else { 1 };
        let levels = codec.levels.clone();
        let n_heads = levels.len() - lvl_first;
        if cfg.vocab_size.len() != n_heads {
            bail!(
                "vocab_size has {} entries but the codec has {n_heads} predicted levels",
                cfg.vocab_size.len()
            );
        }
        let n_kv = cfg.n_kv_heads.unwrap_or(cfg.n_head);
        let head_dim = cfg.n_embd / cfg.n_head;
        let device = candle_core::Device::Cpu;

        let wte_w = tf
            .get_shaped(
                "model.transformer.wte.weight",
                &[cfg.n_embd, codec.embed_dim],
            )?
            .clone();
        let wte_b = if cfg.bias {
            Some(
                tf.get_shaped("model.transformer.wte.bias", &[cfg.n_embd])?
                    .clone(),
            )
        } else {
            None
        };
        let wle = if cfg.use_level_encoding {
            Some(
                tf.get_shaped("model.transformer.wle.weight", &[n_heads, cfg.n_embd])?
                    .clone(),
            )
        } else {
            None
        };
        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            blocks.push(Block::load(
                tf,
                &format!("model.transformer.blocks.{i}"),
                cfg.n_embd,
                cfg.n_head,
                n_kv,
                cfg.bias,
                cfg.use_qk_norm,
                4 * cfg.n_embd,
            )?);
        }
        let lnf_w = tf
            .get_shaped("model.transformer.ln_f.weight", &[cfg.n_embd])?
            .clone();
        let lnf_b = if cfg.bias {
            Some(
                tf.get_shaped("model.transformer.ln_f.bias", &[cfg.n_embd])?
                    .clone(),
            )
        } else {
            None
        };

        let mut heads = Vec::with_capacity(n_heads);
        for i in 0..n_heads {
            let vocab = cfg.vocab_size[i];
            if cfg.tie_heads_to_codebook {
                let proj_w = tf
                    .get_shaped(
                        &format!("model.lm_heads.{i}.proj.weight"),
                        &[codec.embed_dim, cfg.n_embd],
                    )?
                    .clone();
                let log_inv_t = tf
                    .get(&format!("model.lm_heads.{i}.log_inv_T"))?
                    .flatten_all()?
                    .to_vec1::<f32>()?[0] as f64;
                let e = codec.embeddings[i + lvl_first].clone();
                let e_sq = e.sqr()?.sum(1)?.to_vec1::<f32>()?;
                let d_scale =
                    (e_sq.iter().map(|v| *v as f64).sum::<f64>() / e_sq.len() as f64).max(1e-12);
                let scaled: Vec<f32> = e_sq.iter().map(|v| (*v as f64 / d_scale) as f32).collect();
                let e_sq_scaled = Tensor::from_vec(scaled, (e.dims()[0],), &device)?;
                heads.push(Head::Tied {
                    proj_w,
                    log_inv_t,
                    e,
                    e_sq_scaled,
                    inv_scale: 2.0 / d_scale,
                });
            } else {
                let w = tf
                    .get_shaped(&format!("model.lm_heads.{i}.weight"), &[vocab, cfg.n_embd])?
                    .clone();
                let b = if cfg.untied_head_bias.unwrap_or(true) {
                    tf.optional(&format!("model.lm_heads.{i}.bias"))
                        .map(|t| t.clone())
                } else {
                    None
                };
                heads.push(Head::Linear { w, b });
            }
        }

        let l0_queries = if query_level0 {
            Some(
                tf.get_shaped("model.l0_queries", &[1, levels[0], codec.embed_dim])?
                    .clone(),
            )
        } else {
            None
        };

        let mut rope_gen = Vec::with_capacity(n_heads);
        let mut rope_cs = Vec::with_capacity(n_heads);
        for k in 0..n_heads {
            let level_len = levels[lvl_first + k];
            let mut positions: Vec<f64> = (0..cfg.prefix_len).map(|p| p as f64).collect();
            positions.extend((0..level_len).map(|p| p as f64));
            let (cos, sin) = ops::rope_tables(&positions, head_dim, cfg.rope_base);
            let rows = positions.len();
            let (cos_t, sin_t) = (
                Tensor::from_vec(cos, (1, 1, rows, head_dim), &device)?,
                Tensor::from_vec(sin, (1, 1, rows, head_dim), &device)?,
            );
            rope_cs.push(Tensor::cat(&[&cos_t, &sin_t], 3)?);
            rope_gen.push((cos_t, sin_t));
        }

        Ok(Self {
            wte_w,
            wte_b,
            wle,
            blocks,
            lnf_w,
            lnf_b,
            heads,
            l0_queries,
            rope_gen,
            rope_cs,
            prefix_len: cfg.prefix_len,
            codec_levels: levels,
            query_level0,
            lvl_first,
            n_embd: cfg.n_embd,
            prefix_pad_id: cfg.prefix_pad_token_id,
        })
    }

    /// `True` when the model samples its own level-0 codes (no unigram needed).
    pub fn samples_level0(&self) -> bool {
        self.query_level0
    }

    /// Additive mask for prefix positions that are padding, broadcast over rows.
    fn pad_rows(&self, prefix_ids: &Tensor) -> Result<Option<Tensor>> {
        let Some(pad) = self.prefix_pad_id else {
            return Ok(None);
        };
        let (b, p) = prefix_ids.dims2()?;
        let ids = prefix_ids.flatten_all()?.to_vec1::<u32>()?;
        if !ids.iter().any(|id| *id as i64 == pad) {
            return Ok(None);
        }
        let mut bias = vec![0f32; b * p];
        for (i, id) in ids.iter().enumerate() {
            if *id as i64 == pad {
                bias[i] = f32::NEG_INFINITY;
            }
        }
        Ok(Some(Tensor::from_vec(
            bias,
            (b, 1, 1, p),
            prefix_ids.device(),
        )?))
    }

    /// `_soft_code_embedding`: probability-weighted codebook expectation in f32.
    fn soft_code_embedding(
        &self,
        codec: &VqVae,
        logits: &Tensor,
        level: usize,
        temperature: f64,
    ) -> Result<Tensor> {
        let probs = candle_nn::ops::softmax(&logits.affine(1.0 / temperature, 0.0)?, 2)?;
        ops::matmul_right(&probs, &codec.embeddings[level])
    }

    /// `(B, 1, P, P)` mask for the prefix-only pass (no target rows).
    fn prefix_mask(&self, p: usize, pad: &Option<Tensor>) -> Result<Tensor> {
        let device = candle_core::Device::Cpu;
        let base = Tensor::zeros((1, 1, p, p), DType::F32, &device)?;
        match pad {
            None => Ok(base),
            Some(pad) => Ok(base.broadcast_add(pad)?),
        }
    }

    /// `(B, 1, rows, P + rows)` mask: zeros, plus the prefix pad columns.
    fn level_mask(&self, rows: usize, p: usize, pad: &Option<Tensor>) -> Result<Tensor> {
        let device = candle_core::Device::Cpu;
        let base = Tensor::zeros((1, 1, rows, p + rows), DType::F32, &device)?;
        match pad {
            None => Ok(base),
            Some(pad) => {
                let (b, _, _, _) = pad.dims4()?;
                let data = pad.flatten_all()?.to_vec1::<f32>()?;
                let mut rows_data = Vec::with_capacity(b * (p + rows));
                for bi in 0..b {
                    rows_data.extend_from_slice(&data[bi * p..(bi + 1) * p]);
                    rows_data.extend(std::iter::repeat(0f32).take(rows));
                }
                let m = Tensor::from_vec(rows_data, (b, 1, 1, p + rows), &device)?;
                Ok(base.broadcast_add(&m)?)
            }
        }
    }

    /// `(B, 1, P + l0, P + l0)` mask for the level-0 query pass: prefix rows
    /// cannot see the queries, everything else is fully visible.
    fn l0_mask(&self, p: usize, l0: usize, pad: &Option<Tensor>) -> Result<Tensor> {
        let device = candle_core::Device::Cpu;
        let n = p + l0;
        let mut data = vec![0f32; n * n];
        for r in 0..p {
            for c in p..n {
                data[r * n + c] = f32::NEG_INFINITY;
            }
        }
        let base = Tensor::from_vec(data, (1, 1, n, n), &device)?;
        match pad {
            None => Ok(base),
            Some(pad) => {
                let (b, _, _, _) = pad.dims4()?;
                let pdata = pad.flatten_all()?.to_vec1::<f32>()?;
                let mut rows_data = Vec::with_capacity(b * n);
                for bi in 0..b {
                    rows_data.extend_from_slice(&pdata[bi * p..(bi + 1) * p]);
                    rows_data.extend(std::iter::repeat(0f32).take(l0));
                }
                let m = Tensor::from_vec(rows_data, (b, 1, 1, n), &device)?;
                Ok(base.broadcast_add(&m)?)
            }
        }
    }

    /// Full generation loop (`NextConceptTransformer.generate` with
    /// `soft_decisions=false` and no CFG).
    ///
    /// `prompt_ids` is the `(B, prefix_len)` model input; `initial_codes` is
    /// only used when the model does not sample its own level-0 codes.
    pub fn generate(
        &self,
        codec: &VqVae,
        prompt_ids: &Tensor,
        initial_codes: Option<&Tensor>,
        params: &SamplingParams,
        soft_temperature: Option<f64>,
        rng: &mut impl Rng,
        trajectory: bool,
        dump: Option<&std::path::Path>,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let (b, p) = prompt_ids.dims2()?;
        if p != self.prefix_len {
            bail!(
                "prompt has {p} tokens but the model expects prefix_len={}",
                self.prefix_len
            );
        }
        let device = prompt_ids.device();
        let d = codec.embed_dim;
        let last_level = self.codec_levels.len() - 1;

        let z_prefix = codec.raw_token_embed(prompt_ids)?;
        let prefix_emb = ops::linear(&z_prefix, &self.wte_w, self.wte_b.as_ref())?;
        let pad = self.pad_rows(prompt_ids)?;
        if let Some(dir) = dump {
            dump_tensor(dir, "z_prefix", &z_prefix)?;
            dump_tensor(dir, "prefix_emb", &prefix_emb)?;
            dump_tensor(dir, "prompt_ids", prompt_ids)?;
            if let Some(codes) = initial_codes {
                dump_tensor(dir, "initial_codes", codes)?;
            }
        }

        let mut z_hat = Tensor::zeros(
            (b, *self.codec_levels.last().unwrap(), d),
            DType::F32,
            device,
        )?;
        let mut latents: Vec<Tensor> = Vec::new();
        let mut call_index = 0usize;
        // optional breakdown (NCM_PROFILE=1)
        let profile = std::env::var("NCM_PROFILE").is_ok();
        let (mut t_interp, mut t_blocks, mut t_heads, mut t_sample) = (0f64, 0f64, 0f64, 0f64);
        // `soft_decisions`: the next level input is the soft codebook
        // expectation instead of the sampled code embedding.
        let mut soft_embedding: Option<Tensor> = None;

        // prefix K/V cache + level-0 codes
        let prefix_kv: Vec<(Tensor, Tensor)>;
        let mut idx_next: Tensor;
        if self.query_level0 {
            let l0 = self.codec_levels[0];
            let queries = self
                .l0_queries
                .as_ref()
                .context("query_level0 without l0_queries")?
                .repeat((b, 1, 1))?;
            let mut q = ops::linear(&queries, &self.wte_w, self.wte_b.as_ref())?;
            if let Some(wle) = &self.wle {
                let w = wle.narrow(0, 0, 1)?.reshape((1, 1, self.n_embd))?;
                q = q.broadcast_add(&w)?;
            }
            let mut h = Tensor::cat(&[&prefix_emb, &q], 1)?;
            let (cos, sin) = &self.rope_gen[0];
            let packed = &self.rope_cs[0];
            let mask = self.l0_mask(p, l0, &pad)?;
            let mut kv = Vec::with_capacity(self.blocks.len());
            for block in &self.blocks {
                let (nh, layer_kv) =
                    block.forward(&h, Some(&mask), Some((cos, sin, Some(packed))), None)?;
                h = nh;
                kv.push(layer_kv.context("kv")?);
            }
            prefix_kv = kv
                .into_iter()
                .map(|(k, v)| {
                    Ok((
                        k.narrow(2, 0, p)?.contiguous()?,
                        v.narrow(2, 0, p)?.contiguous()?,
                    ))
                })
                .collect::<Result<_>>()?;
            let h = ops::layer_norm(&h, &self.lnf_w, self.lnf_b.as_ref(), LN_EPS)?;
            let logits = self.heads[0].forward(&h.narrow(1, p, l0)?)?;
            call_index += 1;
            if let Some(dir) = dump {
                dump_tensor(dir, &format!("logits_L{call_index}"), &logits)?;
            }
            idx_next = sample_tokens(&logits, params, rng)?;
            if let Some(dir) = dump {
                dump_tensor(dir, &format!("codes_L{call_index}"), &idx_next)?;
            }
            if let Some(temp) = soft_temperature {
                soft_embedding = Some(self.soft_code_embedding(codec, &logits, 0, temp)?);
            }
        } else {
            let initial = initial_codes
                .context("this model does not sample level 0: the initial codes are required")?;
            let (cos0, sin0) = &self.rope_gen[0];
            let cos_p = cos0.narrow(2, 0, p)?.contiguous()?;
            let sin_p = sin0.narrow(2, 0, p)?.contiguous()?;
            let packed_p = self.rope_cs[0].narrow(2, 0, p)?.contiguous()?;
            let pfx_mask = self.prefix_mask(p, &pad)?;
            let mut h = prefix_emb.clone();
            let mut kv = Vec::with_capacity(self.blocks.len());
            for block in &self.blocks {
                let (nh, layer_kv) = block.forward(
                    &h,
                    Some(&pfx_mask),
                    Some((&cos_p, &sin_p, Some(&packed_p))),
                    None,
                )?;
                h = nh;
                kv.push(layer_kv.context("kv")?);
            }
            prefix_kv = kv;
            idx_next = initial.clone();
        }

        // coarse-to-fine levels
        for level_idx in 0..self.codec_levels.len() - 1 {
            let z_q = match &soft_embedding {
                Some(embedding) => embedding.clone(),
                None => ops::embed(&codec.embeddings[level_idx], &idx_next, device)?,
            };
            let t0 = std::time::Instant::now();
            let x = codec.next_autoregressive_input(level_idx, &mut z_hat, &z_q)?;
            if profile {
                t_interp += t0.elapsed().as_secs_f64();
            }
            if trajectory {
                latents.push(z_hat.clone());
            }
            let l_cur = self.codec_levels[level_idx + 1];
            let hi = level_idx + (1 - self.lvl_first);
            let mut h = ops::linear(&x, &self.wte_w, self.wte_b.as_ref())?;
            if let Some(wle) = &self.wle {
                let w = wle.narrow(0, hi, 1)?.reshape((1, 1, self.n_embd))?;
                h = h.broadcast_add(&w)?;
            }
            let mask = self.level_mask(l_cur, p, &pad)?;
            let (cos, sin) = &self.rope_gen[hi];
            let cos = cos.narrow(2, p, l_cur)?.contiguous()?;
            let sin = sin.narrow(2, p, l_cur)?.contiguous()?;
            let packed = self.rope_cs[hi].narrow(2, p, l_cur)?.contiguous()?;
            let t1 = std::time::Instant::now();
            for (bi, block) in self.blocks.iter().enumerate() {
                let (nh, _) = block.forward(
                    &h,
                    Some(&mask),
                    Some((&cos, &sin, Some(&packed))),
                    Some(&prefix_kv[bi]),
                )?;
                h = nh;
            }
            if profile {
                t_blocks += t1.elapsed().as_secs_f64();
            }
            let h = ops::layer_norm(&h, &self.lnf_w, self.lnf_b.as_ref(), LN_EPS)?;
            if let Some(dir) = dump {
                dump_tensor(dir, &format!("h_L{}", level_idx + 1), &h)?;
            }
            let logits = self.heads[hi].forward(&h)?;
            call_index += 1;
            if let Some(dir) = dump {
                dump_tensor(dir, &format!("logits_L{call_index}"), &logits)?;
                dump_tensor(dir, &format!("zhat_L{}", level_idx + 1), &z_hat)?;
                dump_tensor(dir, &format!("x_L{}", level_idx + 1), &x)?;
            }
            let t2 = std::time::Instant::now();
            idx_next = sample_tokens(&logits, params, rng)?;
            if profile {
                t_sample += t2.elapsed().as_secs_f64();
                t_heads += 1.0;
            }
            if let Some(dir) = dump {
                dump_tensor(dir, &format!("codes_L{call_index}"), &idx_next)?;
            }
            if let Some(temp) = soft_temperature {
                soft_embedding = Some(self.soft_code_embedding(codec, &logits, hi, temp)?);
            }
        }

        // final level: accumulate the last codebook, the codec decodes it
        let z_q = match &soft_embedding {
            Some(embedding) => embedding.clone(),
            None => ops::embed(&codec.embeddings[last_level], &idx_next, device)?,
        };
        let _ = codec.next_autoregressive_input(last_level, &mut z_hat, &z_q)?;
        if trajectory {
            latents.push(z_hat.clone());
        }
        if let Some(dir) = dump {
            // the reference samples the last level inside the loop above, so
            // only the accumulated latent is new here
            dump_tensor(dir, &format!("zhat_L{}", last_level + 1), &z_hat)?;
            dump_tensor(dir, &format!("x_L{}", last_level + 1), &z_hat)?;
            dump_tensor(dir, "final_latent", &z_hat)?;
            dump_tensor(dir, "final_codes", &idx_next)?;
        }
        if std::env::var("NCM_PROFILE")
            .map(|v| v == "2")
            .unwrap_or(false)
        {
            use std::sync::atomic::Ordering::Relaxed;
            let ms = |c: &std::sync::atomic::AtomicU64| c.load(Relaxed) as f64 / 1e6;
            eprintln!(
                "profile2: qkv {:.0} | heads {:.0} | qknorm+rope {:.0} | sdpa {:.0} | out+add {:.0} | mlp {:.0} ms",
                ms(&PROF_QKV_NS), ms(&PROF_HEADS_NS), ms(&PROF_NORMROPE_NS),
                ms(&PROF_SDPA_NS), ms(&PROF_OUT_NS), ms(&PROF_MLP_NS),
            );
        }
        if profile {
            eprintln!(
                "profile: interp {:.0} ms | blocks {:.0} ms | levels {} | sample {:.0} ms",
                t_interp * 1e3,
                t_blocks * 1e3,
                t_heads,
                t_sample * 1e3
            );
        }
        Ok((z_hat, latents))
    }
}

pub fn dump_tensor(dir: &std::path::Path, name: &str, t: &Tensor) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let dtype = t.dtype();
    let mut bytes = Vec::new();
    if dtype == DType::U32 {
        for v in t.flatten_all()?.to_vec1::<u32>()? {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(dir.join(format!("{name}.u32")), bytes)?;
    } else {
        for v in t.flatten_all()?.to_vec1::<f32>()? {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(dir.join(format!("{name}.f32")), bytes)?;
    }
    Ok(())
}

fn sample_tokens(logits: &Tensor, params: &SamplingParams, rng: &mut impl Rng) -> Result<Tensor> {
    let (b, l, v) = logits.dims3()?;
    let data = logits.flatten_all()?.to_vec1::<f32>()?;
    let mut out = Vec::with_capacity(b * l);
    for i in 0..b * l {
        let row = &data[i * v..(i + 1) * v];
        out.push(sample_row(row, params, rng) as u32);
    }
    Ok(Tensor::from_vec(out, (b, l), logits.device())?)
}

fn sample_row(row: &[f32], params: &SamplingParams, rng: &mut impl Rng) -> usize {
    if params.temperature == 0.0 {
        let mut best = 0usize;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        return best;
    }
    let inv_t = 1.0 / params.temperature;
    let mut scores: Vec<f64> = row.iter().map(|v| *v as f64 * inv_t).collect();

    if params.top_k > 0 && params.top_k < scores.len() {
        let mut sorted: Vec<f64> = scores.clone();
        sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let kth = sorted[params.top_k - 1];
        for s in scores.iter_mut() {
            if *s < kth {
                *s = f64::NEG_INFINITY;
            }
        }
    }
    if params.top_p < 1.0 {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let max = order
            .iter()
            .map(|&i| scores[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut probs: Vec<f64> = order
            .iter()
            .map(|&i| {
                let s = scores[i];
                if s == f64::NEG_INFINITY {
                    0.0
                } else {
                    (s - max).exp()
                }
            })
            .collect();
        let total: f64 = probs.iter().sum();
        if total > 0.0 {
            for p in probs.iter_mut() {
                *p /= total;
            }
            let mut cum = 0.0;
            for (pos, p) in probs.iter().enumerate() {
                let before = cum;
                cum += p;
                if before > params.top_p {
                    // remove everything after the nucleus (reference: cumprobs - probs > top_p)
                    for &j in &order[pos..] {
                        scores[j] = f64::NEG_INFINITY;
                    }
                    break;
                }
            }
        }
    }

    let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f32> = scores
        .iter()
        .map(|s| {
            if *s == f64::NEG_INFINITY {
                0.0
            } else {
                (*s - max).exp() as f32
            }
        })
        .collect();
    let u: f64 = rng.gen();
    ops::categorical(&weights, u)
}

// ---------------------------------------------------------------------------
// decoder-side token picking (argmax + optional frequency/adjacency penalties)
// ---------------------------------------------------------------------------

pub struct TokenPicker {
    frequency: f64,
    deficit: f64,
    adjacency: Option<Vec<f64>>,
    allowance: Option<Vec<f32>>,
}

impl TokenPicker {
    pub fn from_settings(settings: &GenerationSettings, allowance: Option<Tensor>) -> Result<Self> {
        let adjacency = match &settings.adjacency_penalty {
            None => None,
            Some(serde_yaml::Value::String(s)) => Some(
                s.split(',')
                    .map(|v| v.trim().parse::<f64>())
                    .collect::<std::result::Result<Vec<_>, _>>()?,
            ),
            Some(serde_yaml::Value::Number(n)) => Some(vec![n.as_f64().unwrap_or(0.0)]),
            Some(other) => bail!("unsupported adjacency_penalty {other:?}"),
        };
        let allowance = match allowance {
            None => None,
            Some(t) => Some(t.flatten_all()?.to_vec1::<f32>()?),
        };
        Ok(Self {
            frequency: settings.frequency_penalty.unwrap_or(0.0),
            deficit: settings.frequency_deficit.unwrap_or(0.0),
            adjacency,
            allowance,
        })
    }

    /// `utils/generation.py::make_token_picker`
    pub fn pick(&self, logits: &Tensor) -> Result<Tensor> {
        let (b, l, v) = logits.dims3()?;
        if self.frequency <= 0.0 && self.adjacency.is_none() {
            return Ok(logits.argmax(2)?.to_dtype(DType::U32)?);
        }
        let data = logits.flatten_all()?.to_vec1::<f64>()?;
        let (strength, window, decay) = match &self.adjacency {
            Some(a) => (
                a.first().copied().unwrap_or(0.0),
                a.get(1).copied().unwrap_or(1.0).max(1.0) as usize,
                a.get(2).copied().unwrap_or(1.0),
            ),
            None => (0.0, 1, 1.0),
        };
        // `allowance[:vocab] * length` (element-wise budget over the full sequence)
        let allow: Option<Vec<f64>> = self.allowance.as_ref().map(|a| {
            (0..v)
                .map(|j| a.get(j).copied().unwrap_or(0.0) as f64 * l as f64)
                .collect()
        });
        let mut out = Vec::with_capacity(b * l);
        for bi in 0..b {
            let mut counts = vec![0f64; v];
            let mut history: Vec<usize> = Vec::new();
            for pos in 0..l {
                let base = (bi * l + pos) * v;
                let mut step: Vec<f64> = data[base..base + v].to_vec();
                if self.frequency > 0.0 {
                    for (j, c) in counts.iter().enumerate() {
                        let excess = match &allow {
                            Some(a) => (c - a[j]).max(0.0),
                            None => *c,
                        };
                        step[j] -= self.frequency * excess;
                    }
                    if self.deficit > 0.0 {
                        if let Some(a) = &allow {
                            let remain = (l - pos) as f64 / l as f64;
                            for (j, c) in counts.iter().enumerate() {
                                step[j] += self.deficit * remain * (a[j] - c).max(0.0);
                            }
                        }
                    }
                }
                for (distance, &tok) in history.iter().rev().take(window).enumerate() {
                    step[tok] -= strength * decay.powi(distance as i32);
                }
                let mut best = 0usize;
                for (j, s) in step.iter().enumerate() {
                    if *s > step[best] {
                        best = j;
                    }
                }
                out.push(best as u32);
                history.push(best);
                counts[best] += 1.0;
            }
        }
        Ok(Tensor::from_vec(out, (b, l), logits.device())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_strides_match_python() {
        assert_eq!(plan_cascade_strides(128, 4), vec![4, 4, 4, 2]);
        assert_eq!(plan_cascade_strides(16, 4), vec![4, 4]);
        assert_eq!(plan_cascade_strides(1, 4), vec![1]);
    }

    #[test]
    fn quant_resi_level_selection() {
        // PhiNonShared ticks: level i / (K - 1) selects slot i for K = 12.
        for i in 0..12 {
            let at = i as f64 / 11.0;
            assert_eq!(resi_index(12, at), i, "level {i}");
        }
    }
}

#[cfg(test)]
mod bench_interp {
    use super::*;
    use std::time::Instant;

    /// apples-to-apples: precomputed matrix vs the per-position loop
    #[test]
    fn interp_matrix_vs_loop() {
        let b = 25usize;
        let c = 256usize;
        for (in_len, out_len) in [(89usize, 35usize), (35, 89), (128, 24), (24, 128)] {
            let x = Tensor::zeros((b, in_len, c), DType::F32, &candle_core::Device::Cpu).unwrap();
            let m = if out_len < in_len {
                area_matrix(in_len, out_len).unwrap()
            } else {
                linear_matrix(in_len, out_len).unwrap()
            };
            let x_bcl = x.transpose(1, 2).unwrap().contiguous().unwrap();

            let t0 = Instant::now();
            let reps = 20;
            for _ in 0..reps {
                let _ = resample(&x, &m).unwrap();
            }
            let mat = t0.elapsed().as_secs_f64() / reps as f64;

            let t0 = Instant::now();
            for _ in 0..reps {
                let _ = if out_len < in_len {
                    ops::area_interp(&x_bcl, out_len).unwrap()
                } else {
                    ops::linear_interp(&x_bcl, out_len).unwrap()
                };
            }
            let loop_ = t0.elapsed().as_secs_f64() / reps as f64;
            println!(
                "{in_len:>3} -> {out_len:<3}  matrix {:7.2} ms   loop {:7.2} ms   speedup {:.1}x",
                mat * 1e3,
                loop_ * 1e3,
                loop_ / mat
            );
        }
    }
}
