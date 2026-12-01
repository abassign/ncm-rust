//! Configuration loading.
//!
//! Mirrors the reference layout: a small "generation" config
//! (`configs/generation/<task>.yaml`) points at a `model_config` (the
//! `config.yaml` shipped next to the checkpoints) and optionally overrides the
//! `generation` block.  The merged result is what the model is built from.

// Several fields are parsed from the YAML config / pickle for validation and
// documentation purposes even when the inference path does not read them.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default = "default_task")]
    pub task: String,
    #[serde(default)]
    pub data: Option<serde_yaml::Value>,
    pub checkpoints: Checkpoints,
    pub model: ModelConfig,
    pub tokenizer: TokenizerConfig,
    #[serde(default)]
    pub generation: GenerationSettings,
    // generation-file fields (not part of the checkpoint config)
    #[serde(skip)]
    pub checkpoint_dir: PathBuf,
    #[serde(skip)]
    pub samples: usize,
    #[serde(skip)]
    pub batch_size: usize,
    #[serde(skip)]
    pub seed: u64,
}

fn default_task() -> String {
    "tinystories".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct Checkpoints {
    pub generator: String,
    pub tokenizer: String,
    #[serde(default)]
    pub bpe_vocab: Option<String>,
    #[serde(default)]
    pub bpe_merges: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embd: usize,
    #[serde(default)]
    pub n_kv_heads: Option<usize>,
    #[serde(default)]
    pub bias: bool,
    #[serde(default)]
    pub dropout: f32,
    #[serde(default)]
    pub context_length: Option<usize>,
    #[serde(default = "one")]
    pub prefix_len: usize,
    #[serde(default)]
    pub raw_token_prefix: bool,
    #[serde(default)]
    pub contextual_prefix: bool,
    #[serde(default)]
    pub prefix_pad_token_id: Option<i64>,
    #[serde(default)]
    pub vocab_size: Vec<usize>,
    #[serde(default)]
    pub predict_level0: bool,
    #[serde(default = "default_attn")]
    pub attn_pattern: String,
    #[serde(default = "yes")]
    pub use_level_encoding: bool,
    #[serde(default)]
    pub use_rope: bool,
    #[serde(default = "ten_thousand")]
    pub rope_base: f64,
    #[serde(default)]
    pub use_qk_norm: bool,
    #[serde(default)]
    pub query_level0: bool,
    #[serde(default)]
    pub l0_autoregressive: bool,
    #[serde(default)]
    pub tie_heads_to_codebook: bool,
    #[serde(default = "yes")]
    pub tie_heads_learn_scale: bool,
    #[serde(default)]
    pub tie_heads_trainable: bool,
    #[serde(default)]
    pub tie_heads_bias: bool,
    #[serde(default)]
    pub shared_output_head: bool,
    #[serde(default)]
    pub shared_head_per_level_bias: bool,
    #[serde(default)]
    pub shared_head_mlp: bool,
    #[serde(default)]
    pub untied_head_bias: Option<bool>,
    #[serde(default)]
    pub use_flex_attention: bool,
    #[serde(default)]
    pub use_swiglu: bool,
    #[serde(default)]
    pub use_geglu: bool,
    #[serde(default)]
    pub use_relu2: bool,
    #[serde(default)]
    pub mlp_ratio: Option<f32>,
    #[serde(default)]
    pub parallel_block: bool,
    #[serde(default)]
    pub normformer: bool,
    #[serde(default)]
    pub use_layerscale: bool,
    #[serde(default)]
    pub use_rezero: bool,
    #[serde(default)]
    pub ctx_encoder: Option<CtxEncoderConfig>,
    #[serde(default)]
    pub post_upsample_conv: Option<PostUpsampleConvConfig>,
}

fn one() -> usize {
    1
}
fn yes() -> bool {
    true
}
fn ten_thousand() -> f64 {
    10000.0
}
fn default_attn() -> String {
    "block_diagonal".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct CtxEncoderConfig {
    #[serde(default)]
    pub enabled: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PostUpsampleConvConfig {
    #[serde(default)]
    pub enabled: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TokenizerConfig {
    pub pre_tokenizer: PreTokenizerConfig,
    pub vqvae: VqVaeConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreTokenizerConfig {
    pub name: String,
    #[serde(default)]
    pub vocab_file_path: PathBuf,
    #[serde(default)]
    pub merges_file_path: PathBuf,
    #[serde(default)]
    pub special_tokens: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VqVaeConfig {
    pub n_layers: usize,
    pub embed_dim: usize,
    pub in_vocab_size: usize,
    pub context_length: usize,
    #[serde(default = "one")]
    pub compression_factor: usize,
    #[serde(default)]
    pub dropout: f32,
    #[serde(default)]
    pub pre_quant_groupnorm: Option<usize>,
    #[serde(default)]
    pub pre_quant_norm_type: Option<String>,
    #[serde(default)]
    pub pre_quant_dropout: Option<f32>,
    #[serde(default)]
    pub use_qk_norm: bool,
    #[serde(default)]
    pub vqvae_vocab_size: Vec<usize>,
    #[serde(default)]
    pub enc_layers: Option<usize>,
    #[serde(default)]
    pub dec_layers: Option<usize>,
    #[serde(default)]
    pub enc_positional: Option<bool>,
    #[serde(default)]
    pub dec_positional: Option<bool>,
    #[serde(default)]
    pub checkpoint_path: PathBuf,
    pub vector_quantizer_config: VqConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VqConfig {
    #[serde(rename = "clss")]
    pub clss: String,
    pub levels: LevelsConfig,
    #[serde(default)]
    pub learned_l1_sampling: bool,
    #[serde(default)]
    pub learned_all_sampling: bool,
    #[serde(default)]
    pub learned_l1_cascade: bool,
    #[serde(default = "four")]
    pub learned_l1_cascade_base: usize,
    #[serde(default)]
    pub learned_l1_cascade_norm: bool,
    #[serde(default)]
    pub learned_l1_cascade_norm_final: bool,
    #[serde(default)]
    pub quant_resi: Option<QuantResiConfig>,
    #[serde(default)]
    pub commitment_cost: Option<f64>,
    #[serde(default)]
    pub decay: Option<serde_yaml::Value>,
    #[serde(default)]
    pub epsilon: Option<f64>,
    #[serde(default)]
    pub ema_scale_by_world_size: bool,
    #[serde(default)]
    pub restart_threshold: Option<f64>,
    #[serde(default)]
    pub aux: Option<serde_yaml::Value>,
}

fn four() -> usize {
    4
}

#[derive(Debug, Clone, Deserialize)]
pub struct LevelsConfig {
    #[serde(default)]
    pub use_manual_levels: bool,
    #[serde(default)]
    pub manual_levels: Option<Vec<usize>>,
    #[serde(default)]
    pub scheduler: Option<String>,
    #[serde(default)]
    pub start: Option<usize>,
    #[serde(default)]
    pub end: Option<usize>,
    #[serde(default)]
    pub num_levels: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QuantResiConfig {
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default)]
    pub ratio: serde_yaml::Value,
    #[serde(default)]
    pub share_mode: usize,
    #[serde(default)]
    pub learnable_ratio: bool,
    #[serde(default = "blend")]
    pub arch: String,
    #[serde(default = "one")]
    pub hidden_mult: usize,
    #[serde(default = "three")]
    pub kernel_size: usize,
}

fn blend() -> String {
    "blend".to_string()
}
fn three() -> usize {
    3
}

#[derive(Debug, Clone, Deserialize)]
pub struct GenerationSettings {
    #[serde(default = "onef")]
    pub temperature: f64,
    #[serde(default = "oneusize")]
    pub top_k: usize,
    #[serde(default = "onef")]
    pub top_p: f64,
    #[serde(default)]
    pub cfg_scale: f64,
    #[serde(default)]
    pub level0_unigram: Option<String>,
    #[serde(default)]
    pub cut_at_eos: Option<bool>,
    #[serde(default)]
    pub soft_decisions: Option<bool>,
    #[serde(default)]
    pub soft_temperature: Option<f64>,
    #[serde(default)]
    pub frequency_penalty: Option<f64>,
    #[serde(default)]
    pub frequency_deficit: Option<f64>,
    #[serde(default)]
    pub adjacency_penalty: Option<serde_yaml::Value>,
    #[serde(default)]
    pub frequency_allowance: Option<String>,
}

impl Default for GenerationSettings {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 1,
            top_p: 0.0,
            cfg_scale: 0.0,
            level0_unigram: None,
            cut_at_eos: None,
            soft_decisions: None,
            soft_temperature: None,
            frequency_penalty: None,
            frequency_deficit: None,
            adjacency_penalty: None,
            frequency_allowance: None,
        }
    }
}

fn onef() -> f64 {
    1.0
}
fn oneusize() -> usize {
    1
}

/// CLI overrides applied on top of the YAML settings.
#[derive(Debug, Clone, Default)]
pub struct Overrides {
    pub samples: Option<usize>,
    pub batch_size: Option<usize>,
    pub seed: Option<u64>,
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub cfg_scale: Option<f64>,
    pub checkpoint_dir: Option<PathBuf>,
}

fn merge_yaml(dst: &mut serde_yaml::Value, src: &serde_yaml::Value) {
    match (dst, src) {
        (serde_yaml::Value::Mapping(d), serde_yaml::Value::Mapping(s)) => {
            for (k, v) in s {
                match d.get_mut(k) {
                    Some(existing) => merge_yaml(existing, v),
                    None => {
                        d.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        (dst, src) => *dst = src.clone(),
    }
}

pub fn load(path: &Path, overrides: &Overrides) -> Result<Config> {
    let gen_bytes = std::fs::read(path)
        .with_context(|| format!("cannot read generation config {}", path.display()))?;
    let gen_cfg: serde_yaml::Value = serde_yaml::from_slice(&gen_bytes)
        .with_context(|| format!("invalid yaml in {}", path.display()))?;

    let model_rel = gen_cfg
        .get("model_config")
        .and_then(|v| v.as_str())
        .context("generation config needs a `model_config` entry")?;
    let model_path = path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(model_rel);
    let model_bytes = std::fs::read(&model_path)
        .with_context(|| format!("cannot read model config {}", model_path.display()))?;
    let mut model_cfg: serde_yaml::Value = serde_yaml::from_slice(&model_bytes)
        .with_context(|| format!("invalid yaml in {}", model_path.display()))?;

    if let Some(gen_section) = gen_cfg.get("generation") {
        if matches!(gen_section, serde_yaml::Value::Mapping(_)) {
            let mut target = model_cfg
                .get("generation")
                .cloned()
                .unwrap_or(serde_yaml::Value::Mapping(Default::default()));
            merge_yaml(&mut target, gen_section);
            if let serde_yaml::Value::Mapping(m) = &mut model_cfg {
                m.insert(serde_yaml::Value::String("generation".into()), target);
            }
        }
    }

    let mut cfg: Config = serde_yaml::from_value(model_cfg.clone())
        .with_context(|| format!("invalid config in {}", model_path.display()))?;

    // generation-file only fields
    let checkpoint_dir = overrides
        .checkpoint_dir
        .clone()
        .or_else(|| {
            gen_cfg
                .get("checkpoint_dir")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
        })
        .context("no checkpoint_dir in generation config (or --checkpoint-dir)")?;
    cfg.checkpoint_dir = checkpoint_dir;
    cfg.samples = overrides
        .samples
        .or_else(|| {
            gen_cfg
                .get("samples")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        })
        .unwrap_or(1);
    cfg.batch_size = overrides
        .batch_size
        .or_else(|| {
            gen_cfg
                .get("batch_size")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
        })
        .unwrap_or(1);
    cfg.seed = overrides
        .seed
        .or_else(|| gen_cfg.get("seed").and_then(|v| v.as_u64()))
        .unwrap_or(7);

    if let Some(t) = overrides.temperature {
        cfg.generation.temperature = t;
    }
    if let Some(k) = overrides.top_k {
        cfg.generation.top_k = k;
    }
    if let Some(p) = overrides.top_p {
        cfg.generation.top_p = p;
    }
    if let Some(c) = overrides.cfg_scale {
        cfg.generation.cfg_scale = c;
    }

    if cfg.samples == 0 {
        bail!("--samples must be at least 1");
    }
    if cfg.batch_size == 0 {
        bail!("--batch-size must be at least 1");
    }
    let g = &cfg.generation;
    if !(g.temperature.is_finite() && g.temperature >= 0.0) {
        bail!("temperature must be finite and >= 0");
    }
    if !(g.top_p.is_finite() && (0.0..=1.0).contains(&g.top_p)) {
        bail!("top_p must be in [0, 1]");
    }
    if !(g.cfg_scale.is_finite() && g.cfg_scale >= 0.0) {
        bail!("cfg scale must be finite and >= 0");
    }
    Ok(cfg)
}
