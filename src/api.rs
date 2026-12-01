//! Request/response types shared by the CLI and the HTTP server.

use serde::{Deserialize, Serialize};

use crate::model::SamplingParams;

/// `POST /generate` body. Every field is optional and falls back to the config.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct GenerateRequest {
    /// Number of samples to produce.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub samples: Option<usize>,
    /// Samples per generation pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<usize>,
    /// Sampling seed (the same seed reproduces the same samples).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// 0 = greedy code selection.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    /// 0 disables the top-k filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Nucleus sampling probability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    /// Also decode every hierarchy prefix (coarse to fine).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<bool>,
    /// Feed the next level the soft codebook expectation (paper's default for Sudoku).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_decisions: Option<bool>,
    /// Temperature of the soft code mixture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_temperature: Option<f64>,
    /// Conditional input: a Sudoku board (`1-9`, `0`/`.`/`_` for blanks) or free
    /// text for text-conditioned checkpoints. Ignored by unconditional models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// Conditional input as token ids (exactly `prefix_len` tokens).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_ids: Option<Vec<u32>>,
}

/// Validated generation settings.
#[derive(Debug, Clone)]
pub struct GenParams {
    pub samples: usize,
    pub batch_size: usize,
    pub seed: u64,
    pub sampling: SamplingParams,
    pub trajectory: bool,
    pub prompt_ids: Vec<u32>,
    pub prompt_text: Option<String>,
    pub soft_temperature: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StepOut {
    pub level: usize,
    pub codes: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SampleOut {
    pub index: usize,
    pub output: String,
    pub raw_ids: Vec<u32>,
    /// Rendered Sudoku grid (Sudoku checkpoints only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub board: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<Vec<StepOut>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateResponse {
    pub task: String,
    /// `conditional` when the checkpoint consumes a prompt, `unconditional` otherwise.
    pub kind: &'static str,
    pub prompt: Option<String>,
    pub prompt_ids: Vec<u32>,
    pub seed: u64,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
    pub soft_decisions: bool,
    pub soft_temperature: Option<f64>,
    pub elapsed_ms: u64,
    pub samples: Vec<SampleOut>,
}

/// Model/checkpoint description for `GET /info`.
#[derive(Debug, Clone, Serialize)]
pub struct InfoResponse {
    pub task: String,
    pub tokenizer: String,
    pub checkpoint_dir: String,
    pub tokenizer_checkpoint: String,
    pub generator_checkpoint: String,
    pub precision: &'static str,
    pub codec_levels: Vec<usize>,
    pub vocab_sizes: Vec<usize>,
    pub prefix_len: usize,
    pub output_length: usize,
    pub supports_prompt: bool,
    pub eos_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub defaults: Defaults,
}

#[derive(Debug, Clone, Serialize)]
pub struct Defaults {
    pub samples: usize,
    pub batch_size: usize,
    pub seed: u64,
    pub temperature: f64,
    pub top_k: usize,
    pub top_p: f64,
}
