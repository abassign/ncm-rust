//! Model loading + the generation entry point shared by the CLI and the server.

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::api::{
    Defaults, GenParams, GenerateRequest, GenerateResponse, InfoResponse, SampleOut, StepOut,
};
use crate::config::{self, Config, Overrides};
use crate::model::{Generator, SamplingParams, TokenPicker, VqVae};
use crate::ops;
use crate::pt::TensorFile;
use crate::tokenizer::Tokenizer;

/// Upper bound for a single request, to keep one HTTP call from hogging a core
/// for minutes.
pub const MAX_SAMPLES: usize = 64;

pub struct Pipeline {
    pub config: Config,
    pub tokenizer: Tokenizer,
    pub codec: VqVae,
    pub generator: Generator,
    pub(crate) unigram: Option<Vec<f32>>,
    pub(crate) picker: TokenPicker,
}

impl Pipeline {
    pub fn load(config_path: &Path, overrides: &Overrides) -> Result<Self> {
        let device = Device::Cpu;
        let config = config::load(config_path, overrides)?;
        let ckpt = config.checkpoint_dir.clone();
        let tok_path = ckpt.join(&config.checkpoints.tokenizer);
        let gen_path = ckpt.join(&config.checkpoints.generator);
        for p in [&tok_path, &gen_path] {
            if !p.is_file() {
                bail!("missing checkpoint {}", p.display());
            }
        }

        // ---- pre-tokenizer -------------------------------------------------
        let tokenizer =
            Tokenizer::load(&config.tokenizer.pre_tokenizer, &ckpt, &config.checkpoints)?;

        // ---- codec ---------------------------------------------------------
        let tok_file = TensorFile::load(&tok_path, &device)?;
        let codec = VqVae::load(&tok_file, &config.tokenizer.vqvae)
            .with_context(|| format!("building the codec from {}", tok_path.display()))?;
        tok_file.ensure_consumed(&[
            "model.vq.ema_cluster_size_",
            "model.vq.ema_w_",
            "model.vq.codebook_hit_",
        ])?;

        // ---- generator -----------------------------------------------------
        let gen_file = TensorFile::load(&gen_path, &device)?;
        let generator = Generator::load(&gen_file, &config.model, &codec)
            .with_context(|| format!("building the generator from {}", gen_path.display()))?;

        // ---- level-0 unigram (unconditional text models) --------------------
        let unigram = match &config.generation.level0_unigram {
            None => None,
            Some(spec) => {
                let (file, reference) = match spec.split_once(':') {
                    Some((f, r)) => (f.to_string(), r.to_string()),
                    None => bail!("level0_unigram must look like `file.pt:key.path`"),
                };
                let value = if file == config.checkpoints.generator {
                    gen_file
                        .get(&reference)
                        .with_context(|| format!("level0_unigram reference {reference} not found"))?
                        .clone()
                } else {
                    let other = TensorFile::load(&ckpt.join(&file), &device)?;
                    other.get(&reference)?.clone()
                };
                Some(value.flatten_all()?.to_vec1::<f32>()?)
            }
        };
        gen_file.ensure_consumed(&["model.lvl_1L", "model.attn_mask_for_masking"])?;

        let picker = TokenPicker::from_settings(&config.generation, None)?;
        Ok(Self {
            config,
            tokenizer,
            codec,
            generator,
            unigram,
            picker,
        })
    }

    pub fn prefix_len(&self) -> usize {
        self.generator.prefix_len
    }

    pub fn supports_prompt(&self) -> bool {
        self.generator.samples_level0()
    }

    pub fn decode_tokens(&self, ids: &[u32], cut_at_eos: bool) -> String {
        let mut ids = ids.to_vec();
        if cut_at_eos {
            if let Some(eos) = self.tokenizer.eos_id() {
                if let Some(pos) = ids.iter().position(|t| *t == eos) {
                    ids.truncate(pos);
                }
            }
        }
        let eos = self.tokenizer.eos_id();
        let pad = self.tokenizer.pad_id();
        let filtered: Vec<u32> = ids
            .into_iter()
            .filter(|t| Some(*t) != eos && Some(*t) != pad)
            .collect();
        self.tokenizer.decode(&filtered, true)
    }

    pub fn cut_at_eos(&self) -> bool {
        self.config.generation.cut_at_eos.unwrap_or(true)
    }

    pub fn output_length(&self) -> usize {
        *self.codec.levels.last().unwrap()
    }

    pub fn info(&self) -> InfoResponse {
        let g = &self.config.generation;
        InfoResponse {
            task: self.config.task.clone(),
            tokenizer: if self.tokenizer.is_sudoku() {
                "sudoku".to_string()
            } else {
                "bpe".to_string()
            },
            checkpoint_dir: self.config.checkpoint_dir.display().to_string(),
            tokenizer_checkpoint: self.config.checkpoints.tokenizer.clone(),
            generator_checkpoint: self.config.checkpoints.generator.clone(),
            precision: "fp32",
            codec_levels: self.codec.levels.clone(),
            vocab_sizes: self.codec.vocab_sizes.clone(),
            prefix_len: self.prefix_len(),
            output_length: self.output_length(),
            supports_prompt: self.supports_prompt(),
            eos_id: self.tokenizer.eos_id(),
            pad_id: self.tokenizer.pad_id(),
            defaults: Defaults {
                samples: self.config.samples,
                batch_size: self.config.batch_size,
                seed: self.config.seed,
                temperature: g.temperature,
                top_k: g.top_k,
                top_p: g.top_p,
            },
        }
    }

    /// Merge a request with the config defaults and validate it.
    pub fn resolve_params(&self, req: &GenerateRequest) -> Result<GenParams> {
        let g = &self.config.generation;
        let samples = req.samples.unwrap_or(self.config.samples);
        let batch_size = req.batch_size.unwrap_or(self.config.batch_size);
        let seed = req.seed.unwrap_or(self.config.seed);
        let temperature = req.temperature.unwrap_or(g.temperature);
        let top_k = req.top_k.unwrap_or(g.top_k);
        let top_p = req.top_p.unwrap_or(g.top_p);
        let trajectory = req.trajectory.unwrap_or(false);
        let soft = req
            .soft_decisions
            .unwrap_or(g.soft_decisions.unwrap_or(false));
        let soft_temperature = req
            .soft_temperature
            .unwrap_or(g.soft_temperature.unwrap_or(1.0));
        if soft && !(soft_temperature.is_finite() && soft_temperature > 0.0) {
            bail!("soft_temperature must be finite and > 0");
        }

        if samples == 0 || samples > MAX_SAMPLES {
            bail!("samples must be between 1 and {MAX_SAMPLES}");
        }
        if batch_size == 0 || batch_size > MAX_SAMPLES {
            bail!("batch_size must be between 1 and {MAX_SAMPLES}");
        }
        if !(temperature.is_finite() && temperature >= 0.0) {
            bail!("temperature must be finite and >= 0");
        }
        if !(top_p.is_finite() && (0.0..=1.0).contains(&top_p)) {
            bail!("top_p must be in [0, 1]");
        }
        if g.cfg_scale > 0.0 {
            bail!("classifier-free guidance is not implemented in this port");
        }
        if g.frequency_penalty.unwrap_or(0.0) > 0.0 || g.adjacency_penalty.is_some() {
            bail!("frequency/adjacency penalties are not implemented in this port");
        }
        if self.unigram.is_none() && !self.generator.samples_level0() {
            bail!("generation.level0_unigram is required for unconditional generation");
        }

        // ---- prompt --------------------------------------------------------
        let prefix_len = self.prefix_len();
        if req.prompt.is_some() && req.prompt_ids.is_some() {
            bail!("use either `prompt` or `prompt_ids`, not both");
        }
        let prompt_ids = match (&req.prompt_ids, &req.prompt) {
            (Some(ids), _) => {
                if self.supports_prompt() && ids.len() != prefix_len {
                    bail!("prompt_ids must have exactly {prefix_len} tokens");
                }
                ids.clone()
            }
            (None, Some(text)) if self.supports_prompt() => {
                self.tokenizer.prompt_ids(text, prefix_len)?
            }
            (None, Some(_)) => bail!(
                "this checkpoint is unconditional (prefix_len={prefix_len}) and ignores prompts"
            ),
            (None, None) if self.supports_prompt() => bail!(
                "this checkpoint is conditional: pass a prompt (prefix_len={prefix_len} tokens)"
            ),
            (None, None) => {
                // unconditional: the reference uses `[eos]` as the prefix
                let eos = self
                    .tokenizer
                    .eos_id()
                    .context("unconditional prefix without an eos token")?;
                vec![eos; prefix_len]
            }
        };
        if prompt_ids.len() != prefix_len {
            bail!(
                "prompt has {} tokens but the model expects prefix_len={prefix_len}",
                prompt_ids.len()
            );
        }

        Ok(GenParams {
            samples,
            batch_size,
            seed,
            sampling: SamplingParams {
                temperature,
                top_k,
                top_p,
            },
            trajectory,
            prompt_ids,
            prompt_text: req.prompt.clone(),
            soft_temperature: soft.then_some(soft_temperature),
        })
    }

    /// Generate ids for a batch of prompts (one prompt per row) and decode them.
    /// Returns the token ids plus the per-level latents when `trajectory` is on.
    fn run_batch(
        &self,
        prompts: &[Vec<u32>],
        sampling: &SamplingParams,
        soft_temperature: Option<f64>,
        rng: &mut StdRng,
        trajectory: bool,
    ) -> Result<(Vec<Vec<u32>>, Vec<Tensor>)> {
        let size = prompts.len();
        let prefix_len = self.prefix_len();
        let mut flat = Vec::with_capacity(size * prefix_len);
        for prompt in prompts {
            if prompt.len() != prefix_len {
                bail!(
                    "prompt has {} tokens but the model expects prefix_len={prefix_len}",
                    prompt.len()
                );
            }
            flat.extend_from_slice(prompt);
        }
        let prompt = Tensor::from_vec(flat, (size, prefix_len), &Device::Cpu)?;

        // level-0 codes: sampled from the unigram (unconditional models) or
        // predicted by the generator itself (`query_level0`).
        let l0 = self.codec.levels[0];
        let initial = if self.generator.samples_level0() {
            None
        } else {
            let unigram = self.unigram.as_ref().context("level0_unigram is missing")?;
            let codes: Vec<u32> = if sampling.temperature == 0.0 {
                let mut best = 0usize;
                for (i, v) in unigram.iter().enumerate() {
                    if *v > unigram[best] {
                        best = i;
                    }
                }
                vec![best as u32; size * l0]
            } else {
                (0..size * l0)
                    .map(|_| {
                        let u: f64 = Rng::gen(rng);
                        ops::categorical(unigram, u) as u32
                    })
                    .collect()
            };
            Some(Tensor::from_vec(codes, (size, l0), &Device::Cpu)?)
        };

        let (latent, latents) = self.generator.generate(
            &self.codec,
            &prompt,
            initial.as_ref(),
            sampling,
            soft_temperature,
            rng,
            trajectory,
            None,
        )?;
        let rows = self
            .picker
            .pick(&self.codec.decode(&latent)?)?
            .to_vec2::<u32>()?;
        Ok((rows, latents))
    }

    /// Generate ids for arbitrary prompts, `batch` rows at a time.
    pub fn generate_ids(
        &self,
        prompts: &[Vec<u32>],
        sampling: &SamplingParams,
        soft_temperature: Option<f64>,
        batch: usize,
        seed: u64,
        trajectory: bool,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<Tensor>>)> {
        let batch = batch.max(1);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut rows = Vec::with_capacity(prompts.len());
        let mut latents: Vec<Vec<Tensor>> = Vec::with_capacity(prompts.len());
        for chunk in prompts.chunks(batch) {
            let (r, l) = self.run_batch(chunk, sampling, soft_temperature, &mut rng, trajectory)?;
            rows.extend(r);
            if trajectory {
                for record in 0..chunk.len() {
                    latents.push(
                        l.iter()
                            .map(|z| -> Result<Tensor> { Ok(z.narrow(0, record, 1)?.squeeze(0)?) })
                            .collect::<Result<Vec<_>>>()?,
                    );
                }
            }
        }
        Ok((rows, latents))
    }

    /// Run a validated generation request (thread-safe: no mutable state).
    pub fn run_generate(&self, params: &GenParams) -> Result<GenerateResponse> {
        let started = Instant::now();
        let cut = self.cut_at_eos();
        let mut rng = StdRng::seed_from_u64(params.seed);
        let mut samples: Vec<SampleOut> = Vec::with_capacity(params.samples);

        for start in (0..params.samples).step_by(params.batch_size) {
            let size = params.batch_size.min(params.samples - start);
            let prompts = vec![params.prompt_ids.clone(); size];
            let (rows, latents) = self.run_batch(
                &prompts,
                &params.sampling,
                params.soft_temperature,
                &mut rng,
                params.trajectory,
            )?;

            let mut trajectory: Vec<Vec<StepOut>> = vec![Vec::new(); size];
            if params.trajectory {
                let levels = latents.len();
                for (level, z) in latents.iter().enumerate() {
                    let is_last = level + 1 == levels;
                    let ids = if is_last {
                        rows.clone()
                    } else {
                        self.picker.pick(&self.codec.decode(z)?)?.to_vec2::<u32>()?
                    };
                    let code_count = if is_last {
                        self.output_length()
                    } else {
                        self.codec.levels[level]
                    };
                    for (record, row) in ids.iter().enumerate() {
                        trajectory[record].push(StepOut {
                            level: level + 1,
                            codes: code_count,
                            text: self.decode_tokens(row, cut),
                        });
                    }
                }
            }

            for (record, row) in rows.iter().enumerate() {
                samples.push(SampleOut {
                    index: start + record + 1,
                    output: self.decode_tokens(row, cut),
                    raw_ids: row.clone(),
                    board: self.tokenizer.board(row),
                    trajectory: if params.trajectory {
                        Some(trajectory[record].clone())
                    } else {
                        None
                    },
                });
            }
        }

        Ok(GenerateResponse {
            task: self.config.task.clone(),
            kind: if self.supports_prompt() {
                "conditional"
            } else {
                "unconditional"
            },
            prompt: params.prompt_text.clone(),
            prompt_ids: params.prompt_ids.clone(),
            seed: params.seed,
            temperature: params.sampling.temperature,
            top_k: params.sampling.top_k,
            top_p: params.sampling.top_p,
            soft_decisions: params.soft_temperature.is_some(),
            soft_temperature: params.soft_temperature,
            elapsed_ms: started.elapsed().as_millis() as u64,
            samples,
        })
    }
}
