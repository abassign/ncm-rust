//! NCM (Next-Concept Modeling) inference, ported to Rust.

mod api;
mod blas;
mod bmm;
mod bpe;
mod config;
mod fastops;
mod model;
mod ops;
mod pickle;
mod pipeline;
mod pt;
mod server;
mod tokenizer;

use std::io::Write;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use candle_core::{Device, Tensor};
use clap::{Args, Parser, Subcommand};

use crate::api::{GenParams, GenerateRequest};
use crate::config::Overrides;
use crate::pipeline::Pipeline;
use crate::pt::TensorFile;

#[derive(Parser)]
#[command(
    name = "ncm",
    about = "Next-Concept Modeling: parallel coarse-to-fine text generation (Rust port)",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Generate samples with the released TinyStories checkpoint.
    Generate(GenerateArgs),
    /// Serve the JSON API + web UI on an HTTP port.
    Serve(ServeArgs),
    /// Solve a batch of Sudoku puzzles from a dataset and report the accuracy.
    Solve(SolveArgs),
    /// Show the BPE tokens and tokenizer code indices for a text.
    Encode(EncodeArgs),
    /// Round-trip a text through the codec (encode + VQ decoder, 128 tokens).
    Reconstruct(ReconstructArgs),
    /// List the tensors of a torch checkpoint (debugging aid).
    Inspect(InspectArgs),
}

#[derive(Args, Clone)]
struct CommonArgs {
    /// Generation config (defaults to the TinyStories example).
    #[arg(short, long, default_value = "configs/generation/tinystories.yaml")]
    config: PathBuf,
    /// Override the checkpoint directory.
    #[arg(long)]
    checkpoint_dir: Option<PathBuf>,
}

#[derive(Args)]
struct GenerateArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Number of samples.
    #[arg(short = 'n', long)]
    samples: Option<usize>,
    /// Batch size (samples per generation pass).
    #[arg(long)]
    batch_size: Option<usize>,
    /// Sampling seed.
    #[arg(long)]
    seed: Option<u64>,
    /// Sampling temperature (0 = greedy code selection).
    #[arg(long)]
    temperature: Option<f64>,
    /// Top-k filter (0 disables it).
    #[arg(long)]
    top_k: Option<usize>,
    /// Nucleus sampling probability.
    #[arg(long)]
    top_p: Option<f64>,
    /// Classifier-free guidance scale (0 disables it).
    #[arg(long = "cfg")]
    cfg_scale: Option<f64>,
    /// Also print the decoded hierarchy prefixes (coarse to fine).
    #[arg(long)]
    trajectory: bool,
    /// Conditional input: Sudoku board (1-9, 0/./_ blanks) or text, depending on
    /// the checkpoint. Required by conditional models.
    #[arg(long)]
    prompt: Option<String>,
    /// Soft code decisions (default from the config).
    #[arg(long, action = clap::ArgAction::SetTrue, overrides_with = "no_soft_decisions")]
    soft_decisions: bool,
    /// Disable soft code decisions.
    #[arg(long = "no-soft-decisions", action = clap::ArgAction::SetTrue)]
    no_soft_decisions: bool,
    /// Temperature of the soft code mixture.
    #[arg(long)]
    soft_temperature: Option<f64>,
    /// Save samples as JSONL.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Inference precision: only fp32 is supported by this port.
    #[arg(long, default_value = "fp32")]
    precision: String,
    /// Dump intermediate tensors for the parity test (debug).
    #[arg(long, hide = true)]
    dump: Option<PathBuf>,
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Listen address. Inside a container use 0.0.0.0:8080.
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,
    /// CPU threads for the matrix multiplications (default: all cores).
    #[arg(long)]
    threads: Option<usize>,
}

#[derive(Args)]
struct SolveArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Directory with the puzzles/solutions pickles (default: the checkpoint dir).
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// How many puzzles to solve (0 = the whole file).
    #[arg(long, default_value_t = 50)]
    limit: usize,
    /// Skip the first N puzzles (for comparing slices of the dataset).
    #[arg(long, default_value_t = 0)]
    offset: usize,
    /// Puzzles per generation pass (64 is the sweet spot on CPU: below that the
    /// GEMMs are tall-skinny, above it the working set stops fitting in cache).
    #[arg(long)]
    batch_size: Option<usize>,
    /// Print one line for every wrong board.
    #[arg(long)]
    verbose: bool,
}

#[derive(Args)]
struct EncodeArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Text to encode (BPE + VQ codec).
    #[arg(long)]
    text: String,
}

#[derive(Args)]
struct ReconstructArgs {
    #[command(flatten)]
    common: CommonArgs,
    /// Text to round-trip through the codec.
    #[arg(long)]
    text: String,
}

#[derive(Args)]
struct InspectArgs {
    /// Torch checkpoint to inspect.
    checkpoint: PathBuf,
    /// Only show tensors whose name contains this substring.
    #[arg(long)]
    filter: Option<String>,
}

fn wrap(text: &str, width: usize) -> String {
    let mut out = String::new();
    for (i, line) in text.trim().split('\n').enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let mut col = 0usize;
        for (j, word) in line.split(' ').enumerate() {
            let len = word.chars().count();
            if j > 0 && col + 1 + len > width {
                out.push('\n');
                col = 0;
            } else if j > 0 {
                out.push(' ');
                col += 1;
            }
            out.push_str(word);
            col += len;
        }
    }
    if out.trim().is_empty() {
        out.push_str("[Empty output]");
    }
    out
}

fn cmd_generate(args: GenerateArgs) -> Result<()> {
    if args.precision != "fp32" {
        bail!(
            "only --precision fp32 is supported by this port (got {})",
            args.precision
        );
    }
    if args.cfg_scale.unwrap_or(0.0) > 0.0 {
        bail!("classifier-free guidance is not implemented in this port");
    }
    let overrides = Overrides {
        samples: args.samples,
        batch_size: args.batch_size,
        seed: args.seed,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        cfg_scale: args.cfg_scale,
        checkpoint_dir: args.common.checkpoint_dir.clone(),
    };
    let pipeline = Pipeline::load(&args.common.config, &overrides)?;

    let request = GenerateRequest {
        samples: args.samples,
        batch_size: args.batch_size,
        seed: args.seed,
        temperature: args.temperature,
        top_k: args.top_k,
        top_p: args.top_p,
        trajectory: Some(args.trajectory),
        prompt: args.prompt.clone(),
        prompt_ids: None,
        soft_decisions: if args.soft_decisions {
            Some(true)
        } else if args.no_soft_decisions {
            Some(false)
        } else {
            None
        },
        soft_temperature: args.soft_temperature,
    };
    let params = pipeline.resolve_params(&request)?;
    if args.dump.is_some() {
        // Debug path used by tests/parity.sh: keep the raw tensors.
        return generate_with_dump(&pipeline, &params, args.dump.as_deref());
    }
    let response = pipeline.run_generate(&params)?;

    let mut out_file = match &args.out {
        Some(path) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            Some(std::io::BufWriter::new(std::fs::File::create(path)?))
        }
        None => None,
    };

    let width = 96usize;
    for sample in &response.samples {
        let header = format!(
            "Sample {} · {} · seed {}",
            sample.index, response.task, response.seed
        );
        let mut rendered = String::new();
        rendered.push_str(&header);
        rendered.push('\n');
        rendered.push_str(&"─".repeat(header.chars().count().min(width)));
        rendered.push_str("\n\nGenerated\n");
        match &sample.board {
            Some(board) => rendered.push_str(board),
            None => rendered.push_str(&wrap(&sample.output, width)),
        }
        if let Some(trajectory) = &sample.trajectory {
            rendered
                .push_str("\n\nTrajectory · each hierarchy prefix decoded at full output length");
            for step in trajectory {
                rendered.push_str(&format!(
                    "\n{}\nLevel {}/{} · {} codes\n{}",
                    "─".repeat(width),
                    step.level,
                    trajectory.len(),
                    step.codes,
                    match pipeline
                        .tokenizer
                        .board(&pipeline.tokenizer.encode(&step.text).unwrap_or_default())
                    {
                        Some(board) => board,
                        None => wrap(&step.text, width),
                    }
                ));
            }
        }
        println!("{rendered}\n");

        if let Some(file) = out_file.as_mut() {
            let record = serde_json::json!({
                "task": response.task,
                "seed": response.seed,
                "batch_size": params.batch_size,
                "precision": "fp32",
                "index": sample.index,
                "generation": {
                    "temperature": response.temperature,
                    "top_k": response.top_k,
                    "top_p": response.top_p,
                },
                "prompt": response.prompt,
                "prompt_ids": response.prompt_ids,
                "output": sample.output,
                "board": sample.board,
                "raw_ids": sample.raw_ids,
                "trajectory": sample.trajectory,
            });
            writeln!(file, "{record}")?;
        }
    }
    Ok(())
}

/// Same as `run_generate` but writes the intermediate tensors for the parity
/// test against the PyTorch reference.
fn generate_with_dump(
    pipeline: &Pipeline,
    params: &GenParams,
    dump: Option<&std::path::Path>,
) -> Result<()> {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    let l0 = pipeline.codec.levels[0];
    let mut rng = StdRng::seed_from_u64(params.seed);
    let prompt = Tensor::from_vec(
        params.prompt_ids.clone(),
        (1, params.prompt_ids.len()),
        &Device::Cpu,
    )?;
    let initial = if pipeline.generator.samples_level0() {
        None
    } else {
        let unigram = pipeline
            .unigram
            .as_deref()
            .context("level0_unigram is missing")?;
        let codes: Vec<u32> = if params.sampling.temperature == 0.0 {
            let mut best = 0usize;
            for (i, v) in unigram.iter().enumerate() {
                if *v > unigram[best] {
                    best = i;
                }
            }
            vec![best as u32; l0]
        } else {
            (0..l0)
                .map(|_| {
                    let u: f64 = Rng::gen(&mut rng);
                    ops::categorical(unigram, u) as u32
                })
                .collect()
        };
        Some(Tensor::from_vec(codes, (1, l0), &Device::Cpu)?)
    };
    let (latent, _) = pipeline.generator.generate(
        &pipeline.codec,
        &prompt,
        initial.as_ref(),
        &params.sampling,
        params.soft_temperature,
        &mut rng,
        true,
        dump,
    )?;
    let picked = pipeline.picker.pick(&pipeline.codec.decode(&latent)?)?;
    if let Some(dir) = dump {
        model::dump_tensor(dir, "final_ids", &picked)?;
    }
    Ok(())
}

fn cmd_serve(args: ServeArgs) -> Result<()> {
    if let Some(threads) = args.threads {
        // Must happen before the first parallel matmul; ignore if a pool was
        // already created.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build_global();
    }
    let overrides = Overrides {
        checkpoint_dir: args.common.checkpoint_dir.clone(),
        ..Default::default()
    };
    eprintln!("loading model from {}…", args.common.config.display());
    let pipeline = Pipeline::load(&args.common.config, &overrides)?;
    let info = pipeline.info();
    eprintln!(
        "ready: task={} levels={:?} output_tokens={} precision=fp32",
        info.task, info.codec_levels, info.output_length
    );
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("cannot start the async runtime")?;
    runtime.block_on(server::serve(pipeline, &args.addr))
}

fn read_token_lists(path: &std::path::Path) -> Result<Vec<Vec<u32>>> {
    let value = pt::read_pickle_file(path)?;
    let rows = value
        .as_slice()
        .with_context(|| format!("{} is not a pickle list", path.display()))?;
    rows.iter()
        .map(|row| {
            row.as_slice()
                .with_context(|| format!("{}: row is not a list", path.display()))?
                .iter()
                .map(|v| {
                    v.as_i64()
                        .map(|i| i as u32)
                        .with_context(|| format!("{}: token is not an int", path.display()))
                })
                .collect()
        })
        .collect()
}

fn cmd_solve(args: SolveArgs) -> Result<()> {
    let pipeline = Pipeline::load(&args.common.config, &Overrides::default())?;
    if !pipeline.tokenizer.is_sudoku() {
        bail!("`solve` only supports Sudoku checkpoints");
    }
    let data_dir = args
        .data_dir
        .clone()
        .unwrap_or_else(|| pipeline.config.checkpoint_dir.clone());
    let data = pipeline
        .config
        .data
        .as_ref()
        .context("this checkpoint config has no `data` section")?;
    let puzzles_file = data
        .get("test")
        .and_then(|v| v.as_str())
        .context("data.test (puzzles pickle) is missing")?
        .to_string();
    let solutions_file = data
        .get("test_refs")
        .and_then(|v| v.as_str())
        .context("data.test_refs (solutions pickle) is missing")?
        .to_string();
    let puzzles = read_token_lists(&data_dir.join(&puzzles_file))?;
    let solutions = read_token_lists(&data_dir.join(&solutions_file))?;
    if puzzles.len() != solutions.len() {
        bail!("{} puzzles vs {} solutions", puzzles.len(), solutions.len());
    }
    if args.offset >= puzzles.len() {
        bail!(
            "--offset {} is past the end ({} puzzles)",
            args.offset,
            puzzles.len()
        );
    }
    let available = puzzles.len() - args.offset;
    let n = if args.limit == 0 {
        available
    } else {
        args.limit.min(available)
    };
    let puzzles = &puzzles[args.offset..args.offset + n];
    let solutions = &solutions[args.offset..args.offset + n];
    let prompts: Vec<Vec<u32>> = puzzles
        .iter()
        .map(|p| pipeline.tokenizer.prompt_from_ids(p))
        .collect::<Result<_>>()?;
    let batch = args.batch_size.unwrap_or(64);
    let sampling = model::SamplingParams {
        temperature: pipeline.config.generation.temperature,
        top_k: pipeline.config.generation.top_k,
        top_p: pipeline.config.generation.top_p,
    };
    let soft = pipeline
        .config
        .generation
        .soft_decisions
        .unwrap_or(false)
        .then(|| pipeline.config.generation.soft_temperature.unwrap_or(1.0));
    eprintln!(
        "solving {n} puzzles ({} / {}, offset {}) with {} per batch, T={}, soft={}…",
        pipeline.config.task,
        data_dir.display(),
        args.offset,
        batch,
        sampling.temperature,
        match soft {
            Some(t) => format!("T={t}"),
            None => "off".to_string(),
        }
    );
    let started = std::time::Instant::now();
    let (rows, _) = pipeline.generate_ids(
        &prompts,
        &sampling,
        soft,
        batch,
        pipeline.config.seed,
        false,
    )?;
    let elapsed = started.elapsed();

    let mut solved = 0usize;
    let mut cell_hits = 0usize;
    let mut cell_total = 0usize;
    let mut valid = 0usize;
    for (i, (out, reference)) in rows.iter().zip(solutions.iter()).enumerate() {
        let same = out.len() == reference.len() && out == reference;
        if same {
            solved += 1;
        }
        let a = tokenizer::SudokuTokenizer::cells(out);
        let b = tokenizer::SudokuTokenizer::cells(reference);
        match (a, b) {
            (Some(a), Some(b)) if a.len() == 81 && b.len() == 81 => {
                cell_hits += a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
                cell_total += 81;
            }
            _ => cell_total += 81,
        }
        if tokenizer::SudokuTokenizer::valid_board(out) {
            valid += 1;
        }
        if args.verbose && !same {
            eprintln!("-- puzzle #{i}: NOT solved");
            if let Some(board) = pipeline.tokenizer.board(out) {
                eprintln!("{board}");
            }
        }
    }
    let pct = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!(
        "{:>9} {:>9} {:>8} {:>8} {:>8}",
        "solved %", "solved", "cell %", "valid %", "time"
    );
    println!(
        "{:9.2} {:>9} {:8.2} {:8.2} {:>7.1}s",
        pct(solved, n),
        format!("{solved}/{n}"),
        pct(cell_hits, cell_total.max(81)),
        pct(valid, n),
        elapsed.as_secs_f64()
    );
    Ok(())
}

fn cmd_encode(args: EncodeArgs) -> Result<()> {
    let pipeline = Pipeline::load(&args.common.config, &Overrides::default())?;
    let ids = pipeline.tokenizer.encode(&args.text)?;
    println!("tokens: {ids:?}");
    let ctx = pipeline.codec.context_length;
    let pad = pipeline.tokenizer.pad_id().unwrap_or(0);
    let mut chunks: Vec<Vec<u32>> = Vec::new();
    for chunk in ids.chunks(ctx) {
        let mut c = chunk.to_vec();
        c.resize(ctx, pad);
        chunks.push(c);
    }
    if chunks.is_empty() {
        chunks.push(vec![pad; ctx]);
    }
    let b = chunks.len();
    let flat: Vec<u32> = chunks.into_iter().flatten().collect();
    let input = Tensor::from_vec(flat, (b, ctx), &Device::Cpu)?;
    let z = pipeline.codec.encode_z(&input)?;
    let codes = pipeline.codec.z_to_idx(&z)?;
    println!("codec codes: {:?}", codes.to_vec2::<u32>()?);
    Ok(())
}

fn cmd_reconstruct(args: ReconstructArgs) -> Result<()> {
    let pipeline = Pipeline::load(&args.common.config, &Overrides::default())?;
    let ids = pipeline.tokenizer.encode(&args.text)?;
    let ctx = pipeline.codec.context_length;
    let mut chunk = ids.clone();
    chunk.truncate(ctx);
    chunk.resize(ctx, pipeline.tokenizer.pad_id().unwrap_or(0));
    let input = Tensor::from_vec(chunk.clone(), (1, ctx), &Device::Cpu)?;
    let z = pipeline.codec.encode_z(&input)?;
    let codes = pipeline.codec.z_to_idx(&z)?;
    let z_q = pipeline.codec.idx_to_z_q(&codes)?;
    let rec = pipeline.codec.decode_ids(&z_q)?;
    let rec_ids = rec.to_vec2::<u32>()?;
    println!("input        : {:?}", args.text);
    println!(
        "reconstructed: {:?}",
        pipeline.tokenizer.decode(&rec_ids[0], true)
    );
    if let Some(board) = pipeline.tokenizer.board(&rec_ids[0]) {
        println!("{board}");
    }
    Ok(())
}

fn cmd_inspect(args: InspectArgs) -> Result<()> {
    let file = TensorFile::load(&args.checkpoint, &Device::Cpu)?;
    let mut names: Vec<&String> = file.names().collect();
    names.sort();
    for name in names {
        if let Some(filter) = &args.filter {
            if !name.contains(filter) {
                continue;
            }
        }
        let t = file.get(name)?;
        println!("{name:60} {:?} {:?}", t.dims(), t.dtype());
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Generate(args) => cmd_generate(args),
        Command::Serve(args) => cmd_serve(args),
        Command::Solve(args) => cmd_solve(args),
        Command::Encode(args) => cmd_encode(args),
        Command::Reconstruct(args) => cmd_reconstruct(args),
        Command::Inspect(args) => cmd_inspect(args),
    }
}
