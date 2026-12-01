# NCM — Next-Concept Modeling, a Rust + Docker port

[![ci](https://github.com/abassign/ncm-rust/actions/workflows/ci.yml/badge.svg)](https://github.com/abassign/ncm-rust/actions/workflows/ci.yml)
[![license: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)
[![runtime: no Python](https://img.shields.io/badge/runtime-no%20Python-3fb950.svg)](#quick-start)
[![report](https://img.shields.io/badge/report-PDF-b31b1b.svg)](docs/paper/ncm-rust.pdf)

A **pure-Rust** (CPU, inference-only) re-implementation of
[HazyResearch/ncm](https://github.com/HazyResearch/ncm) and of the
**TinyStories** and **Sudoku** checkpoints released on Hugging Face, with
everything needed to run inside a container whose only external dependency is
this repository: Rust code, weights, configs and the Dockerfile all live here.

No Python, no PyTorch, no GPU at run time: the `ncm` binary reads the original
`.pt` files directly (PyTorch zip archive + pickle), the BPE tokenizer
`.pickle` files and the `config.yaml` shipped with the weights.

The output is **numerically verified**: token-for-token identical to the
reference implementation (see [Numerical fidelity](#numerical-fidelity)) and
reproducing the published Sudoku accuracy table. A short technical report with
the measurements is in [`docs/PAPER.md`](docs/PAPER.md) and
[`docs/paper/ncm-rust.pdf`](docs/paper/ncm-rust.pdf).

```
ncm/
├── Cargo.toml / Cargo.lock        Rust crate (binary `ncm`)
├── src/
│   ├── main.rs                    CLI: generate / serve / solve / encode / reconstruct / inspect
│   ├── api.rs                     JSON request/response types
│   ├── pipeline.rs                model loading + shared generation entry point
│   ├── server.rs                  axum API (health/info/generate + web UI)
│   ├── model.rs                   multiscale VQ-VAE codec + NCM generator
│   ├── ops.rs                     layer/rms/group norm, SDPA, RoPE, resampling
│   ├── fastops.rs                 parallel fused kernels (GELU, softmax, QK-norm+RoPE)
│   ├── blas.rs                    optional dynamic-BLAS backend (OpenBLAS/CBLAS)
│   ├── bmm.rs                     custom batched attention (opt-in, NCM_BMM=1)
│   ├── tokenizer.rs               BPE | Sudoku (prompt/board) behind one enum
│   ├── bpe.rs                     byte-level BPE (GPT-2 pre-tokenizer + rank merges)
│   ├── pt.rs                      torch `*.pt` archive reader (zip + storages)
│   ├── pickle.rs                  minimal Python unpickler (protocols 2–5)
│   └── config.rs                  YAML loading/merging
├── configs/generation/tinystories.yaml
├── configs/generation/sudoku-{easy,medium,hard}.yaml
├── ui/index.html                  web UI (embedded in the binary with include_str!)
├── docs/                          PAPER.md, paper/ (LaTeX+PDF), PORT-NOTES.md, MOVING-…
├── examples/charts.rs             generates the report figures (SVG + PNG + PDF)
├── scripts/bench.sh               machine-to-machine benchmark
├── scripts/fetch-models.sh        re-download weights/test sets from Hugging Face
├── artifacts/                     *not in git*: downloaded checkpoints + test sets
├── LICENSE-MIT · LICENSE-APACHE · NOTICE · LICENSES/MIT-upstream.txt
├── .github/workflows/ci.yml       CI: fmt, build, test (with and without OpenBLAS)
├── CITATION.cff                   citation (NCM paper + this software)
├── Dockerfile · docker-compose.yml · run.sh · Makefile
├── tests/parity.sh                numerical parity vs the reference (3 cases)
└── tools/                         *tests only*: PyTorch reference + comparison scripts
```

## Quick start

```bash
git clone <this repo> && cd ncm
bash scripts/fetch-models.sh        # ~1 GB of weights (not in git)
./run.sh --build                    # build the image (podman or docker)
./run.sh generate                   # 1 sample, seed 7, temperature 0.7 (upstream default)
```

More examples:

```bash
./run.sh generate -n 3 --batch-size 3 --seed 42
./run.sh generate --temperature 0                 # greedy (deterministic)
./run.sh generate --top-k 50 --top-p 0.95 -n 2
./run.sh generate --config configs/generation/sudoku-hard.yaml --prompt "<board>"
./run.sh generate --trajectory                    # show the level-by-level refinement
./run.sh generate -n 8 --out outputs/samples.jsonl # save outputs + token ids as JSONL

./run.sh solve --config configs/generation/sudoku-medium.yaml --limit 50   # accuracy
./run.sh encode --text "Once upon a time"         # BPE tokens + codec codes
./run.sh reconstruct --text "Once upon a time"    # encoder → quantizer → decoder round-trip
./run.sh inspect artifacts/tinystories/generator.pt --filter lm_heads
```

With `docker compose`:

```bash
docker compose run --rm ncm generate -n 2
```

With `make`:

```bash
make build      # image
make run        # one sample
make test       # 15 Rust tests (17 with --features openblas)
make parity     # numerical parity vs the PyTorch reference
make solve      # Sudoku accuracy on the released test sets
make bench      # per-workload timings (to compare machines)
make dist       # archive to move elsewhere (~1.0 GB with the weights)
make report     # regenerate the report figures (docs/figs, SVG + PNG + PDF)
make paper      # rebuild the LaTeX PDF (docs/paper/ncm-rust.pdf)
```

CPU threads: `THREADS=8 ./run.sh generate ...` (matrix multiplications via
OpenBLAS/`gemm` + rayon).

## HTTP API (`ncm serve`)

`ncm serve` loads the model once and exposes it over HTTP, with a small web UI
embedded in the binary (no external assets, inline HTML/JS).

```bash
./run.sh serve                          # http://localhost:8081  (UI + API)
PORT=9000 ./run.sh serve                # different host port
./run.sh serve --addr 127.0.0.1:9000 --threads 8
NCM_PORT=8081 docker compose run --rm --service-ports ncm serve --addr 0.0.0.0:8080
```

| method | path        | description                                    |
|--------|-------------|------------------------------------------------|
| GET    | `/`         | web playground (form + trajectory + token ids)  |
| GET    | `/health`   | `{"status":"ok"}`                              |
| GET    | `/info`     | task, codec levels, vocab, defaults, …          |
| POST   | `/generate` | generation (JSON)                              |

Example:

```bash
curl -s -X POST http://127.0.0.1:8081/generate \
  -H 'content-type: application/json' \
  -d '{"seed": 7, "samples": 2, "batch_size": 2, "temperature": 0.7, "trajectory": true}' | jq
```

```json
{
  "task": "tinystories",
  "seed": 7,
  "temperature": 0.7,
  "top_k": 0,
  "top_p": 1.0,
  "soft_decisions": false,
  "soft_temperature": null,
  "elapsed_ms": 6135,
  "samples": [
    {
      "index": 1,
      "output": "\nOnce upon a time, ...",
      "raw_ids": [12, 438, 447, 260, "..."],
      "board": null,
      "trajectory": [
        {"level": 1, "codes": 1, "text": "..."},
        {"level": 2, "codes": 8, "text": "..."}
      ]
    }
  ]
}
```

Fields accepted by `POST /generate` (all optional, defaults from the config):

| field        | type   | notes                                             |
|--------------|--------|---------------------------------------------------|
| `samples`    | int    | 1…64                                              |
| `batch_size` | int    | 1…64, samples per pass                            |
| `seed`       | int    | same seed + same settings ⇒ same text             |
| `temperature`| float  | `0` = greedy (deterministic)                      |
| `top_k`      | int    | `0` disables it                                   |
| `top_p`      | float  | 0…1 (nucleus)                                     |
| `trajectory` | bool   | also decode every hierarchy prefix                |
| `prompt`     | string | conditional input (Sudoku board or text); required by conditional models |
| `prompt_ids` | array  | alternative to `prompt`: exactly `prefix_len` tokens |
| `soft_decisions` | bool | feed the next level the codebook expectation instead of the sampled code (default from config; Sudoku: `true`) |
| `soft_temperature` | float | temperature of the soft code mixture (Sudoku: `4.0`) |

Errors: `400 {"error": "..."}` for invalid parameters, `500 {"error": "..."}`
for internal failures. The model is immutable and shared: requests can run
concurrently (each one uses the available cores; limit with `--threads`).

Practical notes:

* the server listens on `127.0.0.1` by default (no authentication: do not expose
  it to the internet as it is);
* inside the container use `--addr 0.0.0.0:8080` (`run.sh` already does); the
  default host port is **8081** (`PORT=… ./run.sh serve` to change it), so it
  does not collide with the usual 8080;
* if `localhost` does not answer but `127.0.0.1` does, that is podman/docker's
  IPv4-only forwarding: use `127.0.0.1`;
* there is no streaming: the response arrives when every sample is ready
  (~2.5 s each for TinyStories, ~0.45 s for Sudoku on 16 cores);
* to try it from another device on the LAN: `PORT=8081 ./run.sh serve` and open
  `http://<pc-ip>:8081` (the container listens on `0.0.0.0`).

## Servers Hub

The service can be registered in the local **Servers Hub** dashboard (a small
Rust panel on port 7000) which shows status, health, RAM, version and
start/stop buttons:

| service | container | port | model |
|---|---|---|---|
| `ncm` | `ncm-api` | 8081 | TinyStories (unconditional) |
| `ncm-sudoku` | `ncm-sudoku` | 8082 | Sudoku **medium** (conditional) |
| `ncm-sudoku-easy` | `ncm-sudoku-easy` | 8083 | Sudoku **easy** |
| `ncm-sudoku-hard` | `ncm-sudoku-hard` | 8084 | Sudoku **hard** |

They are *persistent* containers (created once, managed with
`podman start/stop`). After rebuilding the image they must be recreated:

```bash
make api-up               # recreate ncm-api (8081, TinyStories)
make api-up-sudoku        # recreate ncm-sudoku (8082, medium)
make api-up-sudoku-all    # recreate easy (8083) and hard (8084)
make api-down api-down-sudoku api-down-sudoku-all
```

The relevant `[[services]]` blocks for `config.toml` are:

```toml
[[services]]
id = "ncm"
name = "NCM"
subtitle = "Next-Concept Modeling (TinyStories, Rust): unconditional stories — API + playground (:8081)"
accent = "#7ee787"
containers = ["ncm-api"]
port = 8081
url = "http://127.0.0.1:8081/"
health_url = "http://127.0.0.1:8081/health"
version_cmd = "podman exec ncm-api ncm --version 2>/dev/null | head -1"

[[services]]
id = "ncm-sudoku"
name = "NCM Sudoku"
subtitle = "Next-Concept Modeling (Sudoku medium, Rust): board in, solution out (:8082)"
accent = "#d2a8ff"
containers = ["ncm-sudoku"]
port = 8082
url = "http://127.0.0.1:8082/"
health_url = "http://127.0.0.1:8082/health"
version_cmd = "podman exec ncm-sudoku ncm --version 2>/dev/null | head -1"
```

(ditto for `ncm-sudoku-easy` on 8083 and `ncm-sudoku-hard` on 8084). The panel
reloads its config on the fly, so the services appear within a second.

## How the model works (and what was ported)

The TinyStories checkpoint is made of two networks:

1. **Multiscale VQ-VAE codec** (`tokenizer.pt`) — a BPE id (vocab 8192) becomes
   a 384-dimensional latent per position (embedding + GroupNorm), then 12
   residual codebooks with levels `[1, 8, 16, 24, 32, 40, 52, 64, 76, 92, 108,
   128]`. The decoder (one transformer block) maps the latent back to 128 BPE
   tokens.
2. **Coarse-to-fine generator** (`generator.pt`, 88.6M parameters) — a
   transformer with 12 layers/12 heads, 768 dimensions, predicting one level at
   a time: every level is a longer sequence generated *in parallel* with a
   single forward. Block-diagonal attention, per-level RoPE, Q/K RMSNorm, level
   embeddings, heads tied to the codebooks (`tie_heads_to_codebook`), prefix KV
   cache, learned first-level resampling (`learned_l1_cascade`) and
   `quant_resi` (`Phi`: convolution/residual blend).

Mapping with the original:

| Python (upstream)                          | Rust (here)                         |
|--------------------------------------------|-------------------------------------|
| `models/vae.py`, `models/vqvae.py`         | `src/model.rs` (`VqVae`)            |
| `models/quant.py` (multiscale VQ, `Phi`)   | `src/model.rs`                      |
| `models/common.py`, `models/next_concept.py` | `src/model.rs` (`Block`, `Generator`) |
| `tokenization/bpe_tokenizer.py`            | `src/bpe.rs`                        |
| `utils/sample_generation.py`, `utils/generation.py` | `src/pipeline.rs`         |
| `torch.load(...)` of the checkpoints       | `src/pt.rs` + `src/pickle.rs`       |

The default sampling reproduces the reference logic: the level-0 code is drawn
from the checkpoint's unigram distribution, the following levels use
`temperature`/`top-k`/`top-p`, and the final tokens are the decoder argmax (plus
frequency/adjacency penalties if configured).

## Conditional models (Sudoku)

Besides the unconditional text model, the **Sudoku** checkpoints
(`hazyresearch/ncm-checkpoints/sudoku/{easy,medium,hard}`) are conditional:
they take a board as the *prompt* and generate the solution.

```bash
./run.sh generate --config configs/generation/sudoku-medium.yaml --prompt "<board>"
```

The prompt can be written in three equivalent ways:

| form | example |
|---|---|
| 81 cells | `9216.7.8576....2..5.39...` (`1-9`, `0`/`.`/`_` = empty) |
| 89 tokens with separators | `9216.7.85\|76....2..\|...` (one `\|` every 9 cells, 8 in total) |
| 91 tokens | `<BOS>` + 89 + `<BOS>` |

Internally it becomes a 91-token prefix (`query_level0`); the generator predicts
the 12 code levels (`[1,2,4,…,89]`) and the codec decodes the solved board into
89 tokens. `--trajectory` shows the board filling in level by level. With
`temperature: 0` (the checkpoint default) it is **deterministic**: the same board
always gives the same solution.

What had to be added to the Rust port for this checkpoint:

- `query_level0`: learned level-0 queries (`l0_queries`), the "prefix cannot see
  the queries" mask, the prefix-truncated KV cache, and level-0 sampled by the
  generator (no unigram);
- heads **not** tied to the codebooks (`tie_heads_to_codebook: false` →
  per-level `nn.Linear`, with bias);
- Sudoku tokenizer (`src/tokenizer.rs`): 12 symbols, prompt builder, board
  rendering;
- **soft decisions** (`soft_decisions: true, soft_temperature: 4.0`, as in the
  paper's eval configs): the next level receives the probability-weighted
  codebook expectation instead of the sampled code alone — this is what takes
  Sudoku hard from ~85 % to ~90 %;
- API/CLI: `--prompt` / `prompt` / `prompt_ids`, `--soft-decisions` /
  `--no-soft-decisions` / `--soft-temperature`, and a `board` field in the
  response.

The port is deliberately limited to the shipped weights: `predict_level0`
(WMT14), the HF/GPT-2/Qwen tokenizers (XSum/WMT14), frequency penalties and the
cascade GroupNorm are not implemented, and loading fails with an explicit
message. Any checkpoint tensor that is never consumed is reported, so a
different checkpoint cannot silently produce wrong output.

## Sudoku accuracy (released test sets)

`ncm solve` reads the test set's `puzzles.pickle` / `solutions.pickle` (in the
checkpoint directory) and reports the **same metrics** as
`scripts/eval_merge.py`: `solved` (board identical to the solution), `cell`
(percentage of correct cells) and `valid` (the completed grid is legal).

```bash
./run.sh solve --config configs/generation/sudoku-hard.yaml --limit 30
# solving 30 puzzles (sudoku-hard / artifacts/sudoku/hard, offset 0) with 64 per batch, T=0, soft=T=4…
#  solved %    solved   cell %  valid %     time
#     90.00     27/30    98.56    90.00     4.1s
```

Comparison with the paper, CPU, greedy, `make solve` (300 puzzles per
difficulty, ~60 s):

| difficulty | paper (2000) | reference 2000 | **Rust port** (300) | reference (same 300) |
|---|---|---|---|---|
| easy   | 99.55 | 99.55 (1991/2000) | **99.33** (298/300) | 99.33 (298/300) |
| medium | 97.75 | 97.75 (1955/2000) | **98.67** (296/300) | 98.67 (296/300) |
| hard   | 90.05 | 90.00 (1800/2000) | **90.67** (272/300) | 90.67 (272/300) |

Reading the table:

* the **reference 2000** column is the original PyTorch implementation (CPU,
  fp32, `soft_decisions: true`, `soft_temperature: 4.0` as in
  `config/eval/sudoku-*.yaml`): it reproduces the paper (hard 1800/2000 vs
  1801/2000, i.e. one puzzle of difference);
* the **Rust port** column is `ncm solve --limit 300` on the same slice as
  "reference (same 300)": the two numbers **coincide exactly**, solved and cell %
  included (298/300, 296/300, 272/300);
* **soft decisions matter**: on the first 500 puzzles, without them
  (`--no-soft-decisions`) both the Rust port and the reference get
  99.20 / 97.60 / 85.20, against 99.4 / 98.8 / 88.6 with them. That is why the
  paper's numbers did not match the **shipped** `config.yaml` (which does not
  enable them): the repo's `config/eval/*.yaml` add
  `soft_decisions: true, soft_temperature: 4.0`.

The three difficulties are identical in code: only weights, config and (for
eval) the soft decisions change. `ncm solve` accepts `--offset` to evaluate
another slice of the dataset and `--verbose` to print the wrong boards.

## Numerical fidelity

`tools/reference.py` runs the original Python implementation on CPU with greedy
decoding and dumps every intermediate tensor; `ncm generate --temperature 0
--dump <dir>` dumps the same tensors, and `python3 tools/compare.py` diffs them.

```
$ bash tests/parity.sh
== tinystories (unconditional)
codes_L1 … codes_L11   ids equal (every sampled code identical)
final_ids              ids equal 128/128
z_prefix               max|d| = 0
prefix_emb / h_L1 / …  max|d| ≈ 2e-4 (fp32 accumulation order)
FAILURES: 0
== sudoku-medium (conditional)
codes_L1 … codes_L12   ids equal (1, 2, 4, …, 89 codes per level)
final_ids              ids equal 89/89
z_prefix               max|d| = 0
h_L* / zhat_L* / x_L*  max|d| ≈ 2e-5
FAILURES: 0
== sudoku-medium (soft decisions, soft_temperature 4.0)
codes_L1 … codes_L12   ids equal
final_ids              ids equal 89/89
FAILURES: 0
```

In practice: for a given seed/settings the Rust port produces **the same
tokens** as the PyTorch reference. `bash tests/parity.sh` redoes the whole check
(it uses a Python+torch container only for the test, never for inference).

## Performance

On 16 CPU threads and `fp32` (i9-11900K, no GPU):

| workload                        | now | after step 1 only | at the beginning |
|---------------------------------|-----|-------------------|------------------|
| 1 TinyStories sample            | **~2.5 s** | ~2.8-4.3 s | ~4.4 s |
| 4 TinyStories samples, batch 4  | **~4.2 s** | ~5.6 s     | ~15 s |
| 8 TinyStories samples, batch 8  | **~6.6 s** | ~9.5 s     | ~31 s |
| 1 Sudoku board (API)            | **~0.45 s** | ~0.45 s   | ~1.2 s |
| 64 Sudoku puzzles (batch 64)    | **~12.6 s** (0.20 s each) | ~18 s | ~30 s |
| 300 Sudoku puzzles (eval)       | **~62 s** | ~82-90 s   | ~380-450 s |

(weight loading is paid once and reused by `ncm serve`). The Docker image uses
a dynamic OpenBLAS for the projections (`--build-arg NCM_BLAS=0` to disable it)
and two thread pools (OpenBLAS + rayon) at half the cores each: `run.sh` sets
that automatically, `THREADS=n` overrides it. Useful environment variables:
`NCM_PROFILE=1` prints the per-phase time, `NCM_PROFILE=2` the per-op breakdown
inside a block, `NCM_BMM=1` enables the custom batched attention,
`NCM_NO_FASTOPS=1` disables the fused kernels (for A/B measurements).

For reference, the original reports ~13 ms on an H100 in BF16: this port is
meant to run anywhere, without CUDA.

## Optimisations (and what is left)

Profiling (`NCM_PROFILE=1`) showed that **~99 % of the time is in the
transformer blocks**. The first two bottlenecks were *overheads*, not FLOPs, and
were removed by measuring before/after:

| scenario | before | after | speed-up |
|---|---|---|---|
| Sudoku: 30 puzzles (batch 25) | 44 s | **9.1 s** | 4.7x |
| Sudoku: 300 puzzles (eval) | 379-450 s | **~62 s** | ~6x |
| TinyStories: 4 samples (batch 4) | 15.4 s | **4.2 s** | 3.7x |
| TinyStories: 8 samples (batch 8) | 31 s | **6.6 s** | 4.7x |

1. **Projections = one GEMM.** `broadcast_matmul` materialised the weight matrix
   once per batch element (Sudoku: 25 copies of a 512x1536 f32 matrix ≈ 78 MB
   *per call*, dozens of calls per level). `ops::linear` / `ops::matmul_right`
   now flatten the leading dimensions and issue a single 2-D GEMM.
2. **Resampling = precomputed matrices.** `area`/`linear` used to do one op per
   output position (up to ~500 micro-ops per level); the `(in × out)` matrix is
   now precomputed at load time (same formula as PyTorch, values verified by the
   tests) and applied with one GEMM: 1.4x–3.6x on that step
   (`cargo test --release bench_interp -- --nocapture`).

Bonus: candle's GEMMs behave much better with many rows, so `ncm solve` uses
**batch 64** by default (measured: 60 puzzles at batch 10 = 37 s, batch 25 =
25 s, batch 60 = 18 s; beyond 64 the working set stops fitting in cache and it
gets worse).

All of this **without changing the results**: `tests/parity.sh` stays at
`FAILURES: 0` for the three cases and the Sudoku accuracy is identical puzzle by
puzzle (298/300, 296/300, 272/300).

### Parallel elementwise kernels + fused QK-norm/RoPE

`candle` runs element-wise operations **single-threaded**. The fine-grained
profile (`NCM_PROFILE=2`) at batch 64 said: qkv 1.5 s, head copies 0.3 s,
**qk-norm+rope 2.7 s**, **attention 3.9 s**, out projection 0.3 s,
**MLP 7.8 s**. Three kernels fixed that (results verified: two bit-identical,
one within 1e-6):

| step | before | after |
|---|---|---|
| exact GELU (`erf` per element, `4*n_embd` per position) | 7.8 s | **4.2 s** (bit-identical) |
| attention softmax (`exp` over `B*H*T*S`) | 3.9 s | **2.5 s** (bit-identical) |
| `rms_norm` + `RoPE` on q and k (~13 passes) | 2.7 s | **0.12 s** (within 1e-6) |

Step total: Sudoku 64 puzzles **17.4 → 12.5 s**, TinyStories 8 samples
**8.7 → 6.2 s**.

A fully fused attention (scores + softmax + PV in one `CustomOp`, rayon over
batch×heads) was implemented and **discarded**: −10 % on the `sdpa` bucket at
batch 64, nothing overall, worse at batch 1 — the batched matmuls were not the
bottleneck. It is not in the tree.

### Dynamic BLAS (`--features openblas`, enabled in the image)

The batch-1 gap was GEMM quality: projections now go through CBLAS on
`libopenblas` (opt-in feature, `NCM_BLAS` in the Docker build). A/B measured
with the same source and the same thread count (8+8), min of 3 runs:

| workload | `gemm` (default) | OpenBLAS | speed-up |
|---|---|---|---|
| TinyStories, 1 sample | 6.6 s | **2.6 s** | **2.6x** |
| TinyStories, 8 samples | 10.5 s | **8.7 s** | 1.2x |
| Sudoku, 16 puzzles (batch 1) | 16.5 s | **7.1 s** | **2.3x** |
| Sudoku, 64 puzzles (batch 64) | 20.2 s | 21.0 s | 0.96x |

So: a large win on interactive latency, neutral (or −4 %) on the batched
evaluation. The default `cargo build` still has **no native dependency**; the
Docker image enables the BLAS and installs `libopenblas0` at runtime.

What is left, in order of payoff:

* **small-M GEMMs** (batch 1: matrices are 29×512×1536 and portable kernels
  reach ~25 GFLOPS against the ~300-800 GFLOPS of oneDNN/MKL with AVX-512). The
  candle `mkl` feature was tried and does not link here (duplicate symbols with
  static `intel-mkl-src`), so it is not enabled;
* **fused attention**: tried (`src/bmm.rs`, `CustomOp2` with rayon over
  batch×heads, `NCM_BMM=1`): −7 % on the Sudoku eval but **+20 %** on TinyStories,
  where `gemm`'s internal threading is already enough. Left **opt-in**, off by
  default;
* batches beyond 64, f16/bf16, layer-norm fusion: marginal or accuracy-risky.

## Declared limits

The port covers the architecture of the **TinyStories** checkpoints
(unconditional text) and **Sudoku easy/medium/hard** (conditional,
`query_level0`, `nn.Linear` heads): `use_rope`, `block_diagonal`,
`learned_l1_*`, `quant_resi` blend, `dec_layers=1`, `compression_factor=1`.
Variants unused by these weights are **not** silently ignored: loading fails
with an explicit message (e.g. `ctx_encoder`, `post_upsample_conv`,
`use_flex_attention`, CFG, conditional datasets, `shared_output_head`,
BF16/CUDA). Every unconsumed checkpoint tensor is reported, so a different
checkpoint cannot produce wrong output without a warning.

## Weights

The weights are **not in the repository** (`artifacts/` is in `.gitignore`):
download them from Hugging Face with `bash scripts/fetch-models.sh` (or
`... all` for the easy/hard difficulties too). Both collections are released
under the MIT license:
[`hazyresearch/ncm-checkpoints`](https://huggingface.co/hazyresearch/ncm-checkpoints)
and
[`hazyresearch/ncm-datasets`](https://huggingface.co/datasets/hazyresearch/ncm-datasets).
Keeping them out of git also avoids GitHub's limits (100 MB per file — the `.pt`
files go up to 356 MB) and LFS quota usage.

## Documentation

* [`docs/PAPER.md`](docs/PAPER.md) — **technical report** (English): abstract,
  verification, performance with before/after figures, footprint, discussion,
  and an *outlook* section on a Python-free execution layer for multimedia and
  text models. Figures in `docs/figs/`, regenerated with
  `cargo run --release --example charts`.
* [`docs/paper/ncm-rust.pdf`](docs/paper/ncm-rust.pdf) — the same report in
  LaTeX (4 pages, arXiv/workshop style; source in `docs/paper/ncm-rust.tex`,
  `make paper` to rebuild).
* [`docs/PORT-NOTES.md`](docs/PORT-NOTES.md) — porting notes: module-by-module
  mapping with the original code, the parity method and numbers, reproduction of
  the paper's table, the performance work (with before/after numbers and the
  discarded experiments), limits and open questions for the authors.
* [`docs/MOVING-TO-ANOTHER-MACHINE.md`](docs/MOVING-TO-ANOTHER-MACHINE.md) —
  how to package and move everything to another machine (`make dist`), first
  run, `make bench` to compare timings, host-specific notes.

## References

* Paper: *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*
  (arXiv:2610.14162)
* Original code: <https://github.com/HazyResearch/ncm> (MIT)
* This port: dual-licensed **MIT OR Apache-2.0** (`LICENSE-MIT`,
  `LICENSE-APACHE`), with the attribution required by Apache-2.0 in `NOTICE` and
  the upstream MIT text in `LICENSES/MIT-upstream.txt`. The authors' Python code,
  used as the oracle in the parity tests, is vendored in `tools/upstream/` with
  its own license.
* **Unofficial** project: not affiliated with or endorsed by Stanford,
  HazyResearch or the authors of the paper; the weights are not redistributed
  here.
