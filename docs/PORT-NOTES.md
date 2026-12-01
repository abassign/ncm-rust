# NCM → Rust: implementation and verification notes

Notes for the authors of *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine
Text Generation* (arXiv:2610.14162) and for anyone re-implementing the released
checkpoints outside PyTorch.  Everything below was produced with the code in
this directory; every number is reproducible with the commands shown.

---

## 1. Scope

A from-scratch **inference-only** implementation in Rust (no PyTorch, no Python
at runtime) of the released NCM checkpoints, plus a CPU benchmark/eval harness
and an HTTP service.

* language/model: Rust 2021, `candle-core` 0.9 (CPU), `rayon`, `axum`
* weights: read directly from the original `*.pt` archives (`zip` + a small
  pickle reader, `src/pickle.rs` / `src/pt.rs`), so no conversion step is needed
  and the shipped files stay byte-identical
* checkpoints covered:
  * `tinystories` (unconditional text, 88.6M generator + 36.4M codec)
  * `sudoku/{easy,medium,hard}` (conditional, `query_level0`, untied heads)
* precision: **fp32** (the reference's bf16 autocast is a CUDA optimisation; on
  CPU we compare against the reference in fp32)

Module mapping:

| reference (Python) | this port (Rust) |
|---|---|
| `models/vae.py`, `models/vqvae.py` | `src/model.rs` (`Block`, `VqVae`) |
| `models/quant.py` (multiscale RVQ, `Phi`, learned L1 cascade) | `src/model.rs` (`VqVae`) |
| `models/common.py`, `models/next_concept.py` | `src/model.rs` (`Block`, `Generator`) |
| `tokenization/bpe_tokenizer.py` | `src/bpe.rs` |
| `tokenization/sudoku_tokenizer.py` | `src/tokenizer.rs` |
| `utils/sample_generation.py`, `utils/generation.py` | `src/pipeline.rs` |
| `scripts/eval_shard.py` + `eval_merge.py` (`metric: exact`) | `src/main.rs` (`ncm solve`) |
| — (new) | `src/api.rs`, `src/server.rs`, `ui/index.html`, `src/bmm.rs` |

Unsupported features fail loudly instead of being ignored: the loader reports
every checkpoint tensor that the port never consumed, so a different checkpoint
cannot silently produce wrong output.

---

## 2. Fidelity: token-for-token parity with PyTorch

Method: run the reference implementation (`tools/upstream/`, unmodified) on CPU
with **greedy** decoding and dump every intermediate tensor
(`tools/reference.py`); run the Rust binary with `--dump`; diff
(`tools/compare.py`).  `bash tests/parity.sh` does all of it in containers.

```
== tinystories (unconditional)
codes_L1 … codes_L11      ids equal (8, 16, …, 128 codes per level)
final_ids                ids equal 128/128
z_prefix                 max|d| = 0
h_L*, zhat_L*, logits_L* max|d| ≤ 2e-4   (fp32 accumulation order)
FAILURES: 0

== sudoku-medium (conditional, hard decisions)
codes_L1 … codes_L12      ids equal (1, 2, 4, …, 89 codes per level)
final_ids                ids equal 89/89
h_L*, zhat_L*, x_L*      max|d| ≈ 2e-5
FAILURES: 0

== sudoku-medium (soft_decisions=true, soft_temperature=4.0)
codes_L1 … codes_L12      ids equal
final_ids                ids equal 89/89
FAILURES: 0
```

Two independent checks on top of that:

* **BPE tokenizer**: identical ids to `BPETokenizer` on ASCII, unicode,
  punctuation, tabs/newlines, special tokens (`cargo test`).
* **Resampling**: the `area` / `linear` interpolation matrices are verified
  against `F.interpolate` values (`tools/interp_ref.py`, `cargo test`).

---

## 3. Sudoku accuracy: reproducing the paper's table

`ncm solve` implements the same metric as `scripts/eval_merge.py::exact`
(board equality, cell accuracy, validity check), greedy decoding.

| setting | easy | medium | hard |
|---|---|---|---|
| paper (2000 puzzles, H100 bf16) | 99.55 | 97.75 | **90.05** |
| reference PyTorch, CPU fp32, **soft decisions**, 2000 | 99.55 | 97.75 | 90.00 |
| Rust, 300, soft decisions | 99.33 | 98.67 | 90.67 |
| reference PyTorch, 300, soft decisions | 99.33 | 98.67 | 90.67 |
| Rust, 500, **no soft decisions** | 99.20 | 97.60 | 85.20 |
| reference PyTorch, 500, no soft decisions | 99.20 | 97.60 | 85.20 |

Rust and the reference agree **exactly** on the same puzzle slices (solved
count and cell percentage); the reference reproduces the paper (1800/2000 vs
1801/2000 on hard, i.e. one puzzle).

### Finding worth flagging

The `config.yaml` shipped **with the checkpoints** on the Hub does not enable
soft decisions, while `config/eval/sudoku-*.yaml` in the repository does:

```yaml
generation:
  soft_decisions: true
  soft_temperature: 4.0
```

Reproducing from the checkpoint config alone therefore lands ~5 points lower on
hard (85.2% vs 90.05% on the first 500 puzzles; 86.3% on the full set).
Enabling them is what closes the gap — worth a line in the model cards/README.

Implementation detail that cost some time: with `tie_heads_to_codebook` the
tied head keeps a *non-persistent* copy of the codebook plus
`d_scale = E_sq.mean()` computed at construction time, so the ceiling depends on
loading `tokenizer.pt` **before** building the generator.  A port that builds
the generator first and loads weights afterwards silently produces wrong
logits (the tied codebook would be the random initialisation).

---

## 4. Performance work (CPU)

Reference point: the same workload takes ~0.07 s/puzzle in PyTorch on this
machine (16 cores, oneDNN/AVX-512) versus ~0.9 s/puzzle for the first working
Rust version.  Profiling (`NCM_PROFILE=1`) showed ~99% of the time inside the
transformer blocks, and two *overheads* (not FLOPs) dominated:

1. **Projections were materialising the weight matrix once per batch element.**
   `broadcast_matmul(x, Wᵀ)` copies `Wᵀ` for every element of the batch
   dimension; with Sudoku at batch 25 that is 25 copies of a 512×1536 f32
   matrix (~78 MB) *per call*, dozens of calls per level.  Flattening the
   leading dimensions into one 2-D GEMM (`ops::linear`,
   `ops::matmul_right`) removed it.
2. **Resampling was one tiny operation per output position.**
   `area`/`linear` interpolation up to 128 positions built the result with
   `narrow`+`mean`+`cat`: up to ~500 micro-ops per level.  A precomputed
   `(in × out)` matrix plus one GEMM gives 1.4×–3.6× on that step
   (`cargo test --release bench_interp -- --nocapture`).

Measured effect (same results, verified with the parity suite):

| workload | before | after | speed-up |
|---|---|---|---|
| Sudoku, 30 puzzles, batch 25 | 44 s | **9.1 s** | 4.7× |
| Sudoku, 300 puzzles (eval) | 379-450 s | **~82 s** (0.29 s/puzzle) | ~4.8× |
| TinyStories, 4 samples | 15.4 s | **5.6 s** | 2.7× |
| TinyStories, 8 samples | 31 s | **9.5 s** | 3.3× |

Batch size matters for the same reason (tall-skinny GEMMs): Sudoku eval, per
puzzle — batch 10: 0.62 s, 25: 0.42 s, 60: **0.29 s**, 120: 0.36 s.  `ncm solve`
defaults to 64.

Single-request latency (batch 1, what an interactive user sees) did **not**
improve (~0.9 s Sudoku, ~3.2 s TinyStories): there the limit is GEMM efficiency
with M ≈ 29 rows (~25 GFLOPS), not overhead.  Things tried and rejected:

* `-C target-cpu=x86-64-v3` — no change (`gemm` already dispatches at runtime);
* candle's `mkl` feature — does not link here (duplicate symbols with static
  `intel-mkl-src`);
* a custom batched-matmul op with rayon over `batch×heads` (`src/bmm.rs`,
  `NCM_BMM=1`): **-7%** on the Sudoku eval but **+20%** on TinyStories, because
  `gemm`'s internal threading threshold already covers the larger matrices.
  Kept, documented, off by default.

Remaining gap vs PyTorch on the batch-1 path was GEMM quality (portable `gemm`
vs oneDNN/MKL kernels) — a fused attention kernel does not fix it.  Switching
the projections to a **dynamic system BLAS** (`--features openblas`, CBLAS on
`libopenblas`) does: same source, 8+8 threads, min of 3 runs,

| workload | `gemm` | OpenBLAS | |
|---|---|---|---|
| TinyStories, 1 sample | 6.6 s | **2.6 s** | 2.6x |
| TinyStories, 8 samples | 10.5 s | **8.7 s** | 1.2x |
| Sudoku, 16 puzzles (batch 1) | 16.5 s | **7.1 s** | 2.3x |
| Sudoku, 64 puzzles (batch 64) | 20.2 s | 21.0 s | 0.96x |

**Then the profile moved.** With the BLAS in place the batch-64 Sudoku eval was
still ~5x the PyTorch time, so the block was instrumented per phase
(`NCM_PROFILE=2`): qkv 2.0 s, head reshapes 0.3 s, **qk-norm+RoPE 3.5-5.1 s**,
**attention 4.9 s**, out-projection 0.4 s, **MLP 4.8-5.7 s**.  The three biggest
items were all *elementwise*, not BLAS:

* `candle`'s unary ops are single-threaded.  The exact GELU evaluates a f64
  `erf` per element on the widest tensor of the block (`4 * n_embd` per
  position, ~340M evaluations per batch-64 eval), and the attention softmax
  evaluates `exp` over `B*H*T*S` (~120M);
* `rms_norm` (QK-norm) followed by `apply_rope` is ~13 traversals of q and k.

Three parallel/fused kernels (in `src/fastops.rs`) fixed that, keeping the
arithmetic identical so the parity tests still pass:

| step | before | after | note |
|---|---|---|---|
| GELU (exact `erf`) | 4.8-9.2 s | 4.8 s | bit-identical to `Tensor::gelu_erf` |
| attention softmax | ~5.7 s | 3.2 s | bit-identical to `candle_nn::ops::softmax` |
| `rms_norm`+`RoPE` fused | 3.5-5.1 s | 0.2-0.4 s | within 1e-6 (one pass instead of 13) |

Net effect on this step: Sudoku 64 puzzles 17.4 → **12.5 s**, TinyStories
8 samples 8.7 → **6.2 s**, single Sudoku request ~0.45 s.

Tried and **not** adopted: a fully fused attention (scores + softmax + PV in one
`CustomOp3`, rayon over `batch*heads`, in-cache softmax).  It was ~10% faster on
the `sdpa` bucket at batch 64 and neutral/slower at batch 1, i.e. the batched
matmuls were not the bottleneck; the code is not in the tree.  The lesson:
*measure per phase before writing a kernel* — in this model the arithmetic is
not the problem, the missing parallelism and the number of passes are.

Two lessons from the BLAS step:

* the matmul is a `CustomOp2`, so the operands are borrowed from candle's
  storage (no per-call copy of the weights) and the weight keeps its
  `(out, in)` layout: CBLAS is asked for a *transposed* right-hand side
  (`transb=Trans`, `ldb=in`) instead of transposing it every call.  The
  non-transposed path needs `ldb=out` — getting that wrong is silently
  catastrophic, and CBLAS' `parameter number 8 had an illegal value` on stderr
  was what caught it;
* two thread pools (OpenBLAS pthreads + rayon) oversubscribe: the sweet spot is
  half the cores each.  With everything at 16 threads the batched eval actually
  regressed by ~20%.

The default `cargo build` has no native dependency; the Docker image enables the
feature and installs `libopenblas0` at runtime.

---

## 5. Reproducing everything

```bash
# parity against the reference (3 comparisons, containers)
bash tests/parity.sh

# Sudoku accuracy on the released test sets
./run.sh solve --config configs/generation/sudoku-hard.yaml --limit 300

# reference numbers (CPU PyTorch), e.g. full test set with soft decisions
podman run --rm -v "$PWD":/work -w /work ncm-ref \
  python tools/reference_solve.py --config artifacts/sudoku/hard/config.yaml \
  --limit 2000 --soft-temperature 4.0

# profile a single generation
NCM_PROFILE=1 ./target/release/ncm generate --temperature 0
```

The `tools/` directory holds the reference scripts and a copy of the upstream
Python modules (MIT, `LICENSES/MIT-upstream.txt`); it is not part of the runtime
image. This port itself is dual-licensed, MIT OR Apache-2.0 (`LICENSE-*` + `NOTICE`).

---

## 6. Open questions for the authors

1. Are there plans to ship a framework-neutral export (safetensors + config) or
   to publish `config/eval/*.yaml` next to the Hub checkpoints?  Today the
   shipped `config.yaml` lacks the `soft_decisions`/`soft_temperature` values
   that the reported Sudoku numbers depend on.
2. Is the difference between the three `sudoku/*/tokenizer.pt` files only the
   codebook (same architecture / same tokenizer), or should we expect
   difficulty-specific training of the codec as well?
3. For the LM1B/OWT unconditional models, is `level0_unigram` intended to be
   sampled per position independently (as in `sample_generation.py`) or drawn
   once per sample?
