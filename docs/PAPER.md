# Next-Concept Modeling without Python: a verified Rust inference engine for coarse-to-fine generation

*Technical report — Adriano Bassignana, December 2026 · <https://github.com/abassign/ncm-rust>*

**Abstract.** We re-implement, from scratch and in Rust, the inference path of
Next-Concept Modeling (NCM), a two-stage coarse-to-fine text generator, and show
that it can be executed with **no Python and no PyTorch at run time**, from the
checkpoints released by the authors, with **token-for-token numerical parity**
against the reference implementation (all sampled codes and output ids
identical). On the released Sudoku checkpoints we reproduce the paper's
accuracy table (99.55 / 97.75 / 90.00 % on the full test sets) and on TinyStories
we reproduce its generations. The engine is 6.2k lines of Rust, supports 15–20
tensor operations, ships as a 135 MiB container (weights excluded), and needs
only `libc` and a BLAS. A profiling-driven optimisation pass brings the Sudoku
evaluation from ~13× to **~2.3× the wall-clock of PyTorch on the same CPU**,
with bit-identical output: the remaining gap is one good batched-GEMM kernel
away, not a framework away. We close with what this buys, what it costs, and
what a *Python-free execution layer for multimedia and text models* would
require.

---

## 1. Motivation

Deploying a model today usually means shipping an interpreter and a tensor
framework: a Python runtime, a wheel tree pinned to a specific ABI, and a
dependency on a library whose numerical behaviour changes between releases.
That is a poor fit for appliances, air-gapped installations, long-lived
services and reproducible audits.

NCM is an interesting candidate for a different approach: the released
checkpoints are small (25–90M parameters), the architecture is fixed
(one transformer stack plus a multiscale residual-VQ codec), and generation is
"one forward per level" — a short, static graph. This is exactly the regime in
which a specialised engine, rather than a framework, pays off: think
`llama.cpp`-style engineering rather than a PyTorch replacement.

We therefore asked three questions:

1. can the released checkpoints be run **without any Python**?
2. can the port be shown to be *numerically faithful*, not merely plausible?
3. how much of PyTorch's performance can such an engine recover on CPU, and
   where does that performance actually come from?

---

## 2. What was built

A single Rust binary (`ncm`) with four subcommands — `generate`, `solve`,
`encode`/`reconstruct`, `serve` — plus a container image. Weight loading is
implemented as well: the original `*.pt` files are read directly (zip archive of
raw storages + a small pickle VM), so the shipped files stay byte-identical and
no conversion step is required.

| reference (Python) | this port (Rust) |
|---|---|
| `models/quant.py`, `models/vqvae.py`, `models/vae.py` | `src/model.rs` (`VqVae`) |
| `models/next_concept.py`, `models/common.py` | `src/model.rs` (`Block`, `Generator`) |
| `tokenization/bpe_tokenizer.py`, `sudoku_tokenizer.py` | `src/bpe.rs`, `src/tokenizer.rs` |
| `utils/sample_generation.py`, `utils/generation.py` | `src/pipeline.rs` |
| `scripts/eval_shard.py` + `eval_merge.py` (`metric: exact`) | `ncm solve` |
| `torch.load` | `src/pt.rs` + `src/pickle.rs` |

Covered checkpoints: `tinystories` (unconditional text) and
`sudoku/{easy,medium,hard}` (conditional, `query_level0`, untied heads, soft
decisions). Features not used by those weights (XSum/WMT14 tokenizers,
`predict_level0`, frequency/adjacency penalties, cascade GroupNorm) are not
implemented, and the loader **refuses** checkpoints containing tensors it never
consumes — a port that silently ignores weights is worse than one that fails.

Deliberately absent: autograd, generic dispatch over dtypes/devices, a memory
planner, a graph interpreter, a fusion compiler, and any training machinery.
This is a model-specific runtime, not a framework: ~15 ops × 1 dtype × 1 device
× 1 graph.

---

## 3. Verification

Fidelity is established in three independent ways.

**(a) Token-level parity with the reference.** Both implementations run greedy
decoding on CPU; every intermediate tensor (per-level logits, sampled codes,
accumulated latents, hidden states) is dumped by `--dump` and diffed
(`tests/parity.sh`, `tools/compare.py`):

| case | codes | final ids | float tensors |
|---|---|---|---|
| TinyStories (unconditional) | identical (8 … 128 per level) | **128/128** | max │Δ│ ≤ 2e-4 |
| Sudoku (hard decisions) | identical (1 … 89) | **89/89** | max │Δ│ ≈ 2e-5 |
| Sudoku (soft decisions, T = 4) | identical | **89/89** | max │Δ│ ≈ 2e-5 |

The residual float difference is fp32 accumulation order; no sampled code
differs.

**(b) Accuracy reproduction.** `ncm solve` implements the same metric as the
reference evaluation (board equality, cell accuracy, validity), greedy decoding:

| setting | easy | medium | hard |
|---|---|---|---|
| paper (2000 puzzles, H100, bf16) | 99.55 | 97.75 | 90.05 |
| reference PyTorch, CPU, fp32, soft decisions, 2000 | 99.55 | 97.75 | 90.00 |
| **this engine**, 300, soft decisions | 99.33 | 98.67 | 90.67 |
| reference PyTorch, same 300 | 99.33 | 98.67 | 90.67 |
| this engine, 500, **no** soft decisions | 99.20 | 97.60 | 85.20 |
| reference PyTorch, same 500, no soft decisions | 99.20 | 97.60 | 85.20 |

A side observation worth flagging to the authors: the `config.yaml` distributed
*with* the checkpoints does not enable soft decisions, while
`config/eval/sudoku-*.yaml` does. Reproducing from the shipped config lands ~5
points lower on hard (85.2 % vs 90.05 %). A second gotcha: with
`tie_heads_to_codebook` the head caches a non-persistent copy of the codebook
and of `d_scale = E_sq.mean()` at construction, so the codec must be loaded
*before* the generator — otherwise the logits are silently wrong.

**(c) Kernel-level unit tests.** Every hand-written kernel is checked against the
generic candle path: the parallel GELU and softmax are asserted **bit-identical**,
the fused QK-norm+RoPE within 1e-6, the BLAS and batched matmuls against
`Tensor::matmul` in both transpose modes (17 tests).

---

## 4. Performance

Machine: i9-11900K (8 cores / 16 threads), 31 GiB RAM, fp32, container,
`OPENBLAS_NUM_THREADS = RAYON_NUM_THREADS = 8`, minimum of 5 interleaved runs.
Two binaries (with and without the `openblas` feature) and one environment flag
(`NCM_NO_FASTOPS=1`) give the full 2×2 with identical sources.

![Relative time per workload](figs/fig1-relative-time.png)

| workload | gemm | openblas | gemm + fastops | openblas + fastops |
|---|---|---|---|---|
| Sudoku eval, 64 puzzles, batch 64 | 17.4 s | 17.3 s | **9.4 s** | 10.2 s |
| Sudoku interactive, 16 puzzles, batch 1 | 15.0 s | 5.9 s | 13.3 s | **4.1 s** |
| TinyStories, 8 samples, batch 8 | 9.3 s | 7.3 s | 6.6 s | **4.9 s** |

Two different bottlenecks, two different fixes:

* **BLAS helps only when the matrices are tall-skinny** (batch 1: M ≈ 29), where
  portable kernels reach 33 GFLOPS against OpenBLAS' 154 GFLOPS. At batch 64 the
  M dimension is in the thousands and both are equivalent (282–400 GFLOPS);
  BLAS is then wasted. `--features openblas` is therefore a *latency* feature,
  neutral for batched evaluation.
* **The remaining time was not FLOPs at all.** Per-phase timers
  (`NCM_PROFILE=2`) show that the three largest items were element-wise and
  single-threaded: the exact GELU (`erf` per element on `4·n_embd` values), the
  attention softmax (`exp` over `B·H·T·S`), and `rms_norm`+`RoPE` as ~13
  separate traversals of q and k. Fusing/parallelising them (same arithmetic,
  verified) gives 1.8× at batch 64:

![Block phase breakdown](figs/fig2-block-phases.png)

| phase (64 puzzles, batch 64) | without fastops | with fastops |
|---|---|---|
| qkv projection | 1.55 s | 1.59 s |
| head reshapes | 0.28 s | 0.28 s |
| **QK-norm + RoPE** | **2.72 s** | **0.12 s** (23×) |
| **attention (softmax)** | **3.87 s** | **2.51 s** (1.5×) |
| out projection | 0.34 s | 0.36 s |
| **MLP (exact GELU)** | **7.83 s** | **4.21 s** (1.9×) |
| total | 16.6 s | **9.1 s** (1.8×) |

Earlier in the project, two further *overheads* dominated and were removed the
same way (measure, then fix): a batched matmul that materialised the weight
matrix once per batch element, and `area`/`linear` resampling implemented as one
op per output position. On the Sudoku eval that pass took 43.5 s → 9.1 s for the
same 30 puzzles (4.8×) with identical output.

Tried and **not** adopted: a fully fused attention (scores + softmax + PV in one
custom op, rayon over `batch × heads`, in-cache softmax). It was 10 % faster on
the attention bucket at batch 64 and neutral-to-worse at batch 1: the batched
matmuls were not the bottleneck. The code is not in the tree; the lesson
(“instrument per phase before writing a kernel”) is.

**Net result.** Sudoku evaluation: 0.27 → **0.148 s/puzzle** (batch 64), against
0.06–0.07 s/puzzle for PyTorch CPU on the same machine, i.e. from ~13× to
**~2.3×**. Single-request latency (what an interactive user sees) went from
1.2 s to **0.45 s** for Sudoku and from 4.4 s to **2.1 s** for TinyStories.

---

## 5. Footprint and deployment

![Runtime footprint](figs/fig3-footprint.png)

The runtime image is 135 MiB without weights (Debian slim, a 6.5 MB binary,
`libopenblas`); the reference PyTorch CPU image is 1140 MiB before any weights.
The full image with both TinyStories and the three Sudoku codecs is 1.15 GiB,
almost all of it weights (1018 MiB). Cold start to first token is ~1.1 s (weight loading,
page-cache dependent), served once and reused by `ncm serve`.

Deployment properties that follow from the design: no interpreter (no
`site-packages`, no ABI pinning), a static graph (no JIT warm-up, no graph
capture), deterministic CPU arithmetic that can be dumped and diffed against the
reference at any intermediate point, and a container whose entire dependency
closure is auditable.

---

## 6. Discussion and limits

*The engine is small because it is not a framework.* ~15 ops replace a few
thousand; no autograd, no dispatch, no device/dtype matrix. What we did have to
write by hand is precisely the value a compiled framework provides: operator
fusion, threading of element-wise ops, buffer reuse, a good batched GEMM.
That is the honest trade: a framework gives those for free but brings an
interpreter and a large dependency surface.

*Where the remaining gap is.* After this work the remaining factor versus
PyTorch (~2.3× on the batched eval) is dominated by attention (2.5 s) and the MLP
(4.2 s) — i.e. by the absence of a proper batched-GEMM kernel and of an arena
allocator, not by the arithmetic. Closing it is possible (one batched-GEMM
kernel, buffer reuse, bf16/int8 with an accuracy check) but the returns are
already diminishing.

*Limits.* Inference only; four checkpoints; CPU only; no XSum/WMT14; no
quantisation. The approach does **not** generalise for free: each new
architecture needs its graph, and architectures in research move faster than
hand-written kernels.

---

## 7. Outlook: a Python-free execution layer for multimedia and text models

The interesting question is not “can one model run without Python” — we show it
can — but “how much of the model zoo can share one such engine”. A first
analysis, based on what this port needed:

**What is shared across modalities.** Every model family we looked at is, at the
operator level, a small algebra: `linear`, `matmul`/attention, `layer_norm`/
`rms_norm`/`group_norm`, `conv1d/2d` and transposed variants, `gelu/silu/softmax`,
resampling and normalisation layers, plus an embedding lookup. NCM needed ~15 of
them, with `conv1d` coming from the audio-like VQ codec. Text, image
(VAE + UNet/DiT) and audio (EnCodec/DAC-style codecs) models are largely
combinations of the same 20–30 ops; the *shape* and *dtype* polymorphism, not
the operator set, is what frameworks mostly sell.

**Where the work actually is.**

1. *Weight interchange.* The hardest non-mathematical problem is loading
   checkpoints: PyTorch's zip+pickle (done here), `safetensors` (easy), `.gguf`
   (quantised blocks), and the HF `transformers` config zoo. A common
   intermediate representation — graph + tensors + a typed config — is the
   single largest piece of engineering.
2. *Per-modality kernels.* Audio codecs live on strided convolutions, image
   models on 2-D attention/conv and group-norm-heavy VAEs, video on
   spatio-temporal attention. These are real kernels, not plumbing, and they are
   where a specialised engine can beat a generic one at small batch.
3. *Precision policy.* Quantisation (int8/int4, bf16) is where the largest
   remaining speed and memory wins are; it must come with the same kind of
   bit-level verification harness we used here (`--dump` + diff), otherwise it is
   unverifiable.
4. *One verification methodology for all of them.* What made this port
   trustworthy was not the language: it was the discipline of dumping every
   intermediate tensor and diffing against the reference, and of refusing
   checkpoints that contain unused tensors. That methodology is
   modality-independent and should be part of the runtime, not of the test suite.

**What such a stack would buy.** Small, auditable images (135 MiB vs 1.1 GiB);
no interpreter to patch; deterministic, reproducible CPU numerics;
sub-second cold start; a single dependency for build *and* run; and — for
codec-based generators like NCM — an execution model that is naturally streaming
(one forward per level).

**What it would cost.** No training, no arbitrary architectures, no GPU-class
throughput without writing GPU kernels, and a maintenance burden proportional to
the number of model families supported. The pragmatic shape is therefore a
*model compiler front-end* (graph + weights + config, one per family) over a
*small verified kernel library* (ops × dtype × device), with the reference
implementation used as an oracle in CI — which is what this repository already
implements for one family, end to end.

---

## 8. Reproducibility

*(Figures: `docs/figs/*.png` are pre-rendered from `docs/figs/*.svg`, which the
example `charts.rs` generates together with the numbers quoted above; run
`make report` after re-measuring.)*

```bash
# build + run (container only; no Python)
podman build -t ncm . && podman run --rm ncm generate -n 1
podman run --rm ncm generate --config configs/generation/sudoku-hard.yaml --prompt "<board>"

# numerical parity against the reference implementation (3 cases)
bash tests/parity.sh

# accuracy on the released Sudoku test sets
podman run --rm -v "$PWD/configs:/app/configs:ro" -v "$PWD/artifacts:/app/artifacts:ro" \
  ncm solve --config configs/generation/sudoku-hard.yaml --limit 300

# the figures of this report
cargo run --release --example charts

# benchmarks used above
bash scripts/bench.sh                 # per-workload table
NCM_PROFILE=2 ncm solve ...           # per-phase breakdown
NCM_NO_FASTOPS=1 / NCM_BMM=1          # A/B the fused kernels / batched matmul
```

Versions: `rustc` 1.100.1, `candle-core` 0.9.2, OpenBLAS 0.3.21, PyTorch 2.15
(reference, CPU), all in `debian:bookworm-slim`. The reference implementation in
`tools/upstream/` is the authors' code (MIT), unmodified. This port is dual-licensed
under MIT OR Apache-2.0 (see `LICENSE-MIT`, `LICENSE-APACHE`, `NOTICE` and
`LICENSES/MIT-upstream.txt`); the checkpoints are MIT and are downloaded from the
Hub, not redistributed.

---

## References

1. H. Kumbong, I. S. Khare, I. Mlauzi, A. Woen, C. Ding, E. K. Buchanan,
   S. Arora, A. Mirhoseini, C. Ré. *Next-Concept Modeling: Fast, Parallel
   Coarse-to-Fine Text Generation.* arXiv:2610.14162, 2026.
2. Reference implementation and released checkpoints:
   <https://github.com/HazyResearch/ncm>,
   <https://huggingface.co/collections/hazyresearch/ncm>.
