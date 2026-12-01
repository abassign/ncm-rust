# Moving the project to another machine

Everything you need is in this directory: Rust code, weights, configs,
Dockerfile, UI, parity tests and documentation. No absolute paths, no
Python/PyTorch at run time, no GPU.

## 1. Create the archive

```bash
make dist                  # ncm-YYYYMMDD.tar.zst  (~941 MB with the weights) + sha256
make dist-code             # code/config/docs only (~1 MB), weights re-downloaded
```

`make dist` excludes `target*`, `outputs/`, the parity dumps and the private
docs. The weights are inside; if you prefer not to move them, use `dist-code`
and then `bash scripts/fetch-models.sh` (or `... all` for easy/hard too) on the
new machine.

On the destination machine:

```bash
tar --zstd -xf ncm-YYYYMMDD.tar.zst -C /path/ncm
cd /path/ncm
```

## 2. First run

You only need `podman` (or `docker`) and network access to build the crates the
first time (~90 s: `rust:1-slim-bookworm` + dependencies; the crates stay in the
toolchain image cache, the binary is compiled in an image layer).

```bash
make build                 # or: ./run.sh --build
# without the system BLAS (no native dependency, ~5-30% slower at batch 1):
# podman build --build-arg NCM_BLAS=0 -t ncm:local .
./run.sh generate          # 1 TinyStories story
./run.sh generate --config configs/generation/sudoku-hard.yaml --prompt "<board>"
```

Check that everything is healthy:

```bash
podman run --rm -v "$PWD":/work -w /work \
  -v ncm-cargo-registry:/usr/local/cargo/registry rust:1-slim-bookworm \
  cargo test --release            # 15 tests: BPE, interpolation, prompt/board, kernels
bash tests/parity.sh              # numerical parity vs PyTorch (builds a Python+torch image)
```

`tests/parity.sh` is the only step that uses PyTorch: it builds an `ncm-ref`
image (`tools/Dockerfile.ref`, Python + torch CPU) and diffs the intermediate
tensors. It is not needed for inference. Note that the BPE tests skip themselves
when `artifacts/` is missing (the weights are not in git).

## 3. Measure the new machine

```bash
make bench                 # table with CPU, threads, per-workload timings
THREADS=8 make bench       # while limiting the pools
```

Reference values (i9-11900K, 16 threads, fp32, container):

| workload | time | per item |
|---|---|---|
| tinystories, 1 sample (with load) | 2.5 s | – |
| tinystories, 4 samples (batch 4) | 4.2 s | 1.05 s |
| tinystories, 8 samples (batch 8) | 6.6 s | 0.82 s |
| sudoku-medium, 64 puzzles (batch 64) | 12.6 s | 0.198 s |
| sudoku-hard, 64 puzzles (batch 64) | 13.1 s | 0.204 s |

With the current image a **single** request takes ~2.5 s (TinyStories) and
~0.45 s (Sudoku); the batched evaluation is ~0.20 s per board. `run.sh` sets
`OPENBLAS_NUM_THREADS` and `RAYON_NUM_THREADS` to half the cores (two pools,
otherwise they oversubscribe); on another machine use `THREADS=n ./run.sh ...`
to override.

These are **CPU-bound** workloads: a newer CPU with AVX-512 (Sapphire
Rapids/Raptor Lake and later) and more cores should mostly help the GEMMs (the
port uses the portable `gemm` kernels plus an optional dynamic OpenBLAS; both
dispatch AVX2/AVX-512 at run time). `NCM_PROFILE=1` shows the split between
resampling, blocks and sampling, `NCM_PROFILE=2` goes inside a block.

I/O note: the weights are ~1 GB and are read at startup; on a slow disk (or with
a cold page cache) the loading is noticeable. Measured here: the same 20 puzzles
take 5.9 s with the artifacts on tmpfs versus 9-13 s from the shared disk (cold
cache plus other inference running). With `ncm serve` the loading is paid once.

If the timings are much worse, check `nproc` and `RAYON_NUM_THREADS`, that the
container is not cgroup-limited (`podman run --cpus`), and that no other
inference is running in parallel.

## 4. Host-specific bits (not in the archive)

* **Servers Hub**: the registration of the four services lives in
  `/mnt/Salvataggi/Salvataggi/docker/servers-hub/config.toml`, outside this
  directory. The `[[services]]` blocks are reproduced in the README (*Servers
  Hub* section): copy them into the new machine's panel config and recreate the
  containers with `make api-up`, `make api-up-sudoku`, `make api-up-sudoku-all`.
* **Ports**: 8081 (TinyStories), 8082/8083/8084 (Sudoku medium/easy/hard). If
  they are taken, `make API_PORT=9091 api-up` or `PORT=9091 ./run.sh serve`.
* **`target/`** is not in the archive: the first build recompiles (1-2 minutes).
* **Offline**: the build needs crates.io. For a fully offline archive:
  `cargo vendor` + `.cargo/config.toml` (~40 MB more).

## 5. What is inside the archive

```
src/            Rust implementation (inference, CLI, API, UI, opt-in kernels)
configs/        generation configs (tinystories, sudoku easy/medium/hard)
artifacts/      HF weights + Sudoku test sets (puzzles/solutions pickles)
ui/             web playground (embedded in the binary)
docs/           PAPER.md + paper/ (LaTeX/PDF) + PORT-NOTES.md + this guide
tools/          PyTorch reference, comparison scripts (not in the runtime image)
tests/          parity.sh
Dockerfile, docker-compose.yml, run.sh, Makefile, README.md, LICENSE-MIT, LICENSE-APACHE, NOTICE
```
