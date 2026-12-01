# NCM (Next-Concept Modeling) — pure-Rust inference
#
#   podman build -t ncm .                              (or: docker build -t ncm .)
#   podman build --build-arg NCM_BLAS=0 -t ncm .       # no system BLAS
#   podman run --rm ncm generate                       (see README.md / run.sh)
#
# The runtime image is CPU-only and self-contained: the compiled binary plus the
# TinyStories/Sudoku checkpoints and configs that live in this directory.
#
# NCM_BLAS=1 (default) links the system OpenBLAS (dynamic) and is used for the
# projections: measured 1.9-2.3x faster on single-request latency (batch 1),
# neutral on batched eval.  Set NCM_BLAS=0 for a binary with no native deps.

# ---------------------------------------------------------------------------
# build stage
# ---------------------------------------------------------------------------
FROM rust:1-slim-bookworm AS builder
ARG NCM_BLAS=1
WORKDIR /build

RUN if [ "$NCM_BLAS" = "1" ]; then \
      apt-get update \
      && apt-get install -y --no-install-recommends libopenblas-dev \
      && rm -rf /var/lib/apt/lists/*; \
    fi

# Dependency layer: build the crates once, before the real sources are copied.
COPY Cargo.toml Cargo.lock ./
RUN mkdir -p src \
 && printf 'fn main() {}\n' > src/main.rs \
 && if [ "$NCM_BLAS" = "1" ]; then \
      cargo build --release --features openblas; \
    else \
      cargo build --release; \
    fi \
 && rm -rf src target/release/deps/ncm* target/release/ncm*

COPY src ./src
COPY ui ./ui
# `COPY` keeps the source mtimes, which can be older than the dummy file above:
# touch the sources so cargo definitely rebuilds the real binary.
RUN find src -type f -exec touch {} + \
 && if [ "$NCM_BLAS" = "1" ]; then \
      cargo build --release --features openblas; \
    else \
      cargo build --release; \
    fi

# ---------------------------------------------------------------------------
# runtime stage
# ---------------------------------------------------------------------------
FROM debian:bookworm-slim
ARG NCM_BLAS=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates \
 && if [ "$NCM_BLAS" = "1" ]; then \
      apt-get install -y --no-install-recommends libopenblas0; \
    fi \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /build/target/release/ncm /usr/local/bin/ncm
COPY configs ./configs
COPY artifacts ./artifacts
COPY LICENSE-MIT LICENSE-APACHE NOTICE ./
COPY LICENSES ./LICENSES
COPY README.md ./README.md
COPY docs ./docs

# Two thread pools (OpenBLAS + rayon): `run.sh` sets each to half the cores.
ENV OPENBLAS_NUM_THREADS=
ENV RAYON_NUM_THREADS=

ENTRYPOINT ["ncm"]
CMD ["generate"]
