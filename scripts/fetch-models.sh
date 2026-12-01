#!/usr/bin/env bash
# Re-download the checkpoints/datasets used by this port (only needed if you
# move the code without artifacts/, or want the Sudoku easy/hard models).
#
#   bash scripts/fetch-models.sh            # tinystories + sudoku medium
#   bash scripts/fetch-models.sh all        # + sudoku easy/hard
set -euo pipefail
cd "$(dirname "$0")/.."

CKPT=https://huggingface.co/hazyresearch/ncm-checkpoints/resolve/main
DATA=https://huggingface.co/datasets/hazyresearch/ncm-datasets/resolve/main
WHICH=${1:-medium}

fetch() { # fetch <url> <dest>
  mkdir -p "$(dirname "$2")"
  [ -s "$2" ] && { echo "  ok   $2"; return; }
  echo "  get  $2"
  curl -sL --fail -o "$2" "$1"
}

echo "tinystories"
for f in config.yaml tokenizer.pt generator.pt bpe_vocab_8192.pickle bpe_merges_8192.pickle; do
  fetch "$CKPT/tinystories/$f" "artifacts/tinystories/$f"
done

diffs=medium
[ "$WHICH" = all ] && diffs="easy medium hard"
for d in $diffs; do
  echo "sudoku/$d"
  for f in config.yaml tokenizer.pt generator.pt; do
    fetch "$CKPT/sudoku/$d/$f" "artifacts/sudoku/$d/$f"
  done
  for f in puzzles solutions; do
    fetch "$DATA/sudoku/$d/$f.pickle" "artifacts/sudoku/$d/$f.pickle"
  done
done

echo
du -sh artifacts/*
