"""Reference Sudoku accuracy with the upstream PyTorch implementation (CPU).

Same metric as `scripts/eval_merge.py::exact`, computed on the first `--limit`
puzzles of the released test set, greedy decoding.  Used to check that the Rust
port reproduces the reference solver puzzle by puzzle (not just for one board).

    python tools/reference_solve.py --config artifacts/sudoku/hard/config.yaml --limit 100
"""

import argparse
import contextlib
import pathlib
import pickle
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "upstream"))

from models.next_concept import NextConceptTransformer  # noqa: E402
from tokenization.vqvae_tokenizer import VQVAETokenizer  # noqa: E402


def cells(t):
    return t.replace("|", "")


def valid(t):
    g = cells(t)
    if len(g) != 81 or not g.isdigit() or "0" in g:
        return False
    rows = [g[i * 9:(i + 1) * 9] for i in range(9)]
    cols = ["".join(r[j] for r in rows) for j in range(9)]
    boxes = [
        "".join(rows[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3))
        for br in (0, 3, 6)
        for bc in (0, 3, 6)
    ]
    return all(sorted(x) == list("123456789") for x in rows + cols + boxes)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bf16", action="store_true", help="CPU autocast bf16 (paper used bf16)")
    parser.add_argument(
        "--soft-temperature",
        type=float,
        default=None,
        help="soft decisions temperature (paper's eval configs use 4.0)",
    )
    args = parser.parse_args()

    config_path = pathlib.Path(args.config)
    ckpt = config_path.parent
    cfg = OmegaConf.load(config_path)
    cfg.tokenizer.vqvae.checkpoint_path = str(ckpt / cfg.checkpoints.tokenizer)

    torch.set_grad_enabled(False)
    tok = VQVAETokenizer.from_config(cfg.tokenizer)
    codec = tok.vqvae.eval()
    model = NextConceptTransformer(vqvae_local=codec, config=cfg.model).eval()
    checkpoint = torch.load(ckpt / cfg.checkpoints.generator, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)

    with (ckpt / cfg.data["test"]).open("rb") as stream:
        puzzles = pickle.load(stream)
    with (ckpt / cfg.data["test_refs"]).open("rb") as stream:
        solutions = pickle.load(stream)
    puzzles = puzzles[args.offset:args.offset + args.limit]
    solutions = solutions[args.offset:args.offset + args.limit]

    solved = 0
    cell_hits = 0
    cell_total = 0
    valid_n = 0
    for start in range(0, len(puzzles), args.batch_size):
        chunk = puzzles[start:start + args.batch_size]
        prefix = torch.tensor(chunk, dtype=torch.long)
        autocast = (
            torch.autocast("cpu", dtype=torch.bfloat16)
            if args.bf16
            else contextlib.nullcontext()
        )
        with autocast:
            _, latent = model.generate(
                None,
                prefix,
                temperature=0.0,
                top_k=0,
                top_p=1.0,
                use_kv_cache=True,
                soft_decisions=args.soft_temperature is not None,
                soft_temperature=args.soft_temperature or 1.0,
                return_latent=True,
                return_trajectory=True,
            )
        ids = codec.decoder(latent[:, -1]).argmax(-1).tolist()
        for row, reference in zip(ids, solutions[start:start + args.batch_size]):
            hyp = tok.pre_tokenizer.decode(row, skip_special_tokens=True)
            ref = tok.pre_tokenizer.decode(list(reference), skip_special_tokens=True)
            solved += hyp == ref
            a, b = cells(hyp), cells(ref)
            cell_hits += sum(x == y for x, y in zip(a, b))
            cell_total += 81
            valid_n += valid(hyp)
        print(f"  {start + len(chunk)}/{len(puzzles)}…", file=sys.stderr, flush=True)

    n = len(puzzles)
    print(f"{'solved %':>9} {'solved':>9} {'cell %':>8} {'valid %':>8}")
    print(
        f"{100 * solved / n:9.2f} {solved:>4}/{n:<4} "
        f"{100 * cell_hits / max(cell_total, 1):8.2f} {100 * valid_n / n:8.2f}"
    )


if __name__ == "__main__":
    main()
