"""Deterministic reference run of the upstream PyTorch implementation (CPU).

Used exclusively by `tools/compare.py` to check that the Rust port matches the
reference numerics.  Everything is greedy (`temperature=0`) so the run is
deterministic, and the intermediate tensors are dumped as raw little-endian
files with the same names the Rust `--dump` flag produces.

    # unconditional text model
    python tools/reference.py /tmp/ref
    # conditional model (Sudoku): the prompt needs row separators
    python tools/reference.py /tmp/ref-sudoku \
        --config artifacts/sudoku/medium/config.yaml \
        --prompt '9216.7.85|76....2..|...'
"""

import argparse
import pathlib
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "upstream"))

from models.next_concept import NextConceptTransformer  # noqa: E402
from tokenization.vqvae_tokenizer import VQVAETokenizer  # noqa: E402


def build_tokenizer(config_path: pathlib.Path) -> VQVAETokenizer:
    cfg = OmegaConf.load(config_path)
    ckpt = config_path.parent
    cfg.tokenizer.vqvae.checkpoint_path = str(ckpt / cfg.checkpoints.tokenizer)
    for key, name in (("vocab_file_path", "bpe_vocab"), ("merges_file_path", "bpe_merges")):
        if cfg.checkpoints.get(name):
            cfg.tokenizer.pre_tokenizer[key] = str(ckpt / cfg.checkpoints[name])
    return cfg, VQVAETokenizer.from_config(cfg.tokenizer)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument(
        "--config",
        default=str(ROOT / "artifacts" / "tinystories" / "config.yaml"),
    )
    parser.add_argument("--prompt", default=None, help="conditional input (Sudoku board)")
    parser.add_argument(
        "--soft-temperature",
        type=float,
        default=None,
        help="enable soft decisions with this temperature (paper: 4.0 for Sudoku)",
    )
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config_path = pathlib.Path(args.config)

    torch.set_grad_enabled(False)
    cfg, tok = build_tokenizer(config_path)
    codec = tok.vqvae.eval()
    model = NextConceptTransformer(vqvae_local=codec, config=cfg.model).eval()
    checkpoint = torch.load(
        config_path.parent / cfg.checkpoints.generator, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"], strict=True)

    levels = codec.vq.levels
    is_sudoku = type(tok.pre_tokenizer).__name__ == "SudokuTokenizer"
    if is_sudoku:
        if not args.prompt:
            raise SystemExit("--prompt is required for a Sudoku checkpoint")
        # the upstream tokenizer only understands "_" for blanks
        board = tok.pre_tokenizer.encode(args.prompt.replace(".", "_"))
        prefix_ids = [11] + list(board) + [11]
        assert len(prefix_ids) == cfg.model.prefix_len, len(prefix_ids)
        initial = None
    else:
        prefix_ids = [tok.pre_tokenizer.eos_token_id] * cfg.model.prefix_len
        unigram = checkpoint["inference"]["level0_unigram"].float()
        initial = unigram.argmax().repeat(levels[0]).view(1, levels[0])

    records = {"logits": [], "codes": [], "zhat": [], "x": [], "h": []}
    original_sample = model._sample_level

    def patched_sample(logits, temperature, top_k, top_p):
        sampled = original_sample(logits, temperature, top_k, top_p)
        records["logits"].append(logits.detach().clone())
        records["codes"].append(sampled.detach().clone())
        return sampled

    model._sample_level = patched_sample

    original_kv_level = model._kv_level

    def patched_kv_level(x, prefix_kv, mask, rope, hidx):
        for block, layer_kv in zip(model.transformer.blocks, prefix_kv):
            x = block(x, attn_mask=mask, rope_cos_sin=rope, past_kv=layer_kv)
        hidden = model.transformer.ln_f(x)
        records["h"].append(hidden.detach().clone())
        return model.lm_heads[hidx](hidden)

    model._kv_level = patched_kv_level

    vq = codec.vq
    original_next = vq.get_next_autoregressive_input

    def patched_next(level_idx, z_hat, z_q_level):
        result = original_next(level_idx, z_hat, z_q_level)
        records["zhat"].append(result[0].detach().clone())
        records["x"].append(result[1].detach().clone())
        return result

    vq.get_next_autoregressive_input = patched_next

    def dump(name: str, tensor: torch.Tensor) -> None:
        array = tensor.detach().cpu().numpy()
        if np.issubdtype(array.dtype, np.integer):
            array.astype("<u4").tofile(out / f"{name}.u32")
        else:
            array.astype("<f4").tofile(out / f"{name}.f32")

    prefix = torch.tensor([prefix_ids], dtype=torch.long)
    dump("prompt_ids", prefix)
    dump("z_prefix", codec.encoder.wte(prefix))
    dump("prefix_emb", model.transformer.wte(codec.encoder.wte(prefix)))
    if initial is not None:
        dump("initial_codes", initial)

    ids, latent = model.generate(
        initial,
        prefix,
        temperature=0,
        top_k=0,
        top_p=1.0,
        use_kv_cache=True,
        soft_decisions=args.soft_temperature is not None,
        soft_temperature=args.soft_temperature or 1.0,
        return_latent=True,
        return_trajectory=True,
    )
    final_ids = codec.decoder(latent[:, -1]).argmax(-1)
    dump("final_latent", latent[:, -1])
    dump("final_ids", final_ids)

    for k, logits in enumerate(records["logits"], start=1):
        dump(f"logits_L{k}", logits)
    for k, codes in enumerate(records["codes"], start=1):
        dump(f"codes_L{k}", codes)
    for k, z_hat in enumerate(records["zhat"], start=1):
        dump(f"zhat_L{k}", z_hat)
    for k, x in enumerate(records["x"], start=1):
        dump(f"x_L{k}", x)
    for k, hidden in enumerate(records["h"], start=1):
        dump(f"h_L{k}", hidden)

    if is_sudoku:
        text = tok.pre_tokenizer.decode(final_ids[0].tolist(), skip_special_tokens=True)
    else:
        text = tok.pre_tokenizer.decode(final_ids[0].tolist(), skip_special_tokens=True)
    print("reference ids:", final_ids[0].tolist())
    print("reference text:", repr(text))
    print("wrote dumps to", out)


if __name__ == "__main__":
    main()
