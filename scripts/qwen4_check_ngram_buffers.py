"""Check the n-gram hash constants MLC recomputes against the buffers stored in a checkpoint.

The model never loads `layer_multipliers`, `ngram_heads_vocab_sizes` or `ngram_heads_offsets`:
`qwen4_moe_model.ngram_layer_multipliers` / `ngram_head_tables` rebuild them from the config
(splitmix64 + prime search, as HF does). If they disagreed with the checkpoint every n-gram row
would be wrong while all shapes still line up, so verify them directly.

  python scripts/qwen4_check_ngram_buffers.py [--model <hf dir>]
"""

import argparse
import json
import sys
from pathlib import Path

from safetensors import safe_open

from mlc_llm.model.qwen4_moe.qwen4_moe_model import (
    Qwen4MoEConfig,
    ngram_head_tables,
    ngram_layer_multipliers,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    if args.model:
        path = Path(args.model)
    else:
        from huggingface_hub import snapshot_download

        path = Path(snapshot_download("Qwen/Qwen4-35B-A3B", local_files_only=True))
    cfg = Qwen4MoEConfig.from_dict(json.loads((path / "config.json").read_text()))
    wmap = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    ok = True
    for ple_index, layer_1based in enumerate(cfg.ple_layer_ids):
        base = f"model.language_model.layers.{layer_1based - 1}.ple.ple_embedding."
        stored = {}
        for key in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
            with safe_open(str(path / wmap[base + key]), "pt") as f:
                stored[key] = f.get_tensor(base + key).tolist()
        sizes, offsets, padded = ngram_head_tables(cfg, ple_index)
        mults = ngram_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_index, cfg.seed)
        for key, mine in (
            ("layer_multipliers", mults),
            ("ngram_heads_vocab_sizes", sizes),
            ("ngram_heads_offsets", offsets),
        ):
            match = mine == stored[key]
            ok &= match
            print(f"PLE {ple_index} {key:<24} {'MATCH' if match else 'MISMATCH'}")
            if not match:
                print(f"   mine   {mine}\n   stored {stored[key]}")
        shard0 = base + "ngram_embedding.shard_0.weight"
        with safe_open(str(path / wmap[shard0]), "pt") as f:
            rows = f.get_slice(shard0).get_shape()[0] * cfg.split_ngram_parts
        match = rows == padded
        ok &= match
        print(f"PLE {ple_index} padded rows              {'MATCH' if match else 'MISMATCH'} ({padded} vs {rows})")
    print("ALL MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
