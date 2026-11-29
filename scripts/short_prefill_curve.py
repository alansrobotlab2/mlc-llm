#!/usr/bin/env python3
"""Prefill cost vs prompt length at the short end (1..512 tokens), one engine, radix.

The workplan's shortest prefill number is pp128. The voice agent, once its prefix cache
works, prefills 30-120 tokens per generation — a regime where fixed per-call costs, not
the per-token rate, decide time-to-first-token. Each length gets fresh prose windows so
nothing is a cache hit; ttft is the engine's own add->prefill-end time.

    python scripts/short_prefill_curve.py --prompt-file prose.txt --out curve.json
"""
import argparse
import json
import statistics

from transformers import AutoTokenizer

from mlc_llm import MLCEngine
from mlc_llm.serve import EngineConfig

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", default="dist/qwen3_6-35B-A3B-q4f16_1_fused")
ap.add_argument("--model-lib", default="dist/qwen3_6-35B-A3B-q4f16_1_fused/lib.so")
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--lengths", default="1,2,4,8,16,32,64,96,128,256,512")
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--prefix-cache-mode", default="radix")
ap.add_argument("--out", required=True)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
ids = tok(open(args.prompt_file, encoding="utf-8").read(), add_special_tokens=False)["input_ids"]
cfg = dict(prefix_cache_mode=args.prefix_cache_mode, max_num_sequence=2, gpu_memory_utilization=0.5)
if args.prefix_cache_mode == "radix":
    cfg.update(max_history_size=16, prefix_cache_max_num_recycling_seqs=0)
engine = MLCEngine(model=args.model_dir, model_lib=args.model_lib, device="cuda",
                   mode="interactive", engine_config=EngineConfig(**cfg))


def run(n, offset):
    text = tok.decode(ids[offset:offset + n])
    r = engine.completions.create(prompt=text, max_tokens=2, temperature=0.0)
    ex = r.usage.extra
    return ex["prefill_tokens"], 1e3 * ex["ttft_s"]


run(64, 0)
run(64, 5000)
rows, cursor = [], 10000
for n in [int(x) for x in args.lengths.split(",")]:
    got = []
    for _ in range(args.reps + 1):
        got.append(run(n, cursor))
        cursor += n + 997
    got = got[1:]  # first call at a new length pays allocation
    ms = statistics.median(g[1] for g in got)
    pf = got[0][0]
    rows.append(dict(n=n, prefill_tokens=pf, ttft_ms=ms, ms_per_tok=ms / pf))
    print(f"[curve] n={n:4d} prefilled={pf:4d} ttft={ms:8.2f} ms  {ms / pf:7.3f} ms/tok  {1e3 * pf / ms:7.1f} tok/s", flush=True)
engine.terminate()
json.dump(rows, open(args.out, "w"), indent=1)
