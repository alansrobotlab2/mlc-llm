"""What reading Qwen4's n-gram table from disk costs, cold and warm.

A token needs 16 rows of the table and every new n-gram is a row nobody has read since boot,
so the cold path is the normal path for new text: this measures it directly. For each leg the
table's pages are dropped from the page cache (cold) or left from the previous leg (warm):

  prefill   one prose prompt of --pp tokens, max_tokens=1: wall time and time inside the gather
  decode    --tg greedy tokens after a short prompt: tok/s and gather time per token

`prefix_cache_mode=disable`, so a repeated prompt is recomputed and only the page cache differs.

  python scripts/disk_table_bench.py --model-dir dist/qwen4-35B-A3B-q4f16_1-dt \
      --prompt-file <prose.txt> [--gpu-memory-utilization 0.5]
"""

import argparse
import json
import time
from pathlib import Path

import tvm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-lib", default=None)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--pp", type=int, default=512)
    ap.add_argument("--tg", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from mlc_llm import MLCEngine
    from mlc_llm.serve.config import EngineConfig

    model_dir = Path(args.model_dir)
    key = json.loads((model_dir / "mlc-disk-tables.json").read_text())["tables"][0]["key"]
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    ids = tok(Path(args.prompt_file).read_text(), add_special_tokens=False)["input_ids"]

    engine = MLCEngine(
        model=str(model_dir),
        model_lib=args.model_lib or str(model_dir / "lib.so"),
        device="cuda:0",
        mode="interactive",
        engine_config=EngineConfig(
            prefix_cache_mode="disable",
            max_num_sequence=2,
            gpu_memory_utilization=args.gpu_memory_utilization,
        ),
    )
    g = tvm.get_global_func
    stats = lambda: json.loads(g("mlc.disk_table.stats")(key))
    evict, reset = g("mlc.disk_table.evict"), g("mlc.disk_table.reset_stats")

    def run(prompt, max_tokens):
        reset(key)
        t0 = time.perf_counter()
        r = engine.completions.create(prompt=prompt, max_tokens=max_tokens, temperature=0.0, top_p=1.0)
        wall = time.perf_counter() - t0
        s = stats()
        return wall, s, r.usage

    # warm the engine itself (kernel JIT, CUDA graphs) on text the measured prompts don't share
    run("zzz " * 40, 8)

    out = {"prefill": [], "decode": []}
    print(f"{'leg':<16s} {'wall ms':>9s} {'gather ms':>10s} = {'sync':>8s} {'read':>8s} {'upload':>8s} {'rows':>7s} {'calls':>6s}")

    def split(s):
        return " ".join(f"{s[k + '_seconds'] * 1e3:8.2f}" for k in ("sync", "read", "upload"))

    for r in range(args.rounds):
        # a different slice of the corpus every round, so "cold" is not helped by the drive's
        # own cache of the previous round
        start = r * args.pp
        prompt = tok.decode(ids[start : start + args.pp])
        for leg in ("cold", "warm"):
            if leg == "cold":
                evict(key)
            wall, s, _ = run(prompt, 1)
            out["prefill"].append({"leg": leg, "wall_ms": wall * 1e3, "stats": s})
            print(f"prefill {leg:<8s} {wall * 1e3:9.1f} {s['seconds'] * 1e3:10.2f} = {split(s)} {s['rows_read']:7d} {s['calls']:6d}", flush=True)
    for r in range(args.rounds):
        prompt = tok.decode(ids[5000 + r * 40 : 5000 + r * 40 + 32])
        for leg in ("cold", "warm"):
            if leg == "cold":
                evict(key)
            wall, s, usage = run(prompt, args.tg)
            n = usage.completion_tokens
            tps = usage.extra.get("decode_tokens_per_s") if usage.extra else None
            per_tok = s["seconds"] * 1e3 / max(s["calls"], 1)
            out["decode"].append({"leg": leg, "tokens": n, "decode_tps": tps, "gather_ms_per_call": per_tok, "stats": s})
            print(f"decode  {leg:<8s} {wall * 1e3:9.1f} {s['seconds'] * 1e3:10.2f} = {split(s)} {s['rows_read']:7d} {s['calls']:6d}   "
                  f"{n} tokens, {tps and round(tps, 2)} tok/s, gather {per_tok:.3f} ms/call", flush=True)
    s = stats()
    out["resident_bytes"] = s["resident_bytes"]
    print(f"table pages resident at the end: {s['resident_bytes'] / 1e6:.1f} MB of {s['file_bytes'] / 1e9:.2f} GB")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2))
    engine.terminate()


if __name__ == "__main__":
    main()
