"""Greedy token-id parity through the real engine (MLCEngine) for a Qwen4 lib.

Feeds the reference prompts as raw token ids (no detokenize/re-tokenize round trip, which is
lossy on a random-weight model) and compares generated ids with the HF greedy ids cached by
scripts/qwen4_tiny_reference.py. Each prompt is generated twice: the second run is a radix
prefix-cache hit under the default mode, so it must reproduce the first exactly.

  python scripts/qwen4_engine_smoke.py --model-dir dist/qwen4-tiny-q0f32 --ref dist/qwen4-tiny-hf/reference_tiny.pt
"""

import argparse
import sys

import torch

from mlc_llm import MLCEngine
from mlc_llm.protocol.generation_config import GenerationConfig
from mlc_llm.serve.config import EngineConfig
from mlc_llm.tokenizers import TextStreamer

_captured: list[int] = []
_orig_put = TextStreamer.put


def _put(self, delta_tokens):
    _captured.extend(int(t) for t in delta_tokens)
    return _orig_put(self, delta_tokens)


TextStreamer.put = _put


def generate(engine, ids, n, rid):
    _captured.clear()
    cfg = GenerationConfig(temperature=0.0, top_p=1.0, max_tokens=n, ignore_eos=True)
    for _ in engine._generate(list(ids), cfg, request_id=rid):
        pass
    return list(_captured)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--lib", default=None)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--variant", default="dense")
    ap.add_argument("--prefix-cache-mode", default="radix", choices=["radix", "disable"])
    ap.add_argument("--min-match", type=float, default=1.0, help="fraction of tokens that must match")
    args = ap.parse_args()

    ref = torch.load(args.ref, weights_only=False)[args.variant]
    engine = MLCEngine(
        model=args.model_dir,
        model_lib=args.lib or f"{args.model_dir}/lib.so",
        device="cuda",
        mode="interactive",
        engine_config=EngineConfig(prefix_cache_mode=args.prefix_cache_mode),
    )
    bad = 0
    for pi, p in enumerate(ref["prompts"]):
        want = p["greedy"]
        for rep in range(2):
            got = generate(engine, p["input_ids"], len(want), f"p{pi}r{rep}")
            match = 0
            for a, b in zip(got, want):
                if a != b:
                    break
                match += 1
            ok = match >= args.min_match * len(want)
            bad += 0 if ok else 1
            print(f"prompt {pi} run {rep}: {'PASS' if ok else 'FAIL'} prefix match {match}/{len(want)}"
                  + ("" if ok else f"\n   got  {got}\n   want {want}"))
    engine.terminate()
    print(f"[{args.prefix_cache_mode}] " + ("ALL PASS" if not bad else f"{bad} FAILURES"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
