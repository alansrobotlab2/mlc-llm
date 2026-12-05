"""Drive a compiled Qwen4-MoE lib through the VM and diff it against the HF reference cache.

Checks, per prompt (reference from scripts/qwen4_tiny_reference.py):
  layers   debug_prefill per-layer residual streams + logits vs HF full-sequence hooks
           (needs a QWEN4_DEBUG=1 build)
  inc-1    prefill(split) + one-token decodes, max_history=1       ("disable")
  inc-64   same through batch_prefill_with_history, max_history=64 ("radix")
  rollback radix prefill of the whole prompt, PopN(3), re-feed the 3 tokens: logits must
           equal HF's full-sequence logits at those positions. Exercises every recurrent
           state's history slots, PLE's included.

Usage:
  python scripts/qwen4_tiny_parity.py --model-dir dist/qwen4-tiny-q0f32 --ref dist/qwen4-tiny-hf/reference_tiny.pt
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import tvm
from tvm import relax
from tvm.contrib import tvmjs
from tvm.runtime import ShapeTuple


class Lib:
    def __init__(self, model_dir: Path, lib: Path, device: str):
        self.dev = tvm.device(device)
        if (model_dir / "mlc-disk-tables.json").exists():
            # the n-gram table is a file, not a param: open it as the engine would on load
            from mlc_llm.model.qwen4_moe.qwen4_ngram_table import open_for_model

            open_for_model(model_dir)
        ex = tvm.runtime.load_module(str(lib))
        self.vm = relax.VirtualMachine(ex, device=self.dev)
        self.mod = self.vm.module
        meta = json.loads(self.mod["_metadata"]())
        params, _ = tvmjs.load_tensor_cache(str(model_dir), self.dev)
        self.params = [params[p["name"]] for p in meta["params"]]
        self.kv_create = (
            self.mod["create_flashinfer_paged_kv_cache"]
            if self.mod.implements_function("create_flashinfer_paged_kv_cache")
            else self.mod["create_tir_paged_kv_cache"]
        )
        g = tvm.get_global_func
        self.add_seq = g("vm.builtin.kv_state_add_sequence")
        self.begin = g("vm.builtin.kv_state_begin_forward")
        self.end = g("vm.builtin.kv_state_end_forward")
        self.popn = g("vm.builtin.kv_state_popn")
        self.use_history = g("vm.builtin.rnn_state_set_use_history_mode")
        self.dtype = None

    def new_seq(self, max_history: int):
        kv = self.kv_create(ShapeTuple([1]), ShapeTuple([4096]), ShapeTuple([512]), ShapeTuple([16]), ShapeTuple([0]))
        st = self.mod["create_rnn_state"](ShapeTuple([1]), ShapeTuple([max_history]))
        self.add_seq(kv, 0)
        self.add_seq(st, 0)
        return kv, st

    def _embed(self, ids):
        ids_d = tvm.runtime.tensor(np.asarray(ids, dtype=np.int32), device=self.dev)
        e = self.mod["embed"](ids_d, self.params).numpy()
        e = e.reshape(1, len(ids), -1)
        return tvm.runtime.tensor(e, device=self.dev), tvm.runtime.tensor(
            np.asarray(ids, dtype=np.int32).reshape(1, -1), device=self.dev
        )

    def _begin(self, kv, st, n, history):
        self.begin(kv, ShapeTuple([0]), ShapeTuple([n]))
        if history:
            self.use_history(st, True)
        self.begin(st, ShapeTuple([0]), ShapeTuple([n]))

    def _end(self, kv, st):
        self.end(kv)
        self.end(st)

    def prefill(self, kv, st, ids, history=False):
        emb, ids_d = self._embed(ids)
        pos = tvm.runtime.tensor(np.array([len(ids) - 1], dtype=np.int32), device=self.dev)
        self._begin(kv, st, len(ids), history)
        fn = "batch_prefill_with_history" if history else "batch_prefill"
        out = self.mod[fn](emb, ids_d, pos, kv, st, self.params)
        self._end(kv, st)
        return out[0].numpy().reshape(-1)

    def decode(self, kv, st, tok):
        emb, ids_d = self._embed([tok])
        self._begin(kv, st, 1, False)
        out = self.mod["batch_decode"](emb, ids_d, kv, st, self.params)
        self._end(kv, st)
        return out[0].numpy().reshape(-1)

    def debug(self, ids):
        kv, st = self.new_seq(1)
        emb, ids_d = self._embed(ids)
        self._begin(kv, st, len(ids), False)
        out = self.mod["debug_prefill"](emb, ids_d, kv, st, self.params)
        self._end(kv, st)
        outs = [t.numpy()[0] for t in out[0]]
        return outs[:-1], outs[-1].reshape(len(ids), -1)


def rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--lib", default=None)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--variant", default="dense")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--verbose", action="store_true", help="report every sub-step")
    ap.add_argument("--tol", type=float, default=1e-3, help="max relative error (|d|max / |ref|max)")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    lib = Lib(model_dir, Path(args.lib) if args.lib else model_dir / "lib.so", args.device)
    ref = torch.load(args.ref, weights_only=False)[args.variant]
    n_layers = sum(1 for n in ref["capture_names"] if n.count(".") == 3 and ".layers." in n)
    failures = 0

    def report(tag, err, extra=""):
        nonlocal failures
        ok = err <= args.tol
        failures += 0 if ok else 1
        print(f"  {'PASS' if ok else 'FAIL'} {tag:<28} rel={err:.2e} {extra}")

    for pi, p in enumerate(ref["prompts"]):
        ids = p["input_ids"]
        n = len(ids)
        print(f"prompt {pi} ({n} tokens)")

        if lib.mod.implements_function("debug_prefill"):
            traces, logits = lib.debug(ids)
            for li in range(n_layers):
                base = f"model.language_model.layers.{li}"
                mixer = "linear_attn" if f"{base}.linear_attn" in p["modules"] else "self_attn"
                names = [base, f"{base}.attn_hyper_connection", f"{base}.{mixer}",
                         f"{base}.mlp_hyper_connection", f"{base}.mlp"]
                labels = ["streams", "attn_in", mixer, "mlp_in", "mlp_out"]
                for k, (name, lab) in enumerate(zip(names, labels)):
                    hf = p["modules"][name][0].numpy()
                    if k == 0 or args.verbose:
                        report(f"layer {li} {lab}", rel(traces[5 * li + k], hf))
            report("full logits", rel(logits, p["full_logits"].numpy()))

        split = p["prefill_split"]
        seq = ids + p["greedy"]
        ref_inc = p["incremental_logits"].numpy()
        # 4: a history ring shorter than the prefill (the engine's ring is 16-64 slots and
        # real prompts are thousands of tokens)
        for hist in (1, 4, 64):
            kv, st = lib.new_seq(hist)
            got = [lib.prefill(kv, st, ids[:split], history=hist > 1)]
            for t in range(split, len(seq)):
                got.append(lib.decode(kv, st, seq[t]))
            got = np.stack(got)[: len(ref_inc)]
            agree = int((got.argmax(-1) == ref_inc.argmax(-1)).sum())
            report(f"incremental max_history={hist}", rel(got, ref_inc), f"argmax {agree}/{len(ref_inc)}")

        full = p["full_logits"].numpy()
        for hist in (8, 64):
            kv, st = lib.new_seq(hist)
            lib.prefill(kv, st, ids, history=True)
            lib.popn(kv, 0, 3)
            lib.popn(st, 0, 3)
            errs = [rel(lib.decode(kv, st, ids[n - 3 + j]), full[n - 3 + j]) for j in range(3)]
            report(f"rollback PopN(3) hist={hist}", max(errs))

    print("ALL PASS" if failures == 0 else f"{failures} FAILURES")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
