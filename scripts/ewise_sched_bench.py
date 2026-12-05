"""Time the prefill-shape elementwise kernels under wider thread schedules.

dlight's Fallback gives every output element its own thread (1024 threads per CTA, one fp16
each). On a 512-token prefill chunk those kernels run at 12-14 G elements/s whatever they
touch — add of two (1, s, 8192) streams 315 us, take 516 us, scatter 559 us — i.e. bound by
CTA turnover, not by the 156 GB/s the DRAM supplies. This builds the same ops with
`[None, threads, vec]` splits (each thread walks `vec` consecutive elements) and reports
us/call, plus the MoE output path as one gather-combine kernel instead of
scatter -> multiply -> sum.

  python scripts/ewise_sched_bench.py [--tokens 512]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import tvm
from tvm import relax, s_tir, te, tirx
from tvm.relax.frontend import nn
from tvm.relax.frontend.nn import op, spec
from tvm.s_tir import dlight as dl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from mlc_llm.compiler_pass.wide_fallback import WideFallback  # noqa: E402
from mlc_llm.op import moe_misc  # noqa: E402

H, TOPK, NE = 2048, 8, 256


class M(nn.Module):
    def add(self, a, b):
        return a + b

    def take(self, x, idx):
        return op.take(x, idx, axis=0)

    def scatter_wsum(self, y, rev, w):
        n = w.shape[0]
        y = moe_misc.scatter_output(y, rev)
        return moe_misc.moe_sum(y.reshape(n, TOPK, H) * w.reshape(n, TOPK, 1), dim=1)

    def combine(self, y, cumsum, eidx, w):
        return moe_misc.gather_combine(y, cumsum, eidx, w)


def build(rule, target, dev):
    mod, _ = M().export_tvm(
        spec={
            "add": {"a": spec.Tensor([1, "s", 4 * H], "float16"), "b": spec.Tensor([1, "s", 4 * H], "float16")},
            "take": {"x": spec.Tensor(["n", H], "float16"), "idx": spec.Tensor(["m"], "int32")},
            "scatter_wsum": {
                "y": spec.Tensor(["m", H], "float16"),
                "rev": spec.Tensor(["m"], "int32"),
                "w": spec.Tensor(["n", TOPK], "float16"),
            },
            "combine": {
                "y": spec.Tensor(["m", H], "float16"),
                "cumsum": spec.Tensor(["c"], "int32"),
                "eidx": spec.Tensor(["n", TOPK], "int32"),
                "w": spec.Tensor(["n", TOPK], "float16"),
            },
        }
    )
    with target:
        mod = relax.transform.LegalizeOps()(mod)
        mod = relax.transform.AnnotateTIROpPattern()(mod)
        mod = relax.transform.FoldConstant()(mod)
        mod = relax.transform.FuseOps()(mod)
        mod = relax.transform.FuseTIR()(mod)
        mod = dl.ApplyDefaultSchedule(
            dl.gpu.Matmul(), dl.gpu.GEMV(), dl.gpu.Reduction(), dl.gpu.GeneralReduction(), rule
        )(mod)
    return relax.VirtualMachine(relax.build(mod, target=target), dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--configs", default="1024x1,1024x2,512x4,256x4,256x8,128x8,128x16,64x16")
    args = ap.parse_args()
    s = args.tokens
    dev = tvm.cuda(0)
    target = tvm.target.Target.from_device(dev)
    rng = np.random.default_rng(0)

    # a routing with the real shape: each token picks TOPK distinct experts
    eidx = np.stack([rng.choice(NE, TOPK, replace=False) for _ in range(s)]).astype("int32")
    mask = np.zeros((s, NE), "int32")
    np.put_along_axis(mask, eidx, 1, axis=1)
    cumsum = np.cumsum(mask.T.reshape(-1)).astype("int32")
    rev = np.zeros(s * TOPK, "int32")
    tok = np.zeros(s * TOPK, "int32")
    for b in range(s):
        for j in range(TOPK):
            p = cumsum[eidx[b, j] * s + b] - 1
            rev[p], tok[p] = b * TOPK + j, b

    f16 = lambda *shape: rng.standard_normal(shape).astype("float16")
    T = lambda a: tvm.runtime.tensor(a, dev)
    a, b, x, y, w = f16(1, s, 4 * H), f16(1, s, 4 * H), f16(s, H), f16(s * TOPK, H), f16(s, TOPK)
    calls = {
        "add": [T(a), T(b)],
        "take": [T(x), T(tok)],
        "scatter_wsum": [T(y), T(rev), T(w)],
        "combine": [T(y), T(cumsum), T(eidx), T(w)],
    }
    ref = {}
    print(f"tokens={s}   us/call (time_evaluator, includes one sync)")
    print(f"{'threads x vec':>14s} " + " ".join(f"{k:>13s}" for k in calls))
    for cfg in ["stock"] + args.configs.split(","):
        if cfg == "stock":
            rule = dl.gpu.Fallback()
        else:
            t, v = (int(p) for p in cfg.rstrip("i").split("x"))
            rule = WideFallback(threads=t, vec=v, min_static_elems=0, interleave=cfg.endswith("i"))
        vm = build(rule, target, dev)
        row = []
        for name, argv in calls.items():
            out = vm[name](*argv).numpy().astype("float32")
            if name not in ref:
                ref[name] = out
                if name == "combine":  # must agree with the scatter path up to fp16 sum order
                    d = np.abs(out - ref["scatter_wsum"]).max() / np.abs(out).max()
                    assert d < 5e-3, d
            else:
                assert np.array_equal(out, ref[name]), (cfg, name)
            t_us = vm.time_evaluator(name, dev, number=50, repeat=5)(*argv).min * 1e6
            row.append(t_us)
        print(f"{cfg:>14s} " + " ".join(f"{t:13.1f}" for t in row), flush=True)


if __name__ == "__main__":
    main()
