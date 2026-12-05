"""Time one-token GEMV shapes under different dlight GEMV tiles (`MLC_GEMV_TSTR="TS,TR,TILE_S"`).

dlight's sm_87 tile gives one CTA per 64 output rows, so a small-N projection runs on a handful
of the Orin's 16 SMs: Qwen4's hyper-connection down|inject (8192 -> 260, q4) got 5 CTAs and the
MoE router (2048 -> 256, fp16) got 4. This builds each shape through the production lowering
and runs it under several tiles; `tile=default` is whatever gemv.py picks for the shape.

Kernel durations come from the trace, not from a host timer (the kernels are 4-40 us):

  nsys profile -o /tmp/tile -f true --trace=cuda python scripts/gemv_tile_bench.py [shape ...]
  nsys export --type sqlite -o /tmp/tile.sqlite -f true /tmp/tile.nsys-rep
  python scripts/gemv_tile_bench.py --report /tmp/tile.sqlite

The report lists runs of the matmul kernel in launch order, i.e. in the order printed here.
"""

import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

# (K, N, fp16 weights?, tiles)
SHAPES = {
    "hc down+inject": (8192, 260, False, ["4,128,1", "4,64,1", "8,64,1", "8,32,1", "2,128,1", "16,32,1", "32,16,2"]),
    "hc up": (256, 8192, False, ["32,16,2", "16,32,1", "64,8,2", "32,8,2"]),
    "router": (2048, 256, True, ["4,128,1", "4,64,1", "8,64,1", "8,32,1", "16,32,1", "32,16,2"]),
    "shared gate_up": (2048, 1024, False, ["32,16,2", "16,32,1", "8,64,1", "16,16,2", "8,32,2"]),
    "shared down": (512, 2048, False, ["32,16,2", "32,16,1", "16,32,1", "16,16,2", "32,8,2"]),
    "out_proj": (4096, 2048, False, ["32,16,2", "32,16,1", "16,32,1", "16,32,2", "8,64,2"]),
}


def report(path: str) -> None:
    cur = sqlite3.connect(path).cursor()
    names = dict(cur.execute("SELECT id, value FROM StringIds").fetchall())
    rows = cur.execute(
        "SELECT shortName, start, end, gridX, gridY, blockX, blockY "
        "FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    runs = []
    for sn, st, en, gx, gy, bx, by in rows:
        if "matmul" not in names[sn]:
            continue
        key = (gx, gy, bx, by)
        if runs and runs[-1][0] == key:
            runs[-1][1].append((en - st) / 1e3)
        else:
            runs.append((key, [(en - st) / 1e3]))
    for (gx, gy, bx, by), d in runs:
        if len(d) >= 100:
            print(f"{sorted(d)[len(d) // 2]:8.2f} us median  n={len(d):4d}  grid=({gx},{gy}) block=({bx},{by})")


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--report":
        return report(sys.argv[2])

    import tvm
    from tvm import relax
    from tvm.relax.frontend import nn
    from tvm.relax.frontend.nn import spec
    from tvm.s_tir import dlight as dl

    from mlc_llm.compiler_pass.fuse_dequantize_matmul_ewise import FuseDequantizeMatmulEwise
    from mlc_llm.compiler_pass.fuse_dequantize_transpose import FuseDequantizeTranspose
    from mlc_llm.compiler_pass.fuse_transpose_matmul import FuseTransposeMatmul
    from mlc_llm.quantization import QUANTIZATION
    from mlc_llm.quantization.group_quantization import GroupQuantizeLinear

    class M(nn.Module):
        def __init__(self, k, n, fp16):
            self.lin = nn.Linear(k, n, bias=False, dtype="float16")
            if not fp16:
                self.lin = GroupQuantizeLinear.from_linear(self.lin, QUANTIZATION["q4f16_1"])

        def forward(self, x):
            return self.lin(x)

    dev = tvm.cuda(0)
    target = tvm.target.Target.from_device(dev)
    rng = np.random.default_rng(0)
    only = sys.argv[1:]
    for label, (k, n, fp16, tiles) in SHAPES.items():
        if only and label not in only:
            continue
        x = rng.standard_normal((1, 1, k)).astype("float16")
        qw = rng.integers(0, 2**32, size=(n, k // 8), dtype=np.uint64).astype("uint32")
        qs = (rng.random((n, k // 32)) * 0.02).astype("float16")
        wf = (rng.standard_normal((n, k)) * 0.02).astype("float16")
        ref = None
        for tile in ["default"] + tiles:
            os.environ.pop("MLC_GEMV_TSTR", None)
            if tile != "default":
                os.environ["MLC_GEMV_TSTR"] = tile
            mod, params = M(k, n, fp16).export_tvm(spec={"forward": {"x": spec.Tensor([1, 1, k], "float16")}})
            with target:
                mod = FuseDequantizeTranspose()(mod)
                mod = FuseTransposeMatmul()(mod)
                mod = relax.transform.LegalizeOps()(mod)
                mod = relax.transform.AnnotateTIROpPattern()(mod)
                mod = relax.transform.FoldConstant()(mod)
                mod = relax.transform.FuseOps()(mod)
                mod = relax.transform.FuseTIR()(mod)
                mod = FuseDequantizeMatmulEwise()(mod)
                mod = dl.ApplyDefaultSchedule(dl.gpu.Matmul(), dl.gpu.GEMV(), dl.gpu.Fallback())(mod)
            vm = relax.VirtualMachine(relax.build(mod, target=target), dev)
            args = [tvm.runtime.tensor(x, dev)] + [
                tvm.runtime.tensor(wf if fp16 else qw if name.endswith("q_weight") else qs, dev)
                for name, _ in params
            ]
            out = vm["forward"](*args).numpy().astype("float32")
            ref = out if ref is None else ref
            err = float(np.abs(out - ref).max() / (np.abs(ref).max() + 1e-6))
            vm.time_evaluator("forward", dev, number=100, repeat=3)(*args)
            print(f"{label:15s} K={k:5d} N={n:5d} tile={tile:9s} rel_err_vs_default={err:.1e}", flush=True)


if __name__ == "__main__":
    main()
