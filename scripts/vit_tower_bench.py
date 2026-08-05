#!/usr/bin/env python3
"""vit_tower_bench.py — the whole Qwen3-VL vision tower, at either checkpoint's size.

Step 0 of the 35B-A3B vision plan. `scripts/vit_attn_bench.py` prices the *attention
block* and is pinned to the 0.8B's shape (HEADS=12, HEAD_DIM=64, LAYERS=12). The
question here is different and needs the whole thing: **what does `image_embed` cost
on the 35B**, whose tower is depth 27 / hidden 1152 / heads 16 against the 0.8B's
12 / 768 / 12?

This builds `Qwen3VLVisualModel` (patch_embed + pos_embed add + N blocks + merger --
exactly what `image_embed` runs) at a chosen vision config, pushes it through the same
pass ordering as `compiler_pass/pipeline.py:126-165`, and times it end to end on the VM.
No compile of the enclosing model, no weights.

    python scripts/vit_tower_bench.py --config 0.8B      # the fidelity leg
    python scripts/vit_tower_bench.py --config 35B
    python scripts/vit_tower_bench.py --config 35B --no-flash --per-kernel

**Fidelity bar, and read it before trusting any 35B number this prints.** The 0.8B leg
must reproduce §23's measured `image_embed` of **172.7 ms** at 2520 patches with flash
on. If it does not, this instrument is measuring something else and the 35B number it
gives is worthless -- the same trap §17.9, §18.2 and `vit_attn_bench.py` all record.
The gap that is expected and *not* a fidelity failure: this bench feeds the tower
random inputs on device, so it excludes the host-side preprocessing that
`--perf-vl5`'s `image_embed` number also excludes. They should be comparable.

The head_dim differs between the two configs -- 768/12 = 64 vs 1152/16 = **72** -- and
72 is not a power of two. Per the standing note that a ratio measured on one model does
not transfer to the other (the launch grid is part of the shape), the 35B's cost is
measured here, never scaled from the 0.8B's.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import tvm  # noqa: E402
import tvm.tirx  # noqa: E402
from tvm import relax  # noqa: E402
from tvm.relax.frontend.nn import spec  # noqa: E402
from tvm.s_tir import dlight as dl  # noqa: E402

from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_model import Qwen3VLVisualModel  # noqa: E402
from mlc_llm.model.vision.qwen3_vl_vit import Qwen3VLVisionConfig  # noqa: E402


# Read from the two checkpoints' `vision_config` blocks. Never hard-code a tower
# shape anywhere else -- these are the only two that exist.
CONFIGS = {
    "0.8B": dict(depth=12, hidden_size=768, intermediate_size=3072, num_heads=12,
                 out_hidden_size=1024),
    "35B": dict(depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16,
                out_hidden_size=2048),
}

# The cat fixture: image_grid_thw = (1, 42, 60) -> 2520 patches. Every VL number in the
# workplan is at this one shape; §22.4 checked the flash/baseline ratio is flat across a
# 4x range of patch counts, but absolute costs obviously are not.
SEQ = 2520


def build(target, cfg: Qwen3VLVisionConfig, seq, static: bool, cublas: bool):
    """Same pass ordering as compiler_pass/pipeline.py:126-165, for an unquantized tower."""
    from mlc_llm.compiler_pass.blas_dispatch import BLASDispatch
    from mlc_llm.compiler_pass.fuse_add_norm import FuseAddRMSNorm
    from mlc_llm.compiler_pass.fuse_transpose_matmul import FuseTransposeMatmul

    s = seq if static else "num_patches"
    patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size

    model = Qwen3VLVisualModel(cfg)
    model.to(dtype=cfg.dtype)
    mod, named_params = model.export_tvm(
        spec={
            "forward": {
                "pixel_values": spec.Tensor([s, patch_dim], cfg.dtype),
                "pos_embeds": spec.Tensor([s, cfg.hidden_size], cfg.dtype),
                "rotary_cos": spec.Tensor([s, cfg.head_dim], cfg.dtype),
                "rotary_sin": spec.Tensor([s, cfg.head_dim], cfg.dtype),
            }
        }
    )
    with target:
        if cublas:
            mod = BLASDispatch(target)(mod)
        mod = FuseAddRMSNorm(target=target)(mod)
        mod = FuseTransposeMatmul()(mod)
        mod = relax.transform.LegalizeOps()(mod)
        mod = relax.transform.AnnotateTIROpPattern()(mod)
        mod = relax.transform.FoldConstant()(mod)
        mod = relax.transform.FuseOps()(mod)
        mod = relax.transform.FuseTIR()(mod)
        mod = relax.transform.DeadCodeElimination()(mod)
        mod = dl.ApplyDefaultSchedule(
            dl.gpu.Matmul(), dl.gpu.GEMV(), dl.gpu.Reduction(),
            dl.gpu.GeneralReduction(), dl.gpu.Fallback(),
        )(mod)
    # `forward` takes every weight as an explicit argument (no param bundling at this
    # level), so the caller has to materialize them. Values are irrelevant to timing.
    return mod, named_params


def _rand(dev, shape, dtype):
    # Small magnitudes keep softmax's exp in range; magnitude is irrelevant to timing.
    return tvm.runtime.tensor((np.random.rand(*shape).astype(dtype) - 0.5) * 0.1, device=dev)


def _alloc(dev, buf, seq):
    shape = [int(x) if isinstance(x, tvm.tirx.IntImm) else seq for x in buf.shape]
    if buf.dtype.startswith("float"):
        return _rand(dev, shape, buf.dtype)
    return tvm.runtime.tensor(np.zeros(shape, dtype=buf.dtype), device=dev)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=sorted(CONFIGS), default="0.8B")
    p.add_argument("--seq", type=int, default=SEQ, help="patch count (2520 = cat fixture)")
    p.add_argument("--static", action="store_true", help="pin seq_len to a literal")
    p.add_argument("--no-cublas", action="store_true", help="skip BLASDispatch (default is on, as shipped)")
    p.add_argument("--no-flash", action="store_true", help="baseline tower attention instead of item 0r's kernel")
    p.add_argument("--per-kernel", action="store_true", help="also time each PrimFunc separately")
    p.add_argument("--repeat", type=int, default=20)
    cli = p.parse_args()

    # The tower reads this at construction; item 0r ships default-ON.
    if cli.no_flash:
        os.environ["MLC_QWEN35_VL_FLASH"] = "0"

    cfg = Qwen3VLVisionConfig(**CONFIGS[cli.config], dtype="float16")
    dev = tvm.cuda(0)
    target = tvm.target.Target.from_device(dev)

    # Ask the kernel itself rather than assuming. `supported()` needs head_dim % 16 == 0
    # and (head_dim // 16) % 4 == 0 -- the 0.8B's 64 passes, the 35B's 72 does NOT, so
    # the 35B tower falls back to the three-kernel path no matter what the flag says.
    from mlc_llm.op import vit_flash_attn
    flash_live = vit_flash_attn.enabled(cfg.head_dim)

    leg = (cli.config
           + (" static" if cli.static else " symbolic")
           + ("" if cli.no_cublas else " +cublas")
           + (" +flash" if flash_live else " -flash"))
    print(f"[vit-tower] {leg}  seq={cli.seq}  target={target.kind.name}")
    print(f"[vit-tower] depth={cfg.depth} hidden={cfg.hidden_size} heads={cfg.num_heads} "
          f"head_dim={cfg.head_dim} inter={cfg.intermediate_size} out={cfg.out_hidden_size}")
    if not flash_live and not cli.no_flash:
        print(f"[vit-tower] ⚠  flash attention UNSUPPORTED at head_dim={cfg.head_dim} "
              f"(needs %16==0 and //16 %4==0) — this leg is the pre-§23 three-kernel path")
    print()

    mod, named_params = build(target, cfg, cli.seq, cli.static, not cli.no_cublas)

    if cli.per_kernel:
        prim = {gv.name_hint: f for gv, f in mod.functions.items()
                if isinstance(f, tvm.tirx.PrimFunc)}
        print(f"{'kernel':46s} {'ms':>9s}")
        print("-" * 58)
        total = 0.0
        for name in sorted(prim):
            f = prim[name]
            try:
                built = tvm.compile(f.with_attr("global_symbol", name), target=target)
            except Exception as e:  # noqa: BLE001
                print(f"{name:46s}   build failed: {str(e)[:30]}")
                continue
            args = [_alloc(dev, bf, cli.seq) for bf in f.buffer_map.values()]
            ms = built.mod.time_evaluator(name, dev, number=1, repeat=cli.repeat)(*args).median * 1e3
            total += ms
            print(f"{name:46s} {ms:9.3f}")
        print("-" * 58)
        # NOT the answer: this sums one call per PrimFunc, but the tower calls each
        # block's kernels `depth` times. The VM number below is the one to quote.
        print(f"{'sum (one call each -- not image_embed)':46s} {total:9.3f}")
        print()

    patch_dim = cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
    ex = relax.build(mod, target=target)
    vm = relax.VirtualMachine(ex, device=dev)
    args = [
        _rand(dev, [cli.seq, patch_dim], cfg.dtype),
        _rand(dev, [cli.seq, cfg.hidden_size], cfg.dtype),
        _rand(dev, [cli.seq, cfg.head_dim], cfg.dtype),
        _rand(dev, [cli.seq, cfg.head_dim], cfg.dtype),
    ]
    n_bytes = 0
    for _, param in named_params:
        shape = [int(x) for x in param.shape]
        args.append(_rand(dev, shape, param.dtype))
        n_bytes += int(np.prod(shape)) * np.dtype(param.dtype).itemsize
    print(f"[vit-tower] {len(named_params)} weight tensors, {n_bytes / 2**20:.1f} MiB")
    for _ in range(3):
        vm["forward"](*args)
    dev.sync()
    ms = vm.module.time_evaluator("forward", dev, number=1, repeat=cli.repeat)(*args).median * 1e3

    print(f"[vit-tower] image_embed (tower + merger, VM end-to-end): {ms:.2f} ms")
    print()
    if cli.config == "0.8B":
        print(f"  fidelity bar: §23 measured image_embed = 172.7 ms "
              f"(lib_vl3.so, flash on, 2520 patches).  this leg: {ms:.2f} ms "
              f"({ms / 172.7:.2f}x)")
    else:
        print("  compare against the 0.8B leg of this same bench, not against §23 directly.")


if __name__ == "__main__":
    main()
