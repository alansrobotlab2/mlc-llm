#!/usr/bin/env python3
"""vit_flash_tir.py — item 0r's second gate: can TIR reach the rate the probe found?

§22.2 measured the ceiling with hand-written CUDA (`scripts/vit_flash_probe.cu`,
1.77 TFLOP/s, 11.05 ms/layer) and flagged the risk that matters: **break-even needs
1.33 TFLOP/s, and dlight's generated fp32 matmul gets 1.03.** The shipping kernel has
to be TIR (CLAUDE.md), so the open question is not "is flash attention faster" — that
is answered — but "can TIR express it at the rate that makes it faster".

This compiles **the shipped kernel itself** — `mlc_llm.op.vit_flash_attn._flash_func` —
standing alone: no model, no compile pipeline, no integration. It used to hold a second
copy of the TIR, which could drift from the one that ships and would then be measuring
nothing. Correctness is checked against a NumPy reference at sequence lengths that are
not multiples of the tile, so the partial-tile paths are exercised — the .cu probe's bar.

It is also where `_TILES` comes from. `--sweep` enumerates every tile shape the kernel
can be *instantiated* at for a head_dim (the structural constraints live in
`vit_flash_attn._tile_constraints`, so this cannot disagree with what ships), verifies
each against NumPy, and times it. Both table entries were chosen here:

    source .envrc.local
    python scripts/vit_flash_tir.py                              # the shipped 0.8B tile
    python scripts/vit_flash_tir.py --head-dim 72 --heads 16      # the shipped 35B tile
    python scripts/vit_flash_tir.py --head-dim 72 --heads 16 --sweep
    python scripts/vit_flash_tir.py --seqs 1260,2520,5040
"""
from __future__ import annotations

import argparse
import contextlib
import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import numpy as np  # noqa: E402
import tvm  # noqa: E402

from mlc_llm.op import vit_flash_attn  # noqa: E402

# The tower's own config: the cat fixture at its native patch count.
H, D, LAYERS = 12, 64, 12


@contextlib.contextmanager
def _tile(head_dim: int, shape):
    """Build the shipped kernel at `shape` instead of its table entry, for the sweep."""
    saved = vit_flash_attn._TILES.get(head_dim)  # noqa: SLF001
    vit_flash_attn._TILES[head_dim] = shape  # noqa: SLF001
    try:
        yield
    finally:
        if saved is None:
            vit_flash_attn._TILES.pop(head_dim, None)  # noqa: SLF001
        else:
            vit_flash_attn._TILES[head_dim] = saved  # noqa: SLF001


def build(target, heads: int, head_dim: int, scale: float, shape=None):
    """Compile the shipped PrimFunc. `shape` overrides the table entry."""
    ctx = _tile(head_dim, shape) if shape else contextlib.nullcontext()
    with ctx:
        func = vit_flash_attn._flash_func(heads, head_dim, scale)  # noqa: SLF001
    func = func.with_attr("global_symbol", "flash_attn")
    return tvm.compile(func, target=target)


def reference(q, k, v, scale):
    out = np.empty_like(q)
    for h in range(q.shape[0]):
        s = (q[h] * scale) @ k[h].T
        s = s - s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        out[h] = (p / p.sum(axis=-1, keepdims=True)) @ v[h]
    return out


def _inputs(dev, heads, seq, head_dim, seed=0):
    rng = np.random.default_rng(seed)
    q, k, v = (rng.standard_normal((heads, seq, head_dim), dtype="float32") * 0.3
               for _ in range(3))
    tq, tk, tv = (tvm.runtime.tensor(x, device=dev) for x in (q, k, v))
    to = tvm.runtime.tensor(np.zeros((heads, seq, head_dim), "float32"), device=dev)
    return (q, k, v), (tq, tk, tv, to)


def _candidates(head_dim: int):
    """Every tile the kernel can be instantiated at, per its structural constraints."""
    out = []
    for BM, BN, TX, TY in itertools.product(
        (32, 64, 128), (16, 32, 36, 48, 64, 72), range(1, 65), (4, 8, 16, 32)
    ):
        NT = TX * TY
        if not 64 <= NT <= 1024:
            continue
        if vit_flash_attn._tile_constraints(head_dim, (BM, BN, TX, TY)):  # noqa: SLF001
            continue
        RM, RN, RO = BM // TY, BN // TX, head_dim // TX
        if RM * (RN + RO) > 200:                       # register-tile sanity
            continue
        PARTS = NT // BM
        smem = (BM * (head_dim + 1) + BN * (head_dim + 1) + BN * head_dim
                + BM * (BN + 1) + 4 * BM + 2 * BM * PARTS) * 4
        if smem > 100 * 1024:
            continue
        out.append((BM, BN, TX, TY))
    return out


def sweep(dev, target, heads, head_dim, seq, repeat):
    """Verify then time every expressible tile. This is where `_TILES` comes from."""
    cands = _candidates(head_dim)
    print(f"\n[sweep] head_dim={head_dim} heads={heads} seq={seq}: "
          f"{len(cands)} expressible tiles")
    (q, k, v), tensors = _inputs(dev, heads, seq, head_dim)
    scale = 1.0 / np.sqrt(head_dim)
    ref = reference(q, k, v, scale)
    flop = 2.0 * 2.0 * heads * seq * seq * head_dim

    rows = []
    for shape in cands:
        tag = "BM%-4d BN%-4d TX%-3d TY%-3d NT%-4d" % (*shape, shape[2] * shape[3])
        try:
            mod = build(target, heads, head_dim, scale, shape)
            mod["flash_attn"](*tensors)
            dev.sync()
            err = float(np.abs(tensors[3].numpy() - ref).max())
            if not np.isfinite(err) or err > 2e-5:
                print(f"  {tag}  *** MISMATCH *** {err:.2e}")
                continue
            ms = mod.mod.time_evaluator("flash_attn", dev, number=1, repeat=repeat)(
                *tensors).median * 1e3
            tf = flop / (ms * 1e-3) / 1e12
            rows.append((tf, ms, tag))
            print(f"  {tag}  {ms:8.2f} ms  {tf:5.2f} TFLOP/s  err={err:.1e}")
        except Exception as exc:  # noqa: BLE001 - a tile that will not compile is a result
            print(f"  {tag}  skipped ({type(exc).__name__})")

    print(f"\n[sweep] best for head_dim={head_dim}:")
    for tf, ms, tag in sorted(rows, reverse=True)[:5]:
        print(f"  {tag}  {ms:8.2f} ms  {tf:5.2f} TFLOP/s")
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seqs", default="1260,2520,5040")
    p.add_argument("--repeat", type=int, default=10)
    p.add_argument("--heads", type=int, default=H)
    p.add_argument("--head-dim", type=int, default=D)
    p.add_argument("--sweep", action="store_true",
                   help="time every expressible tile, not just the shipped one")
    cli = p.parse_args()

    dev = tvm.cuda(0)
    target = tvm.target.Target.from_device(dev)
    heads, head_dim = cli.heads, cli.head_dim
    scale = 1.0 / np.sqrt(head_dim)

    if cli.sweep:
        sweep(dev, target, heads, head_dim, int(cli.seqs.split(",")[0]) if cli.seqs else 2520,
              cli.repeat)
        return

    shape = vit_flash_attn._TILES.get(head_dim)  # noqa: SLF001
    if shape is None:
        print(f"no tile for head_dim={head_dim}; run with --sweep to find one")
        sys.exit(1)
    print(f"[tile] head_dim={head_dim} heads={heads} -> BM/BN/TX/TY = {shape}")
    mod = build(target, heads, head_dim, scale)

    # Correctness first: a fast wrong kernel answers nothing.
    for s in (200, 1000):
        (q, k, v), tensors = _inputs(dev, heads, s, head_dim)
        mod["flash_attn"](*tensors)
        dev.sync()
        err = np.abs(tensors[3].numpy() - reference(q, k, v, scale)).max()
        print(f"[verify] seq={s:<5} (partial m- and n-tiles) max abs diff {err:.3e}  "
              f"{'OK' if err < 2e-5 else '*** MISMATCH ***'}")
        if not err < 2e-5:
            sys.exit(1)

    peak = 16 * 128 * 2 * 1.3005e9   # GA10B: 16 SMs x 128 fp32 lanes, §22.2's basis
    print(f"\n{'seq':>6} {'ms/layer':>9} {'TFLOP/s':>9} {'% peak':>8}   "
          f"vs the .cu probe / vs dlight's 1.03")
    for s in (int(x) for x in cli.seqs.split(",")):
        _arrays, tensors = _inputs(dev, heads, s, head_dim)
        ms = mod.mod.time_evaluator("flash_attn", dev, number=1, repeat=cli.repeat)(
            *tensors).median * 1e3
        flop = 2.0 * 2.0 * heads * s * s * head_dim
        tf = flop / (ms * 1e-3) / 1e12
        print(f"{s:6d} {ms:9.2f} {tf:9.2f} {100 * flop / (ms * 1e-3) / peak:7.1f}%   "
              f"{tf / 1.77:5.2f}x / {tf / 1.03:5.2f}x")

    print("\nBreak-even against the block it replaces needs 1.33 TFLOP/s (§22.2).")
    print("The hand-written CUDA reference reaches 1.77; dlight's default fp32 matmul 1.03.")


if __name__ == "__main__":
    main()
