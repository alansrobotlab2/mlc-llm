#!/usr/bin/env python3
"""vit_tower_parity.py — our Qwen3-VL vision tower vs HuggingFace's, standalone.

The 35B's tower is the piece with no prior coverage: 27 blocks / 1152 wide /
head_dim **72**, where every earlier VL measurement was taken on 12 / 768 / 64.

Loads only the tower, both sides, so the whole gate costs ~4 GB rather than the
37.5 GB a full fp8 reference leg needs — which matters because this box shares 61 GB
between CPU and GPU and usually has other work resident. It also isolates cleanly: a
failure here is the tower, not the backbone, the loader, or mRoPE.

  * HF side — `Qwen3_5MoeVisionModel` from the checkpoint's own `vision_config`, with
    `model.visual.*` read out of the safetensors. On the FP8 release the whole tower
    sits in `modules_to_not_convert`, so those are unquantized bf16 weights and this
    is an *exact* oracle, not the W8A16 one a full fp8 leg would give.
  * MLC side — `Qwen3VLVisualModel` on the same weights, through the same pass
    ordering the real lib uses.

⚠ **Do not build the reference tower on the meta device.** `inv_freq` on
`Qwen3_5MoeVisionRotaryEmbedding` is registered with `persistent=False`, so it is not
in the state_dict; `to_empty()` leaves it uninitialized and `load_state_dict` will not
restore it. The tower then rotates by garbage and the gate fails with a large,
plausible-looking error that is entirely the harness. An earlier version of this
script did exactly that and had to be thrown away — see §24.6. Constructing normally
(below) computes the buffer in `__init__`, which is why it is worth the extra
allocation.

    python scripts/vit_tower_parity.py --config 35B
    python scripts/vit_tower_parity.py --config 0.8B      # the known-good control

**The bar is measured, not chosen.** Our tower runs fp16 and HF's reference runs fp32,
and on the 0.8B the tower's *own* fp32-vs-fp16 movement is already rel_max 1.29 /
rel_mean 0.0059 — so a fixed 1e-2 bar sits below the precision floor and can never
pass, no matter how correct the implementation is. (The output has a 40x dynamic
range, mean |out| 0.125 against max 5.2, which is what inflates rel_max.) So this
runs HF twice, fp32 and fp16, takes the fp16-vs-fp32 delta as the floor, and asks
whether our fp16 tower lands within `--slack` times it. Same discipline as measuring
a copy at the target size before rooflining a kernel: establish the floor, then
compare against it.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

CHECKPOINTS = {
    # The FP8 release for the 35B: its tower is bf16 (unquantized), and it is 37.5 GB
    # on disk rather than 75, so the safetensors read is cheaper for the same tensors.
    "35B": "models--Qwen--Qwen3.6-35B-A3B-FP8",
    "0.8B": "models--Qwen--Qwen3.5-0.8B",
}
HUB = os.path.expanduser("~/.cache/huggingface/hub")


def _snapshot(name: str) -> str:
    hits = glob.glob(f"{HUB}/{name}/snapshots/*")
    if not hits:
        raise SystemExit(f"checkpoint not found: {name}")
    return hits[0]


def _load_visual_weights(snap: str) -> dict:
    """Every `model.visual.*` tensor as float32 numpy, keyed without the prefix."""
    import torch
    from safetensors import safe_open

    index = os.path.join(snap, "model.safetensors.index.json")
    shards: dict[str, list[str]] = {}
    if os.path.exists(index):
        for key, shard in json.load(open(index))["weight_map"].items():
            if key.startswith("model.visual."):
                shards.setdefault(shard, []).append(key)
    else:
        for f in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
            with safe_open(f, framework="numpy") as fh:
                keys = [k for k in fh.keys() if k.startswith("model.visual.")]
            if keys:
                shards[os.path.basename(f)] = keys

    out = {}
    for shard, keys in shards.items():
        with safe_open(os.path.join(snap, shard), framework="pt") as fh:
            for k in keys:
                out[k[len("model.visual.") :]] = fh.get_tensor(k).to(torch.float32).numpy()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=sorted(CHECKPOINTS), default="35B")
    p.add_argument("--image", default="tests/multimodal/cat.jpeg")
    p.add_argument("--hf-device", default="cuda",
                   help="where to run the reference tower. CPU fp32 through 27 blocks at "
                        "2520 tokens takes >30 min; the tower is only ~1.8 GB fp32.")
    p.add_argument("--slack", type=float, default=3.0,
                   help="how many times HF's own fp32->fp16 movement our fp16 tower may differ by")
    cli = p.parse_args()

    import torch
    from PIL import Image

    snap = _snapshot(CHECKPOINTS[cli.config])
    cfg_json = json.load(open(os.path.join(snap, "config.json")))
    vc = cfg_json["vision_config"]
    lm_hidden = cfg_json["text_config"]["hidden_size"]
    merge = int(vc["spatial_merge_size"])
    print(f"[parity] checkpoint : {os.path.basename(snap)}")
    print(f"[parity] vision     : depth={vc['depth']} hidden={vc['hidden_size']} "
          f"heads={vc['num_heads']} head_dim={vc['hidden_size'] // vc['num_heads']} "
          f"inter={vc['intermediate_size']} out={vc['out_hidden_size']}")

    weights = _load_visual_weights(snap)
    print(f"[parity] visual tensors read: {len(weights)}")

    # ── Inputs. Both legs get HF's pixels ───────────────────────────────────
    # HF derives pos_embeds and the vision rotary internally from `grid_thw`, in its
    # own canonical patch order. The two legs must therefore agree on pixels before
    # anything downstream is meaningful. Our own `pixel_values` is covered separately
    # by tests/multimodal/test_preproc_parity.py.
    from transformers import AutoProcessor

    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import preprocess_image

    image = Image.open(cli.image).convert("RGB")
    processor = AutoProcessor.from_pretrained(snap, trust_remote_code=True)
    hf_inputs = processor(images=[image], text=["<|image_pad|>"], return_tensors="pt")
    hf_pixels = hf_inputs["pixel_values"].to(torch.float32).numpy()
    hf_grid = tuple(int(x) for x in hf_inputs["image_grid_thw"][0].tolist())

    pre = preprocess_image(
        np.asarray(image, dtype=np.uint8),
        pos_embed_weight=weights["pos_embed.weight"].astype(np.float32),
        patch_size=int(vc["patch_size"]),
        temporal_patch_size=int(vc["temporal_patch_size"]),
        spatial_merge_size=merge,
        vision_hidden_size=int(vc["hidden_size"]),
        vision_num_heads=int(vc["num_heads"]),
        num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
    )
    if tuple(pre.image_grid_thw) != hf_grid:
        raise SystemExit(
            f"grid mismatch: ours {tuple(pre.image_grid_thw)} vs HF {hf_grid} — "
            "smart_resize disagrees, so pos_embeds/rotary are for a different image"
        )
    print(f"[parity] grid {hf_grid}: {hf_pixels.shape[0]} patches -> "
          f"{hf_pixels.shape[0] // merge**2} tokens")

    # ── HF reference ────────────────────────────────────────────────────────
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeVisionConfig,
        Qwen3_5MoeVisionModel,
    )

    # Constructed normally, NOT on meta — see the module docstring. `inv_freq` is a
    # non-persistent buffer and only exists if __init__ actually runs on real storage.
    hf_tower = Qwen3_5MoeVisionModel(Qwen3_5MoeVisionConfig(**vc))
    missing, unexpected = hf_tower.load_state_dict(
        {k: torch.from_numpy(v) for k, v in weights.items()}, strict=False
    )
    # `inv_freq` being "missing" is expected and correct: it is non-persistent and was
    # computed in __init__. Anything else missing means a real weight did not land.
    real_missing = [k for k in missing if not k.endswith("inv_freq")]
    print(f"[parity] HF load: {len(real_missing)} real missing, {len(unexpected)} unexpected")
    if real_missing:
        raise SystemExit(f"weights did not land: {real_missing[:8]}")
    dev_hf = cli.hf_device
    grid_t = torch.tensor([list(hf_grid)], dtype=torch.long, device=dev_hf)
    print(f"[parity] reference tower on {dev_hf}")

    def _run_hf(dtype):
        tower = hf_tower.to(device=dev_hf, dtype=dtype).eval()
        with torch.inference_mode():
            out = tower(torch.from_numpy(hf_pixels).to(device=dev_hf, dtype=dtype),
                        grid_thw=grid_t)
        return out.pooler_output.detach().float().cpu().numpy()

    hf_merged = _run_hf(torch.float32)      # the oracle
    hf_fp16 = _run_hf(torch.float16)        # the precision floor, measured not assumed

    # ── MLC ─────────────────────────────────────────────────────────────────
    import tvm
    from tvm import relax
    from tvm.relax.frontend.nn import spec
    from tvm.s_tir import dlight as dl

    from mlc_llm.compiler_pass.blas_dispatch import BLASDispatch
    from mlc_llm.compiler_pass.fuse_transpose_matmul import FuseTransposeMatmul
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_model import Qwen3VLVisualModel
    from mlc_llm.model.vision.qwen3_vl_vit import Qwen3VLVisionConfig

    mcfg = Qwen3VLVisionConfig.from_hf(vc, lm_hidden)
    model = Qwen3VLVisualModel(mcfg)
    model.to(dtype=mcfg.dtype)
    patch_dim = mcfg.in_channels * mcfg.temporal_patch_size * mcfg.patch_size**2
    mod, named_params = model.export_tvm(
        spec={
            "forward": {
                "pixel_values": spec.Tensor(["num_patches", patch_dim], mcfg.dtype),
                "pos_embeds": spec.Tensor(["num_patches", mcfg.hidden_size], mcfg.dtype),
                "rotary_cos": spec.Tensor(["num_patches", mcfg.head_dim], mcfg.dtype),
                "rotary_sin": spec.Tensor(["num_patches", mcfg.head_dim], mcfg.dtype),
            }
        }
    )
    dev = tvm.cuda(0)
    target = tvm.target.Target.from_device(dev)
    with target:
        mod = BLASDispatch(target)(mod)
        mod = FuseTransposeMatmul()(mod)
        mod = relax.transform.LegalizeOps()(mod)
        mod = relax.transform.AnnotateTIROpPattern()(mod)
        mod = relax.transform.FoldConstant()(mod)
        mod = relax.transform.FuseOps()(mod)
        mod = relax.transform.FuseTIR()(mod)
        mod = dl.ApplyDefaultSchedule(
            dl.gpu.Matmul(), dl.gpu.GEMV(), dl.gpu.Reduction(),
            dl.gpu.GeneralReduction(), dl.gpu.Fallback(),
        )(mod)
    vm = relax.VirtualMachine(relax.build(mod, target=target), device=dev)

    args = [
        tvm.runtime.tensor(hf_pixels.astype(pre.pixel_values.dtype), device=dev),
        tvm.runtime.tensor(pre.pos_embeds, device=dev),
        tvm.runtime.tensor(pre.rotary_cos, device=dev),
        tvm.runtime.tensor(pre.rotary_sin, device=dev),
    ]
    for name, param in named_params:
        if name not in weights:
            raise SystemExit(f"MLC param with no HF source: {name}")
        want = tuple(int(x) for x in param.shape)
        if weights[name].shape != want:
            raise SystemExit(f"{name}: HF{weights[name].shape} vs MLC{want}")
        args.append(tvm.runtime.tensor(weights[name].astype(param.dtype), device=dev))
    mlc_merged = vm["forward"](*args).numpy().astype(np.float32)

    # ── Verdict ─────────────────────────────────────────────────────────────
    if hf_merged.shape != mlc_merged.shape:
        raise SystemExit(f"FAIL: shape {hf_merged.shape} vs {mlc_merged.shape}")
    scale = max(float(np.abs(hf_merged).mean()), 1e-6)

    def _err(a):
        d = np.abs(hf_merged - a) / scale
        # `max` over 645k elements is a single order statistic and moves with the
        # device the reference runs on (CPU 1.29 vs CUDA 0.93 on the same weights),
        # so it is reported but not gated. mean and p99.9 are the stable ones.
        return float(d.mean()), float(np.percentile(d, 99.9)), float(d.max())

    floor_mean, floor_p999, floor_max = _err(hf_fp16)
    ours_mean, ours_p999, ours_max = _err(mlc_merged)
    print()
    print(f"[parity] merger out {hf_merged.shape}   |out| mean={scale:.4f} "
          f"max={float(np.abs(hf_merged).max()):.4f}")
    print(f"{'':12s}{'rel_mean':>12s}{'rel_p99.9':>12s}{'rel_max':>12s}")
    print(f"{'HF fp16':12s}{floor_mean:12.6f}{floor_p999:12.5f}{floor_max:12.5f}"
          "   <- measured precision floor")
    print(f"{'MLC fp16':12s}{ours_mean:12.6f}{ours_p999:12.5f}{ours_max:12.5f}")
    print(f"{'ratio':12s}{ours_mean / max(floor_mean, 1e-9):12.2f}"
          f"{ours_p999 / max(floor_p999, 1e-9):12.2f}"
          f"{ours_max / max(floor_max, 1e-9):12.2f}   <- gated on mean and p99.9 "
          f"at {cli.slack}x; max is informational")
    ok = (ours_mean <= cli.slack * floor_mean) and (ours_p999 <= cli.slack * floor_p999)
    print()
    print(("PASS" if ok else "FAIL")
          + f": our fp16 tower is within {cli.slack}x HF's own fp32->fp16 movement")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
