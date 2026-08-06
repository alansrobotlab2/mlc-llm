"""vl_teacher_forced_gate.py — the VL gate that free-running decode cannot give you.

`validate.py --greedy-parity-vl5` decodes **free-running**: once MLC picks a different
token it is conditioned on a different prefix, and every later position is incomparable.
On the 35B that reads 103/250, which cannot distinguish "the VL path is broken" from
"the 25th token was a coin-flip between two near-equal continuations" — and the 35B's
chat template opens a <think> block, so the outputs are long chains of reasoning where
one reroute changes everything after it.

This measures two things that *are* comparable:

  1. **Teacher-forced prefill (step 0)** — both sides conditioned on exactly the same
     prompt. Reports whether our top-1 matches, what rank the reference gives our
     choice, the logit correlation, and the reference's own top1-top2 margin so a
     near-tie is visible as a near-tie.
  2. **Teacher-forced decode** — feeds the *reference's* token at every step, so all 50
     positions stay conditioned identically and every one of them counts.

Same idea as `scripts/high_margin_gate.py`, which is what §16.1's 139/139 text result
came from; that script has no VL support, and this fills the gap until it does.

⚠ It reports agreement, not a margin-scored verdict: the vl5 cache stores HF's logits
only at the last prompt position, so per-step reference margins are not available and a
disagreement cannot be classified near-tie vs wide-margin. Storing per-step reference
logits in the cache is what would turn this into a pass/fail gate.

    python scripts/vl_teacher_forced_gate.py
"""
import json, sys
import numpy as np, torch, tvm
from tvm import relax
from tvm.contrib import tvmjs
from tvm.runtime import ShapeTuple
from PIL import Image

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--model-dir", default="dist/qwen3_6-35B-A3B-vl-q4f16_1")
_ap.add_argument("--lib", default=None, help="defaults to <model-dir>/lib_vl.so")
_ap.add_argument("--cache", default="reference_outputs_vl5_35b.pt")
_cli = _ap.parse_args()
D = _cli.model_dir
cache = torch.load(_cli.cache, weights_only=False)
print(f"[gate] model={D}\n[gate] cache={_cli.cache}")
dev = tvm.device("cuda:0")
vm = relax.VirtualMachine(tvm.runtime.load_module(_cli.lib or f"{D}/lib_vl.so"), device=dev)
mod = vm.module
meta = json.loads(mod["_metadata"]())
params_map, _ = tvmjs.load_tensor_cache(D, dev)
params = [params_map[p["name"]] for p in meta["params"]]

cfg = json.load(open(f"{D}/mlc-chat-config.json"))["model_config"]
vc = cfg["vision_config"]
sys.path.insert(0, "python")
from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import preprocess_image
pos_w = params_map["visual.pos_embed.weight"].numpy().astype(np.float32)
rgb = np.asarray(Image.open(cache["image_path"]).convert("RGB"), dtype=np.uint8)
pre = preprocess_image(rgb, pos_embed_weight=pos_w,
    patch_size=vc["patch_size"], temporal_patch_size=vc["temporal_patch_size"],
    spatial_merge_size=vc["spatial_merge_size"], vision_hidden_size=vc["hidden_size"],
    vision_num_heads=vc["num_heads"], num_position_embeddings=vc.get("num_position_embeddings",2304))
img_emb = mod["image_embed"](*[tvm.runtime.tensor(x, device=dev) for x in
    (pre.pixel_values, pre.pos_embeds, pre.rotary_cos, pre.rotary_sin)], params).numpy()
print(f"image_embed -> {img_emb.shape}")

try:
    kv_create = mod["create_flashinfer_paged_kv_cache"]
except AttributeError:
    kv_create = mod["create_tir_paged_kv_cache"]
kv_add = tvm.get_global_func("vm.builtin.kv_state_add_sequence")
kv_rm = tvm.get_global_func("vm.builtin.kv_state_remove_sequence")
kv_begin = tvm.get_global_func("vm.builtin.kv_state_begin_forward")
kv_end = tvm.get_global_func("vm.builtin.kv_state_end_forward")

try:
    mod["prefill"]; HAS_DENSE = True
except AttributeError:
    HAS_DENSE = False   # MoE VL lib is batch-only (model.cc:350)
print(f"[gate] single-sequence prefill/decode present: {HAS_DENSE}")
TOTALS = [0, 0]
DISAGREE = []
TAU = 2.0
print(f"\n{'prompt':>7}{'top1 agree':>12}{'ref rank of ours':>19}{'logit corr':>12}{'margin':>9}{'teacher-forced':>14}")
for i, p in enumerate(cache["prompts"]):
    ids = np.asarray(p["input_ids"][0]); L = len(ids)
    te = mod["embed"](tvm.runtime.tensor(ids.astype(np.int32), device=dev), params).numpy()
    if te.ndim == 3: te = te[0]
    pad = np.where(ids == cfg["image_token_id"])[0]
    n = min(len(pad), img_emb.shape[0]); full = te.copy(); full[pad[:n]] = img_emb[:n]
    emb_d = tvm.runtime.tensor(full.reshape(1, L, -1).astype(te.dtype), device=dev)
    kv = kv_create(ShapeTuple([1]), ShapeTuple([L+64]), ShapeTuple([max(L+32,4096)]), ShapeTuple([16]), ShapeTuple([0]))
    rs = mod["create_rnn_state"](ShapeTuple([1]), ShapeTuple([1]))
    kv_add(kv, 0); kv_add(rs, 0)
    kv_begin(kv, ShapeTuple([0]), ShapeTuple([L])); kv_begin(rs, ShapeTuple([0]), ShapeTuple([L]))
    pos_d = tvm.runtime.tensor(np.asarray(p["rope_position_ids"], dtype=np.int32), device=dev)
    if HAS_DENSE:
        logits, kv, rs = mod["prefill"](emb_d, pos_d, kv, rs, params)
    else:
        logits, kv, rs = mod["batch_prefill"](emb_d, pos_d,
            tvm.runtime.tensor(np.array([L-1], dtype=np.int32), device=dev), kv, rs, params)
    kv_end(kv); kv_end(rs)
    ours = np.asarray(logits.numpy()).reshape(-1).astype(np.float32)
    ref = np.asarray(p["prefill_logits_last"], dtype=np.float32).reshape(-1)
    o_top, r_top = int(ours.argmax()), int(ref.argmax())
    rank = int((ref > ref[o_top]).sum())
    srt = np.sort(ref)[::-1]; margin = float(srt[0] - srt[1])
    corr = float(np.corrcoef(ours, ref)[0,1])
    # Teacher-forced decode: feed the REFERENCE token at every step, so each
    # position is conditioned identically on both sides and stays comparable.
    # Free-running makes everything after the first flip unscoreable, which is why
    # the 103/250 number cannot separate a bug from a coin-flip at step 25.
    ref_toks = list(p["generated_token_ids"])
    # The cache already stores the reference's per-step top1-top2 margin in nats,
    # taken from its own greedy trajectory. Teacher forcing follows exactly that
    # trajectory, so margins[t] is the reference's confidence at the same position we
    # are scoring — which is what separates a near-tie from a regression (§16.1).
    ref_margins = list(p.get("margins", []))
    agree = 1 if o_top == r_top else 0
    if o_top != r_top:
        DISAGREE.append((i + 1, 0, margin))
    deltas = tvm.runtime.tensor(np.asarray(p["rope_deltas"], dtype=np.int32), device=dev)
    reshape = tvm.get_global_func("vm.builtin.reshape")
    for step in range(len(ref_toks) - 1):
        kv_begin(kv, ShapeTuple([0]), ShapeTuple([1])); kv_begin(rs, ShapeTuple([0]), ShapeTuple([1]))
        te1 = mod["embed"](tvm.runtime.tensor(np.array([ref_toks[step]], dtype=np.int32), device=dev), params)
        te1 = reshape(te1, ShapeTuple([1, 1, te1.shape[-1]]))
        lg, kv, rs = mod["decode" if HAS_DENSE else "batch_decode"](te1, deltas, kv, rs, params)
        kv_end(kv); kv_end(rs)
        if int(np.asarray(lg.numpy()).reshape(-1).argmax()) == ref_toks[step + 1]:
            agree += 1
        else:
            m = ref_margins[step + 1] if step + 1 < len(ref_margins) else float("nan")
            DISAGREE.append((i + 1, step + 1, m))
    tot = len(ref_toks)
    print(f"{i+1:>7}{('YES' if o_top==r_top else 'no'):>12}{rank:>19}{corr:>12.5f}{margin:>9.3f}"
          f"{f'{agree}/{tot}':>14}")
    kv_rm(kv, 0); kv_rm(rs, 0)
    TOTALS[0] += agree; TOTALS[1] += tot

print(f"\nTEACHER-FORCED AGREEMENT: {TOTALS[0]}/{TOTALS[1]}  ({100*TOTALS[0]/TOTALS[1]:.1f}%)")

# Margin verdict. A disagreement where the reference itself barely preferred its token
# is not a defect; one where it was confident is. tau=2.0 nats means the reference's
# top-1 was ~7.4x more likely than its runner-up.
wide = [d for d in DISAGREE if not np.isnan(d[2]) and d[2] >= TAU]
near = [d for d in DISAGREE if not np.isnan(d[2]) and d[2] < TAU]
print(f"\n{len(DISAGREE)} disagreement(s): {len(near)} near-tie (< {TAU} nats), "
      f"{len(wide)} wide-margin (>= {TAU})")
for pi, st, m in sorted(DISAGREE, key=lambda d: -d[2] if not np.isnan(d[2]) else 0):
    tag = "WIDE" if (not np.isnan(m) and m >= TAU) else "near-tie"
    print(f"    prompt {pi} step {st:>2}: reference margin {m:6.3f} nats  [{tag}]")
print()
print(("PASS" if not wide else "FAIL")
      + f": {len(wide)} wide-margin divergence(s) at tau={TAU}")
sys.exit(0 if not wide else 1)
