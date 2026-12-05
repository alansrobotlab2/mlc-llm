"""Build a tiny random-weight Qwen4-MoE checkpoint and cache HF reference outputs.

No small Qwen4 exists yet (only the 35B-A3B), so per-component parity is developed on a
random-weight model that has every Qwen4 feature at toy width: hyper-connections, PLE with
n-gram hashing, QSA attention with an indexer, GatedDeltaNet with the sigmoid output gate,
and the routed + shared MoE. Weights are saved with the real checkpoint's names
(`model.language_model.*`, n-gram table split into `shard_*`), so the MLC loader is exercised
exactly as on the 35B.

Run with the isolated transformers-main tree first on the path:
    PYTHONPATH=.qwen4_ref_site:$PYTHONPATH python scripts/qwen4_tiny_reference.py --out dist/qwen4-tiny-hf
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REF_SITE = Path(__file__).resolve().parent.parent / ".qwen4_ref_site"
if str(REF_SITE) not in sys.path:
    sys.path.insert(0, str(REF_SITE))

from transformers.models.qwen4_moe import (  # noqa: E402
    Qwen4MoeConfig,
    Qwen4MoeForConditionalGeneration,
)

TOKENIZER_SRC = "Qwen/Qwen4-35B-A3B"


def tiny_config(budget: int) -> Qwen4MoeConfig:
    layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 2
    text = dict(
        hidden_size=256,
        num_hidden_layers=len(layer_types),
        layer_types=layer_types,
        full_attention_interval=4,
        head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "mrope_section": [3, 3, 2],
            "mrope_interleaved": True,
        },
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        hc_count=4,
        hc_lowrank=32,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=1000,
        make_ngram_vocab_size_divisible_by=512,
        split_ngram_parts=16,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=budget,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        hidden_act="silu",
        rms_norm_eps=1e-6,
        vocab_size=248320,
        bos_token_id=248044,
        eos_token_id=248044,
        tie_word_embeddings=False,
        max_position_embeddings=1048576,
        mamba_ssm_dtype="float32",
        mtp_num_hidden_layers=0,
    )
    vision = dict(
        depth=1,
        hidden_size=64,
        intermediate_size=128,
        num_heads=2,
        out_hidden_size=256,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=2304,
        deepstack_visual_indexes=[],
    )
    return Qwen4MoeConfig(
        text_config=text,
        vision_config=vision,
        tie_word_embeddings=False,
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
    )


@torch.no_grad()
def randomize(model: torch.nn.Module, seed: int) -> None:
    """Replace HF's init with weights that make every component matter.

    HF zero-inits the (1 + w) RMSNorm weights and keeps projections at std 0.02, which makes
    norms the identity and activations tiny — a port could get a norm wrong and still pass.
    """
    g = torch.Generator().manual_seed(seed)
    for name, p in model.named_parameters():
        if not p.dtype.is_floating_point:
            continue
        shape = p.shape
        if name.endswith("A_log"):
            p.copy_(torch.log(torch.empty(shape).uniform_(1.0, 16.0, generator=g)))
        elif name.endswith("dt_bias"):
            p.copy_(torch.randn(shape, generator=g) * 0.5)
        elif "norm" in name:
            p.copy_(torch.randn(shape, generator=g) * 0.2)
        elif "embed_tokens" in name or "ngram_embedding" in name:
            p.copy_(torch.randn(shape, generator=g))
        elif p.ndim >= 2:
            fan_in = shape[-1]
            p.copy_(torch.randn(shape, generator=g) / (fan_in**0.5))
        else:
            p.copy_(torch.randn(shape, generator=g) * 0.1)
    # Round to bf16-representable values. MLC's tensor cache stores float32 params as bf16
    # (`tvmjs.dump_tensor_cache` encode_format="f32-to-bf16"), so a "q0f32" build otherwise
    # runs on different weights than the reference. The release checkpoint is bf16 anyway.
    for p in model.parameters():
        if p.dtype.is_floating_point:
            p.copy_(p.to(torch.bfloat16).to(p.dtype))


def write_release_layout(model, out: Path) -> None:
    """Rewrite the weights in the layout the released 35B uses.

    `save_pretrained` applies HF's reverse converters: it un-fuses the experts into
    `experts.{e}.gate_proj/...` and writes the n-gram table whole. The release instead has
    fused `experts.gate_up_proj` / `experts.down_proj` and the table split into
    `split_ngram_parts` row shards. Emulate the release so the MLC loader is tested on it.
    """
    from safetensors.torch import save_file

    for f in out.glob("model*.safetensors*"):
        f.unlink()
    parts = model.config.text_config.split_ngram_parts
    tensors = {}
    for name, t in model.state_dict().items():
        t = t.detach().cpu().contiguous()
        if name.endswith("ngram_embedding.weight"):
            base = name[: -len("weight")]
            for k, chunk in enumerate(torch.chunk(t, parts, dim=0)):
                tensors[f"{base}shard_{k}.weight"] = chunk.contiguous()
        else:
            tensors[name] = t
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    index = {"metadata": {}, "weight_map": {k: "model.safetensors" for k in tensors}}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))
    print(f"wrote release layout: {len(tensors)} tensors")


PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "In 1905, Albert Einstein published four papers that changed physics forever. The first",
    "def fibonacci(n):\n    if n < 2:\n        return n\n",
]


def capture_names(model) -> list[str]:
    names = []
    for n, _ in model.named_modules():
        tail = n.split(".")[-1]
        if tail in {
            "ple",
            "ple_embedding",
            "attn_hyper_connection",
            "mlp_hyper_connection",
            "linear_attn",
            "self_attn",
            "mlp",
            "indexer",
            "hyper_connection_mixer",
        } or (n.count(".") == 3 and ".layers." in n):
            names.append(n)
    return names


@torch.no_grad()
def run_traces(model, tok, device, decode_steps: int) -> dict:
    """Full-sequence pass with per-module hooks, then an incremental prefill+decode trace."""
    lm = model.model.language_model
    names = capture_names(model)
    modules = dict(model.named_modules())
    out: dict = {"prompts": [], "eos_prompt": None}

    eos = model.config.text_config.eos_token_id
    eos = eos[0] if isinstance(eos, list) else eos
    prompt_ids = [tok(p, add_special_tokens=False)["input_ids"] for p in PROMPTS]
    # An EOS mid-prompt resets the n-gram segment: the hash must not see across it.
    a = tok("Hello there, friend.", add_special_tokens=False)["input_ids"]
    b = tok("New segment starts here and continues", add_special_tokens=False)["input_ids"]
    prompt_ids.append(a + [eos] + b)

    for pi, ids in enumerate(prompt_ids):
        x = torch.tensor([ids], device=device)
        captured: dict[str, torch.Tensor] = {}
        hooks = []
        for n in names:
            def hook(_m, _i, o, n=n):
                t = o[0] if isinstance(o, tuple) else o
                captured[n] = t.detach().float().cpu()
            hooks.append(modules[n].register_forward_hook(hook))
        full = model(input_ids=x, use_cache=False)
        for h in hooks:
            h.remove()

        # Incremental: prefill all-but-last 5, then feed 5 prompt tokens one at a time, then greedy.
        split = max(1, len(ids) - 5)
        res = model(input_ids=x[:, :split], use_cache=True)
        cache = res.past_key_values
        step_logits = [res.logits[0, -1].float().cpu()]
        for t in range(split, len(ids)):
            res = model(input_ids=x[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = res.past_key_values
            step_logits.append(res.logits[0, -1].float().cpu())
        gen = []
        nxt = int(step_logits[-1].argmax())
        for _ in range(decode_steps):
            gen.append(nxt)
            res = model(input_ids=torch.tensor([[nxt]], device=device), past_key_values=cache, use_cache=True)
            cache = res.past_key_values
            step_logits.append(res.logits[0, -1].float().cpu())
            nxt = int(step_logits[-1].argmax())

        out["prompts"].append(
            {
                "input_ids": ids,
                "full_logits": full.logits[0].float().cpu(),
                "modules": captured,
                "prefill_split": split,
                "incremental_logits": torch.stack(step_logits),
                "greedy": gen,
            }
        )
        print(f"prompt {pi}: {len(ids)} tok, greedy {gen[:10]}...")
        # Incremental vs full-sequence logits must agree inside HF itself, or the cache path is not
        # a valid reference for the MLC decode path.
        inc = torch.stack(step_logits[: len(ids) - split + 1])
        ref = full.logits[0, split - 1 :].float().cpu()
        print(f"   HF self-consistency incremental vs full: max|d|={((inc - ref).abs().max()):.3e}")
    out["capture_names"] = names
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist/qwen4-tiny-hf")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decode-steps", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    # cuDNN convs default to TF32 even for fp32 tensors (allow_tf32=True), which puts ~1e-3
    # relative error into HF's GDN/PLE conv1d. The reference must be true fp32.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_SRC, subfolder="tokenizer-compat")

    dense_budget = 1 << 20
    cfg = tiny_config(budget=dense_budget)
    model = Qwen4MoeForConditionalGeneration(cfg).float()
    randomize(model, args.seed)
    model.save_pretrained(out, max_shard_size="200MB")
    tok.save_pretrained(out)
    write_release_layout(model, out)

    # Round-trip through HF's loader from the release layout: proves fused experts load as-is and
    # that HF concatenates `shard_0..shard_{P-1}` in numeric order (P=16 makes shard_10 vs shard_2
    # sort differently from lexicographic).
    reloaded = Qwen4MoeForConditionalGeneration.from_pretrained(out, dtype=torch.float32, use_kernels=False)
    src = dict(model.named_parameters())
    worst = max((src[n] - p).abs().max().item() for n, p in reloaded.named_parameters())
    print(f"save/reload round-trip max|d| = {worst:.3e}")
    assert worst == 0.0, "HF round-trip is not exact; shard order or a converter is lossy"
    del reloaded

    model = model.to(args.device).eval()
    results = {}
    for tag, budget in (("dense", dense_budget), ("sparse16", 16)):
        for layer in model.model.language_model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.indexer.token_budget = budget
        model.config.text_config.indexer_budget = budget
        print(f"== {tag} (indexer_budget={budget})")
        results[tag] = run_traces(model, tok, args.device, args.decode_steps)
    torch.save(results, out / "reference_tiny.pt")
    print(f"saved {out / 'reference_tiny.pt'}")


if __name__ == "__main__":
    main()
