#!/usr/bin/env python3
"""The `qwen3_5_vl` conversation template vs HuggingFace's own chat template.

`Conversation.as_prompt` returns a mixed list — strings and an `ImageData` — because
the engine expands the image to `embed_size` embedding slots itself. HF's template
writes those slots out as a literal `<|image_pad|>` run. Substituting the run back in
makes the two directly comparable, and that substitution is also what checks the count:
if the template and the tower disagreed about how many slots an image occupies, the
strings would differ by exactly that many pad tokens.

Both variants are covered. `qwen3_5_vl` must match `enable_thinking=True` and
`qwen3_5_vl_nothink` must match `enable_thinking=False` — including the trailing
separator after `</think>`, which is where a hand-written prompt is easiest to get
one newline wrong.

CPU only, tokenizer only — the vision tower is never constructed. The image is a
solid-colour PIL image; only its resolved grid matters.

Usage:
    .venv/bin/python tests/multimodal/test_vl_chat_template_vs_hf.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

MODEL_ID = "Qwen/Qwen3.5-0.8B"
QUERY = "What animal is in this picture?"


def _mlc_prompt(template_name: str, image, config) -> str:
    """Render through the MLC template, with the image put back as its pad run."""
    import tvm

    from mlc_llm.conversation_template import ConvTemplateRegistry
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import preprocess_image
    from mlc_llm.serve import data

    vc = config["vision_config"]
    pre = preprocess_image(
        np.asarray(image, dtype=np.uint8),
        patch_size=vc["patch_size"],
        temporal_patch_size=vc["temporal_patch_size"],
        spatial_merge_size=vc["spatial_merge_size"],
        vision_hidden_size=vc["hidden_size"],
        vision_num_heads=vc["num_heads"],
        num_position_embeddings=vc["num_position_embeddings"],
        pos_embed_weight=np.zeros((vc["num_position_embeddings"], vc["hidden_size"]), np.float32),
    )
    embed_size = pre.num_image_tokens(vc["spatial_merge_size"])
    image_data = data.ImageData(tvm.runtime.tensor(pre.pixel_values), embed_size)

    conversation = ConvTemplateRegistry.get_conv_template(template_name).model_copy(deep=True)
    conversation.messages.append(
        (
            "user",
            [
                {"type": "image_url", "image_url": {"url": "stub"}},
                {"type": "text", "text": QUERY},
            ],
        )
    )
    conversation.messages.append(("assistant", None))

    # `from_url` would fetch and re-preprocess; the image is already resolved above.
    original = data.ImageData.from_url
    data.ImageData.from_url = staticmethod(lambda url, cfg: image_data)
    try:
        parts = conversation.as_prompt({"model_type": "qwen3_5_vl", "model_config": config})
    finally:
        data.ImageData.from_url = original

    rendered = []
    for part in parts:
        if isinstance(part, data.ImageData):
            rendered.append("<|image_pad|>" * part.embed_size)
        else:
            rendered.append(part)
    return "".join(rendered), embed_size


def _hf_prompt(processor, image, enable_thinking: bool) -> str:
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": QUERY}],
        },
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )
    # HF writes one `<|image_pad|>` and expects the processor to expand it; do that here
    # so the comparison is against the fully-expanded prompt.
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    return processor.tokenizer.decode(inputs["input_ids"][0])


def main() -> int:
    from PIL import Image
    from transformers import AutoConfig, AutoProcessor

    print(f"[template] Loading processor and config from {MODEL_ID}…")
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    hf_config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
    vc = hf_config.vision_config
    config = {
        "vision_config": {
            "patch_size": vc.patch_size,
            "temporal_patch_size": vc.temporal_patch_size,
            "spatial_merge_size": vc.spatial_merge_size,
            "hidden_size": vc.hidden_size,
            "num_heads": vc.num_heads,
            "num_position_embeddings": vc.num_position_embeddings,
        }
    }

    image = Image.new("RGB", (640, 480), (120, 140, 160))
    ok = True
    for template_name, enable_thinking in (
        ("qwen3_5_vl", True),
        ("qwen3_5_vl_nothink", False),
    ):
        ours, embed_size = _mlc_prompt(template_name, image, config)
        ref = _hf_prompt(processor, image, enable_thinking)
        match = ours == ref
        ok &= match
        print(
            f"  {template_name:22s} [{'PASS' if match else 'FAIL'}]  "
            f"embed_size={embed_size}  len={len(ours)} vs {len(ref)}"
        )
        if not match:
            # Report the first divergence with the pad run collapsed, or the diff is
            # thousands of identical tokens wide and unreadable.
            collapse = lambda s: s.replace("<|image_pad|>" * embed_size, f"<|image_pad|>x{embed_size}")  # noqa: E731
            print(f"    ours: {collapse(ours)!r}")
            print(f"    ref : {collapse(ref)!r}")

    print(f"\n[template] OVERALL: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
