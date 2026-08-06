"""Qwen3.5-VL conversation templates.

Identical to `qwen3_5` / `qwen3_5_nothink` except that an image is bracketed by
`<|vision_start|>` … `<|vision_end|>`, matching the model's own chat template:

    <|vision_start|><|image_pad|><|vision_end|>

The `<|image_pad|>` run is *not* emitted here. The engine substitutes the
`ImageData` for `embed_size` embedding slots on both the embedding and the mRoPE
side, so writing the pad tokens literally would double-count them. The count is a
property of the image's resolved patch grid, not of the architecture, which is
why it cannot be baked into a template string at all.

`<|vision_start|>` is load-bearing rather than decorative: mRoPE locates images by
that token (HF's rule), and `compute_mrope_payload` raises if the number of marked
images disagrees with the number the request carries. A template that dropped it
would not error — it would lay the image out as plain text.
"""

from mlc_llm.protocol.conversation_protocol import Conversation, MessagePlaceholders

from .registry import ConvTemplateRegistry

ConvTemplateRegistry.register_conv_template(
    Conversation(
        name="qwen3_5_vl",
        system_template=f"<|im_start|>system\n{MessagePlaceholders.SYSTEM.value}<|im_end|>\n",
        system_message="You are a helpful assistant.",
        roles={
            "user": "<|im_start|>user",
            "assistant": "<|im_start|>assistant\n<think>",
        },
        seps=["<|im_end|>\n"],
        role_content_sep="\n",
        role_empty_sep="\n",
        stop_str=["<|endoftext|>", "<|im_end|>"],
        stop_token_ids=[248046, 248044],
        image_prefix="<|vision_start|>",
        image_suffix="<|vision_end|>",
    )
)

ConvTemplateRegistry.register_conv_template(
    Conversation(
        name="qwen3_5_vl_nothink",
        system_template=f"<|im_start|>system\n{MessagePlaceholders.SYSTEM.value}<|im_end|>\n",
        system_message="You are a helpful assistant.",
        roles={
            "user": "<|im_start|>user",
            "assistant": "<|im_start|>assistant\n<think>\n\n</think>\n",
        },
        seps=["<|im_end|>\n"],
        role_content_sep="\n",
        role_empty_sep="\n",
        stop_str=["<|endoftext|>", "<|im_end|>"],
        stop_token_ids=[248046, 248044],
        image_prefix="<|vision_start|>",
        image_suffix="<|vision_end|>",
    )
)
