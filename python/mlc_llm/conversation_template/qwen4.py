"""Qwen4 conversation templates.

qwen4_nothink: `reasoning_effort="off"` as rendered by the release's
`tokenizer-compat/chat_template.jinja`. Differences from qwen3_5_nothink that matter:
  - a fixed `Reasoning effort is set to off.` system block always comes first; the user's
    system prompt follows as a *second* system block;
  - the assistant prefix is `<think></think>` with no newlines (Qwen3.5: `<think>\\n\\n</think>\\n\\n`);
  - tool results end with `\\n<|im_end|>`.
Checked byte-for-byte against the jinja by scripts/qwen4_conv_template_check.py. One known gap:
the jinja omits the second system block when no system prompt is given; this template always
emits it (empty when system_message is "").
"""

from mlc_llm.protocol.conversation_protocol import Conversation, MessagePlaceholders

from .registry import ConvTemplateRegistry

ConvTemplateRegistry.register_conv_template(
    Conversation(
        name="qwen4_nothink",
        system_template=(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>system\n{MessagePlaceholders.SYSTEM.value}<|im_end|>\n"
        ),
        system_message="You are a helpful assistant.",
        roles={
            "user": "<|im_start|>user",
            "assistant": "<|im_start|>assistant\n<think></think>",
            "tool": "<|im_start|>tool",
        },
        role_templates={
            "user": f"\n{MessagePlaceholders.USER.value}",
            "assistant": f"{MessagePlaceholders.ASSISTANT.value}",
            "tool": f"\n{MessagePlaceholders.TOOL.value}\n",
        },
        seps=["<|im_end|>\n"],
        role_content_sep="",
        role_empty_sep="",
        stop_str=["<|endoftext|>", "<|im_end|>"],
        stop_token_ids=[248046, 248044],
    )
)
