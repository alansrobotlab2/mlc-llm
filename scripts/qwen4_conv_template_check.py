"""Render conversations with MLC's qwen4_nothink template and HF's compat jinja; must match."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / ".qwen4_ref_site"))
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

from mlc_llm.conversation_template import ConvTemplateRegistry  # noqa: E402

CASES = [
    [{"role": "system", "content": "You are Alfie, a small robot."}, {"role": "user", "content": "hi"}],
    [
        {"role": "system", "content": "You are Alfie."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello!"},
        {"role": "user", "content": "how are you?\nline two"},
    ],
    # a tool round trip in Qwen4's native form: the call as assistant text, the result in a
    # `tool` turn, then the next generation prompt
    [
        {"role": "system", "content": "You are Alfie."},
        {"role": "user", "content": "what do you see?"},
        {"role": "assistant", "content": "Let me look.<tool_call>\n<function=look>\n<parameter=target>\ncup\n</parameter>\n</function>\n</tool_call>"},
        {"role": "tool", "content": '{"seen": ["cup"]}'},
    ],
    [
        {"role": "system", "content": "You are Alfie."},
        {"role": "user", "content": "what do you see?"},
        {"role": "assistant", "content": "<tool_call>\n<function=look>\n</function>\n</tool_call>"},
        {"role": "tool", "content": "a cup"},
        {"role": "assistant", "content": "A cup."},
        {"role": "user", "content": "thanks"},
    ],
]

path = Path(snapshot_download("Qwen/Qwen4-35B-A3B", local_files_only=True, allow_patterns=["tokenizer-compat/*"]))
tok = AutoTokenizer.from_pretrained(path / "tokenizer-compat")
bad = 0
for msgs in CASES:
    hf = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off")
    conv = ConvTemplateRegistry.get_conv_template("qwen4_nothink")
    conv.system_message = msgs[0]["content"]
    conv.messages = [(m["role"], m["content"]) for m in msgs[1:]] + [("assistant", None)]
    mlc = "".join(d if isinstance(d, str) else "" for d in conv.as_prompt())
    ok = hf == mlc
    bad += not ok
    print("MATCH" if ok else f"MISMATCH\n  hf : {hf!r}\n  mlc: {mlc!r}")
sys.exit(1 if bad else 0)
