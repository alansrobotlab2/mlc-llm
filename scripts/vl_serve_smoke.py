"""Drive a Qwen3-VL model through the serving engine with a real image.

Two checks, both against `tests/multimodal/cat.jpeg`:

**The prompt check (B5, CPU only).** Render an OpenAI-shaped message with an
`image_url` part through the `qwen3_5_vl` conversation template and compare the
result token-for-token against the layout B3 was proven on:

    [TokenData(prefix ending in <|vision_start|>), ImageData, TokenData(suffix)]

`<|vision_start|>` must be the last token of the prefix: mRoPE locates images by that
marker (HF's rule), and `compute_mrope_payload` raises if the marked count disagrees
with the count admitted. The template emits no literal `<|image_pad|>` — the engine
expands the `ImageData` to `embed_size` slots on both the embedding and the mRoPE
side, so writing them would double-count.

**The serving check (B3).** Send that message as an ordinary chat completion through
`MLCEngine` and confirm a coherent answer. Coherence only — for numerical parity use
`scripts/vl_teacher_forced_gate.py`.

Examples
--------
    python scripts/vl_serve_smoke.py                    # 0.8B VL, defaults
    python scripts/vl_serve_smoke.py --prompt-only      # the B5 check alone, no GPU
    python scripts/vl_serve_smoke.py --repeat 2         # second run should hit the radix cache
    python scripts/vl_serve_smoke.py --text-only        # same lib, no image (text regression)
    python scripts/vl_serve_smoke.py \
        --model-dir dist/qwen3_6-35B-A3B-vl-q4f16_1 \
        --lib dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from PIL import Image

from mlc_llm.conversation_template import ConvTemplateRegistry
from mlc_llm.protocol.conversation_protocol import Conversation
from mlc_llm.serve import data, engine_utils
from mlc_llm.tokenizers import Tokenizer

DEFAULT_MODEL_DIR = "dist/qwen3_5-0.8B-vl-q0f16"
DEFAULT_LIB = "dist/qwen3_5-0.8B-vl-q0f16/lib_vl4.so"
DEFAULT_IMAGE = "tests/multimodal/cat.jpeg"
DEFAULT_QUERY = "What animal is in this picture? Answer in one short sentence."

# qwen3_5's own strings, written out rather than rebuilt from the template so the
# comparison is against a fixed target instead of against itself. Only the vision
# markers are what B5 changed; the assistant prefix is picked to match whichever of the
# two qwen3_5 variants the model ships, so it cancels out of the comparison.
SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
ASSISTANT_THINK = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
ASSISTANT_NOTHINK = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _load_config(model_dir: str) -> dict:
    config = json.loads(Path(model_dir, "mlc-chat-config.json").read_text())
    # `ImageData.from_url` and the preprocessor need to find the learned pos_embed grid
    # on the host. The engine stamps this key itself; the prompt check builds its
    # ImageData outside the engine, so it has to stamp it too.
    config["_model_dir"] = model_dir
    return config


def _data_uri(path: str) -> str:
    encoded = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _messages(image: str | None, query: str) -> list[dict]:
    content: list[dict] = []
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": _data_uri(image)}})
    content.append({"type": "text", "text": query})
    return [{"role": "user", "content": content}]


def _conversation(config: dict, nothink: bool) -> Conversation:
    """The template a request is rendered through — the shipped one by default."""
    if nothink:
        return ConvTemplateRegistry.get_conv_template("qwen3_5_vl_nothink").model_copy(deep=True)
    return Conversation.from_json_dict(config["conv_template"]).model_copy(deep=True)


def _render_via_template(
    config: dict, conversation: Conversation, messages: list[dict], ftokenize
) -> list:
    """What an ordinary client's request turns into, through the template."""
    conversation = conversation.model_copy(deep=True)
    for message in messages:
        conversation.messages.append((message["role"], message["content"]))
    conversation.messages.append(("assistant", None))
    return engine_utils.process_prompts(conversation.as_prompt(config), ftokenize)


def _reference_layout(
    config: dict, conversation: Conversation, image: str | None, query: str, ftokenize
) -> list:
    """The hand-assembled layout B3 was proven on, before any template existed."""
    thinking = "</think>" not in conversation.roles["assistant"]
    assistant = ASSISTANT_THINK if thinking else ASSISTANT_NOTHINK
    if image is None:
        return [ftokenize(f"{SYSTEM}<|im_start|>user\n{query}{assistant}")]
    pil_image = Image.open(image).convert("RGB")
    return [
        ftokenize(f"{SYSTEM}<|im_start|>user\n<|vision_start|>"),
        data.ImageData._from_pil_qwen3_vl(pil_image, config),  # noqa: SLF001
        ftokenize(f"<|vision_end|>{query}{assistant}"),
    ]


def _describe(part) -> str:
    if isinstance(part, data.ImageData):
        return f"ImageData(embed_size={part.embed_size}, grid_thw={part.grid_thw})"
    return f"{len(part)} token ids"


def check_prompt(config: dict, conversation: Conversation, args, ftokenize) -> bool:
    """B5: the template must reproduce the reference layout exactly."""
    image = None if args.text_only else args.image
    rendered = _render_via_template(config, conversation, _messages(image, args.query), ftokenize)
    reference = _reference_layout(config, conversation, image, args.query, ftokenize)

    print("[vl-smoke] template :", " | ".join(_describe(p) for p in rendered), flush=True)
    print("[vl-smoke] reference:", " | ".join(_describe(p) for p in reference), flush=True)

    if len(rendered) != len(reference):
        print(f"[vl-smoke] PROMPT FAIL: {len(rendered)} segments vs {len(reference)}")
        return False
    for i, (got, want) in enumerate(zip(rendered, reference)):
        if isinstance(want, data.ImageData):
            if not isinstance(got, data.ImageData):
                print(f"[vl-smoke] PROMPT FAIL: segment {i} is not an image")
                return False
            if got.embed_size != want.embed_size or got.grid_thw != want.grid_thw:
                print(
                    f"[vl-smoke] PROMPT FAIL: segment {i} image differs — "
                    f"{_describe(got)} vs {_describe(want)}"
                )
                return False
            continue
        if list(got) != list(want):
            print(f"[vl-smoke] PROMPT FAIL: segment {i} token ids differ")
            print(f"           template : {list(got)}")
            print(f"           reference: {list(want)}")
            return False

    if not args.text_only:
        vision_start = int(config["model_config"]["vision_start_token_id"])
        if rendered[0][-1] != vision_start:
            print(
                f"[vl-smoke] PROMPT FAIL: prefix ends with {rendered[0][-1]}, not "
                f"vision_start={vision_start}; mRoPE would lay the image out as text"
            )
            return False

    print("[vl-smoke] prompt: template matches the hand-assembled reference ✓", flush=True)
    return True


def serve(conversation: Conversation, args) -> bool:
    """B3: the same request, answered through the engine."""
    from mlc_llm.serve import MLCEngine

    engine = MLCEngine(model=args.model_dir, model_lib=args.lib, mode=args.mode)
    # The engine loads the shipped template; `--nothink` swaps in the other one so a
    # smoke run can show a one-line answer instead of 400 tokens of reasoning.
    engine.conv_template = conversation
    messages = _messages(None if args.text_only else args.image, args.query)

    answers = []
    try:
        for run in range(args.repeat):
            response = engine.chat.completions.create(
                messages=messages,
                model=args.model_dir,
                temperature=0.0,
                max_tokens=args.max_tokens,
                stream=False,
            )
            answer = response.choices[0].message.content
            answers.append(answer)
            tag = "cold" if run == 0 else f"repeat {run} (prefix cache should hit)"
            print(f"[vl-smoke] {tag}: {answer!r}", flush=True)
    finally:
        engine.terminate()

    if args.repeat > 1:
        agree = all(a == answers[0] for a in answers[1:])
        print(f"[vl-smoke] repeats agree: {'YES' if agree else 'NO — prefix cache diverges'}")
        return agree
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--lib", default=DEFAULT_LIB)
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--query", default=DEFAULT_QUERY)
    p.add_argument("--mode", default="interactive", choices=["local", "interactive", "server"])
    # `qwen3_5_vl` opens a <think> block, so a budget that would have been ample for the
    # hand-assembled nothink prompt stops mid-reasoning and shows no answer at all.
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Ask the same question N times. Runs after the first hit the prefix cache, "
        "which is what exercises `num_prefix_cached_tokens` in the mRoPE offset.",
    )
    p.add_argument(
        "--text-only",
        action="store_true",
        help="Skip the image. A VL lib must still serve a plain text prompt unchanged.",
    )
    p.add_argument(
        "--prompt-only",
        action="store_true",
        help="Run the template check and stop. No GPU, no ~90 s engine startup.",
    )
    p.add_argument(
        "--nothink",
        action="store_true",
        help="Render through `qwen3_5_vl_nothink` instead of the shipped template, so the "
        "answer is the first thing generated. Also exercises the second template.",
    )
    args = p.parse_args()

    config = _load_config(args.model_dir)
    model_config = config.get("model_config", {})
    if model_config.get("vision_config") is None or model_config.get("mrope_section") is None:
        print(f"[vl-smoke] {args.model_dir} is not a dynamic-resolution VL build.")
        return 1
    if config["conv_template"].get("image_prefix") != "<|vision_start|>":
        print(
            f"[vl-smoke] {args.model_dir} ships conv_template "
            f"{config['conv_template'].get('name')!r}, which does not bracket images. "
            "Regenerate it with `--conv-template qwen3_5_vl`."
        )
        return 1

    conversation = _conversation(config, args.nothink)
    print(f"[vl-smoke] conv_template: {conversation.name}", flush=True)

    tokenizer = Tokenizer(args.model_dir)
    if not check_prompt(config, conversation, args, tokenizer.encode):
        return 1
    if args.prompt_only:
        return 0
    return 0 if serve(conversation, args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
