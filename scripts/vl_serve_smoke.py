"""Drive a Qwen3-VL model through the serving engine with a real image.

This is the end-to-end check for B3 (mRoPE through the engine): it exercises
`compute_mrope_payload` at admission, `BuildMRoPEPositions` slicing per chunk, and
`Model::BatchPrefill(..., position_ids)` / `BatchDecode(..., mrope_deltas)`. Coherence
only — for numerical parity use `scripts/vl_teacher_forced_gate.py`.

B5 (the VL conversation template) is not written yet, so the prompt is assembled by
hand:

    [TokenData(prefix ending in <|vision_start|>), ImageData, TokenData(suffix)]

The engine expands the `ImageData` to `embed_size` slots on both the embedding and the
mRoPE side, so no literal `<|image_pad|>` tokens are needed. The `<|vision_start|>` must
be the last token of the prefix: mRoPE locates images by that marker (HF's rule), and
`compute_mrope_payload` raises if the marked count disagrees with the count admitted.
Delete this scaffolding once `qwen3_5_vl` exists as a conv template.

Examples
--------
    python scripts/vl_serve_smoke.py                    # 0.8B VL, defaults
    python scripts/vl_serve_smoke.py --repeat 2         # second run should hit the radix cache
    python scripts/vl_serve_smoke.py --text-only        # same lib, no image (text regression)
    python scripts/vl_serve_smoke.py \
        --model-dir dist/qwen3_6-35B-A3B-vl-q4f16_1 \
        --lib dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from mlc_llm.protocol.generation_config import GenerationConfig
from mlc_llm.serve import data
from mlc_llm.serve.sync_engine import SyncMLCEngine

DEFAULT_MODEL_DIR = "dist/qwen3_5-0.8B-vl-q0f16"
DEFAULT_LIB = "dist/qwen3_5-0.8B-vl-q0f16/lib_vl3.so"
DEFAULT_IMAGE = "tests/multimodal/cat.jpeg"
DEFAULT_QUERY = "What animal is in this picture? Answer in one short sentence."

# qwen3_5's own strings, with the thinking block pre-closed so the answer is the first
# thing generated and a smoke test stays short.
SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--lib", default=DEFAULT_LIB)
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument("--query", default=DEFAULT_QUERY)
    p.add_argument("--mode", default="interactive", choices=["local", "interactive", "server"])
    p.add_argument("--max-tokens", type=int, default=60)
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
    args = p.parse_args()

    config = json.loads(Path(args.model_dir, "mlc-chat-config.json").read_text())
    # `ImageData.from_url` and the preprocessor need to find the learned pos_embed grid on
    # the host; the engine stamps this key itself, but we construct ImageData directly.
    config["_model_dir"] = args.model_dir

    model_config = config.get("model_config", {})
    if model_config.get("vision_config") is None or model_config.get("mrope_section") is None:
        print(f"[vl-smoke] {args.model_dir} is not a dynamic-resolution VL build.")
        return 1

    if not args.text_only:
        # Preprocess once up front purely to report the grid, and to fail before the ~90 s
        # engine startup if the image or the pos-embed weight cannot be loaded.
        probe_image = Image.open(args.image).convert("RGB")
        probe = data.ImageData._from_pil_qwen3_vl(probe_image, config)  # noqa: SLF001
        print(
            f"[vl-smoke] {args.image} {probe_image.size[0]}x{probe_image.size[1]} -> "
            f"grid_thw={probe.grid_thw} embed_size={probe.embed_size}",
            flush=True,
        )

    engine = SyncMLCEngine(model=args.model_dir, model_lib=args.lib, mode=args.mode)
    gen_cfg = GenerationConfig(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop_token_ids=config.get("conv_template", {}).get("stop_token_ids") or [248046, 248044],
    )

    if args.text_only:
        prefix_ids = engine.tokenizer.encode(f"{SYSTEM}<|im_start|>user\n{args.query}{ASSISTANT}")
        suffix_ids = []
    else:
        prefix_ids = engine.tokenizer.encode(f"{SYSTEM}<|im_start|>user\n<|vision_start|>")
        suffix_ids = engine.tokenizer.encode(f"<|vision_end|>{args.query}{ASSISTANT}")
        print(
            f"[vl-smoke] prefix {len(prefix_ids)} ids (last={prefix_ids[-1]}, must be "
            f"vision_start={model_config['vision_start_token_id']}), suffix {len(suffix_ids)}",
            flush=True,
        )

    def build_prompt():
        if args.text_only:
            return [data.TokenData(prefix_ids)]
        # A fresh ImageData per request: the engine takes ownership of the preprocessed
        # tensors, and reusing one across requests is not something this path promises.
        image = Image.open(args.image).convert("RGB")
        img = data.ImageData._from_pil_qwen3_vl(image, config)  # noqa: SLF001
        return [data.TokenData(prefix_ids), img, data.TokenData(suffix_ids)]

    answers = []
    for run in range(args.repeat):
        texts, _ = engine.generate([build_prompt()], gen_cfg)
        answer = texts[0][0]
        answers.append(answer)
        tag = "cold" if run == 0 else f"repeat {run} (prefix cache should hit)"
        print(f"[vl-smoke] {tag}: {answer!r}", flush=True)

    if args.repeat > 1:
        agree = all(a == answers[0] for a in answers[1:])
        print(f"[vl-smoke] repeats agree: {'YES' if agree else 'NO — prefix cache diverges'}")
        return 0 if agree else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
