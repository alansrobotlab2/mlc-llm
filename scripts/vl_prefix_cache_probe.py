"""B4 — what the radix prefix cache actually does with a multimodal request.

phase10's R-1/R-2 expected the failure to be *reuse across differing mRoPE deltas*:
two sequences share a literal token prefix, a preceding image gave them different
deltas, and radix hands the second one the first one's positions. The image span is
written as a run of identical `<|image_pad|>` ids, so on token equality alone two
different images of the same resolution look like the same prefix — which would be
worse than wrong positions, it would be the wrong picture.

**The instrument.** `RequestMetrics::prefill_tokens` counts only `TokenData` inputs
(`action_commons.cc` skips anything that is not a `TokenDataNode`), and it is counted
*after* the matched prefix has been popped. So for a text prompt it is
`len(prompt) - cached`, but for a VL prompt it is only the text parts — 15 prefix +
18 suffix here, never the 630 image slots, hit or miss. **A hit therefore shows up as
`prefill_tokens` dropping between two identical requests, and nothing else does.**
Absolute values mean nothing; `prompt_tokens - prefill_tokens` on a multimodal request
is the image size, not a cache hit.

**Why `max_tokens=1` for the mechanism probes.** `PrefixCacheImpl::InsertSequence`
only reuses a recycling sequence when `matched_offset > 0.9 * recycled_length`, so a
request that generated many tokens leaves behind a sequence too long to qualify and
the probe reads as a miss for a reason that has nothing to do with images. One token
keeps the recycled sequence the same length as the prompt.

Probes:

  1. **text ×3** — the positive control. If this shows no reuse, nothing below means
     anything and the probe says so rather than concluding.
  2. **image ×3, identical** — does a multimodal request reuse anything at all?
  3. **two different images, same literal prefix and query** — the adversarial case.
     Both fixtures are resized to the same resolution so they occupy the *same* number
     of pad tokens: the token sequences are then identical up to the suffix, which is
     the strongest possible collision. The answers must still differ.
  4. **text behind the images** — a text request must not inherit an image's pages.

    python scripts/vl_prefix_cache_probe.py
    python scripts/vl_prefix_cache_probe.py --prefix-cache disable   # everything must miss
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from mlc_llm.protocol.generation_config import GenerationConfig
from mlc_llm.serve import data
from mlc_llm.serve.config import EngineConfig

DEFAULT_MODEL_DIR = "dist/qwen3_5-0.8B-vl-q0f16"
DEFAULT_LIB = "dist/qwen3_5-0.8B-vl-q0f16/lib_vl4.so"
IMAGE_A = "tests/multimodal/cat.jpeg"
IMAGE_B = "tests/multimodal/fixture_448.png"
QUERY = "Describe this picture in one short sentence."

SYSTEM = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class _Collector:
    def __init__(self):
        self.tokens: list[int] = []
        self.finished = False

    def __call__(self, delta_outputs):
        for delta_output in delta_outputs:
            _request_id, stream_outputs = delta_output.unpack()
            for stream_output in stream_outputs:
                self.tokens.extend(stream_output.delta_token_ids)
                if stream_output.finish_reason is not None:
                    self.finished = True


def _run(engine, prompt, request_id: str, max_tokens: int):
    """Return (text, prompt_tokens, prefill_tokens, seconds)."""
    collector = _Collector()
    engine._ffi["set_request_stream_callback"](collector)  # noqa: SLF001
    started = time.time()
    engine.add_request(
        engine.create_request(
            request_id=request_id,
            inputs=prompt,
            generation_config=GenerationConfig(
                temperature=0.0, max_tokens=max_tokens, stop_strs=[], stop_token_ids=[]
            ),
        )
    )
    while not collector.finished:
        engine.step()
    elapsed = time.time() - started
    last = engine.metrics()["last_finished_request"]
    return (
        engine.tokenizer.decode(collector.tokens),
        int(last["prompt_tokens"]),
        int(last["prefill_tokens"]),
        elapsed,
    )


def _sweep(engine, label, prompt_fn, rid, repeats=3, max_tokens=1):
    """Issue the same prompt `repeats` times; report whether prefill_tokens drops."""
    prefilled = []
    for run in range(repeats):
        _, pt, ft, el = _run(engine, prompt_fn(), next(rid), max_tokens)
        prefilled.append(ft)
        tag = "cold" if run == 0 else f"run {run + 1}"
        print(f"  {label:<20} {tag:<8} prompt={pt:>5}  prefill_tokens={ft:>5}  {el:>5.2f}s")
    reused = prefilled[0] - min(prefilled[1:]) if repeats > 1 else 0
    print(f"  {label:<20} -> prefill_tokens dropped by {reused} on repeat")
    return reused


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--lib", default=DEFAULT_LIB)
    p.add_argument("--image-a", default=IMAGE_A)
    p.add_argument("--image-b", default=IMAGE_B)
    p.add_argument("--query", default=QUERY)
    p.add_argument("--mode", default="interactive", choices=["local", "interactive", "server"])
    p.add_argument("--max-tokens", type=int, default=24, help="For the answer probes only.")
    p.add_argument("--prefix-cache", default="radix", choices=["radix", "disable"])
    args = p.parse_args()

    config = json.loads(Path(args.model_dir, "mlc-chat-config.json").read_text())
    config["_model_dir"] = args.model_dir
    model_config = config.get("model_config", {})
    if model_config.get("vision_config") is None or model_config.get("mrope_section") is None:
        print(f"[probe] {args.model_dir} is not a dynamic-resolution VL build.")
        return 1

    # Same resolution for both fixtures, so both resolve to the same patch grid and the
    # same number of pad tokens. That is the collision the radix key would have to
    # survive: identical token ids over the whole image span, different pixels.
    size = Image.open(args.image_a).size
    pil_a = Image.open(args.image_a).convert("RGB")
    pil_b = Image.open(args.image_b).convert("RGB").resize(size, Image.BICUBIC)

    def image(which):
        return data.ImageData._from_pil_qwen3_vl(  # noqa: SLF001
            pil_a if which == "a" else pil_b, config
        )

    probe_a, probe_b = image("a"), image("b")
    print(
        f"[probe] {args.image_a} and {args.image_b} both at {size[0]}x{size[1]} -> "
        f"grid {probe_a.grid_thw} / {probe_b.grid_thw}, "
        f"embed_size {probe_a.embed_size} / {probe_b.embed_size}"
    )
    if probe_a.embed_size != probe_b.embed_size:
        print("[probe] the two images do not occupy the same number of slots; probe 3 is weaker.")
    if np.array_equal(probe_a.image.numpy(), probe_b.image.numpy()):
        print("[probe] the two images preprocess identically; probe 3 would mean nothing.")
        return 1

    from mlc_llm.serve.sync_engine import SyncMLCEngine

    print("\n[probe] starting the engine (~90 s)…", flush=True)
    engine = SyncMLCEngine(
        model=args.model_dir,
        model_lib=args.lib,
        mode=args.mode,
        engine_config=EngineConfig(prefix_cache_mode=args.prefix_cache),
    )
    encode = engine.tokenizer.encode
    image_prefix = encode(f"{SYSTEM}<|im_start|>user\n<|vision_start|>")
    image_suffix = encode(f"<|vision_end|>{args.query}{ASSISTANT}")
    text_ids = encode(f"{SYSTEM}<|im_start|>user\n{args.query}{ASSISTANT}")

    def image_prompt(which):
        return [data.TokenData(image_prefix), image(which), data.TokenData(image_suffix)]

    rid = iter(str(i) for i in range(1000))
    print(f"\n[probe] prefix_cache_mode={args.prefix_cache} mode={args.mode}")
    print(f"[probe] a VL prompt is {len(image_prefix)} + {probe_a.embed_size} image + "
          f"{len(image_suffix)} tokens; only the {len(image_prefix) + len(image_suffix)} text "
          "ones are ever counted in prefill_tokens")

    print("\n1. positive control — the same text three times (max_tokens=1)")
    text_reused = _sweep(engine, "text", lambda: [data.TokenData(text_ids)], rid)

    print("\n2. the same image three times (max_tokens=1)")
    image_reused = _sweep(engine, "image A", lambda: image_prompt("a"), rid)

    print(f"\n3. adversarial — a different image behind the identical token prefix "
          f"(max_tokens={args.max_tokens})")
    answer_a, pt_a, ft_a, el_a = _run(engine, image_prompt("a"), next(rid), args.max_tokens)
    print(f"  image A   prompt={pt_a} prefill_tokens={ft_a} {el_a:.2f}s\n      -> {answer_a.strip()[:110]!r}")
    answer_b, pt_b, ft_b, el_b = _run(engine, image_prompt("b"), next(rid), args.max_tokens)
    print(f"  image B   prompt={pt_b} prefill_tokens={ft_b} {el_b:.2f}s\n      -> {answer_b.strip()[:110]!r}")

    print("\n4. a text request behind the image requests")
    _sweep(engine, "text again", lambda: [data.TokenData(text_ids)], rid, repeats=1)

    print("\n[probe] === findings ===")
    ok = True
    if args.prefix_cache == "radix":
        if text_reused > 0:
            print(f"  control OK: a repeated text prompt reused {text_reused} tokens")
            if image_reused > 0:
                print(
                    f"  ⚠ a repeated image request also reused {image_reused} text tokens — the "
                    "image span is inside the radix key, so R-1/R-2's delta-keying is LIVE"
                )
            else:
                print(
                    "  a repeated image request reused 0 tokens. Multimodal requests never enter "
                    "the radix tree: GetConcatPrefillInputData returns {} for any input that is "
                    "not TokenData, and MatchPrefixCache bails on an empty token vector. Reuse "
                    "across differing mRoPE deltas therefore cannot occur."
                )
        else:
            print("  ⚠ the control reused nothing — this probe cannot conclude anything")
            ok = False
    else:
        if text_reused or image_reused:
            print("  ⚠ reuse happened with the cache disabled; the probe itself is wrong")
            ok = False
        else:
            print("  nothing reused, as expected with the cache disabled")

    differ = answer_a.strip() != answer_b.strip()
    print(f"  image A and image B answers differ: {'YES' if differ else 'NO — CONTAMINATED'}")
    ok &= differ
    print(f"\n[probe] {'PASS' if ok else 'INCONCLUSIVE/FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
