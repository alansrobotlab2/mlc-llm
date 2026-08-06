"""Gate 6, numerical half — the teacher-forced VL comparison, through the *engine*.

`scripts/vl_teacher_forced_gate.py` drives the compiled VM directly: it builds the
prompt embedding itself, scatters the image embeds at the pad positions, and hands the
model **HF's cached** `rope_position_ids`. That proves the model. It cannot prove the
engine, which computes its own positions at admission, slices them per chunk, and
carries a delta into decode. Nothing in `vl_serve_smoke.py` catches a constant offset
there either — the answer still reads fine.

Two gates, both against `reference_outputs_vl5.pt`:

  A. **Positions.** `compute_mrope_payload` on the engine-shaped prompt
     (`[TokenData, ImageData, TokenData]`) must equal HF's cached `rope_position_ids`
     and `rope_deltas` **exactly**. CPU only, instant, and it is the check that a
     coherent-looking answer cannot give you.

  B. **Teacher-forced agreement.** One request per position, prompt extended by the
     *reference's* token each time, `max_tokens=1`. Every position stays conditioned
     identically on both sides, so every one of them counts — unlike free-running
     decode, where after the first flip nothing downstream is comparable (that is
     what reads 103/250 on an implementation that is exact). Requests within a prompt
     extend each other by one token, so the radix cache carries all but the first.

Disagreements are margin-scored against the reference's own top1-top2 margin at the
same position, exactly as the VM gate does: at tau=2.0 nats the reference preferred
its token ~7.4x over the runner-up, so a flip there is a defect rather than a coin toss.

    python scripts/vl_engine_parity_gate.py                    # 0.8B VL, defaults
    python scripts/vl_engine_parity_gate.py --positions-only   # gate A alone, no GPU
    python scripts/vl_engine_parity_gate.py --prefix-cache disable   # B4 is not this gate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tvm
from PIL import Image

from mlc_llm.protocol.generation_config import GenerationConfig
from mlc_llm.serve import data
from mlc_llm.serve.config import EngineConfig
from mlc_llm.serve.engine_base import compute_mrope_payload

DEFAULT_MODEL_DIR = "dist/qwen3_5-0.8B-vl-q0f16"
DEFAULT_LIB = "dist/qwen3_5-0.8B-vl-q0f16/lib_vl4.so"
DEFAULT_CACHE = "reference_outputs_vl5.pt"
TAU = 2.0


def _split_prompt(input_ids: np.ndarray, image_token_id: int, vision_start_token_id: int):
    """Split HF's flat `input_ids` into the engine's `[prefix, image, suffix]` shape.

    HF writes the image as a literal run of `<|image_pad|>`; the engine carries an
    `ImageData` that it expands to the same number of slots. The run must be contiguous
    and immediately preceded by `<|vision_start|>` — that is the token mRoPE locates
    images by, and `compute_mrope_payload` refuses a prompt where it is missing.
    """
    pad = np.flatnonzero(input_ids == image_token_id)
    if pad.size == 0:
        raise ValueError("the cached prompt has no image pad tokens")
    if not np.all(np.diff(pad) == 1):
        raise ValueError("the image pad run is not contiguous; this gate assumes one image")
    if input_ids[pad[0] - 1] != vision_start_token_id:
        raise ValueError(
            f"the pad run is preceded by {input_ids[pad[0] - 1]}, not "
            f"vision_start={vision_start_token_id}"
        )
    return input_ids[: pad[0]].tolist(), input_ids[pad[-1] + 1 :].tolist(), int(pad.size)


def _make_image(cache, config: dict, model_dir: str):
    """Preprocess the fixture once; the tensors are rebuilt per request, the math is not."""
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import (
        QWEN3_VL_MAX_PIXELS,
        QWEN3_VL_MIN_PIXELS,
        preprocess_image,
    )
    from mlc_llm.serve.data import _load_qwen3_vl_pos_embed

    vc = config["model_config"]["vision_config"]
    rgb = np.asarray(Image.open(cache["image_path"]).convert("RGB"), dtype=np.uint8)
    pre = preprocess_image(
        rgb,
        pos_embed_weight=_load_qwen3_vl_pos_embed({"_model_dir": model_dir}),
        patch_size=int(vc["patch_size"]),
        temporal_patch_size=int(vc["temporal_patch_size"]),
        spatial_merge_size=int(vc["spatial_merge_size"]),
        vision_hidden_size=int(vc["hidden_size"]),
        vision_num_heads=int(vc["num_heads"]),
        num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
        min_pixels=int(vc.get("min_pixels", QWEN3_VL_MIN_PIXELS)),
        max_pixels=int(vc.get("max_pixels", QWEN3_VL_MAX_PIXELS)),
    )
    embed_size = pre.num_image_tokens(int(vc["spatial_merge_size"]))

    def build() -> data.ImageData:
        return data.ImageData(
            tvm.runtime.tensor(pre.pixel_values),
            embed_size,
            aux=(
                tvm.runtime.tensor(pre.pos_embeds),
                tvm.runtime.tensor(pre.rotary_cos),
                tvm.runtime.tensor(pre.rotary_sin),
            ),
            grid_thw=pre.image_grid_thw,
        )

    return build, embed_size, pre.image_grid_thw


def check_positions(cache, config: dict, build_image, ftokenize) -> bool:
    """Gate A: the engine's own mRoPE payload vs HF's, exactly."""
    model_config = config["model_config"]
    image_token_id = int(model_config["image_token_id"])
    vision_start = int(model_config["vision_start_token_id"])

    print("\n[gate A] engine-computed mRoPE positions vs HF's cached reference")
    print(f"{'prompt':>7}{'len':>7}{'positions':>12}{'delta':>10}{'ref delta':>11}")
    ok = True
    for i, p in enumerate(cache["prompts"]):
        ids = np.asarray(p["input_ids"][0])
        prefix, suffix, n_pad = _split_prompt(ids, image_token_id, vision_start)
        image = build_image()
        if image.embed_size != n_pad:
            print(
                f"[gate A] FAIL prompt {i + 1}: the tower resolves {image.embed_size} slots "
                f"but the reference prompt has {n_pad} pad tokens"
            )
            ok = False
            continue

        prompt = [data.TokenData(prefix), image, data.TokenData(suffix)]
        positions, delta = compute_mrope_payload(prompt, config, ftokenize)
        ours = np.asarray(positions.numpy(), dtype=np.int64)
        ref = np.asarray(p["rope_position_ids"], dtype=np.int64).reshape(3, -1)
        ref_delta = int(np.asarray(p["rope_deltas"]).reshape(-1)[0])

        same_pos = ours.shape == ref.shape and bool(np.array_equal(ours, ref))
        same_delta = int(delta) == ref_delta
        ok &= same_pos and same_delta
        print(
            f"{i + 1:>7}{len(ids):>7}"
            f"{('MATCH' if same_pos else 'DIFFER'):>12}{int(delta):>10}{ref_delta:>11}"
        )
        if not same_pos:
            if ours.shape != ref.shape:
                print(f"         shape {ours.shape} vs {ref.shape}")
            else:
                bad = np.flatnonzero((ours != ref).any(axis=0))
                print(
                    f"         {bad.size} position(s) differ, first at {bad[0]}: "
                    f"ours={ours[:, bad[0]].tolist()} ref={ref[:, bad[0]].tolist()}"
                )
    print(f"[gate A] {'PASS' if ok else 'FAIL'}")
    return ok


class _Collector:
    """Raw `delta_token_ids` off the stream callback — `generate()` only returns text."""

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


def _next_token(engine, prompt, request_id: str) -> int | None:
    collector = _Collector()
    engine._ffi["set_request_stream_callback"](collector)  # noqa: SLF001
    gen_cfg = GenerationConfig(
        temperature=0.0,
        max_tokens=1,
        # A reference token that happens to be a stop token must still be emitted and
        # compared, not swallowed by the engine's stop handling.
        stop_strs=[],
        stop_token_ids=[],
    )
    engine.add_request(
        engine.create_request(request_id=request_id, inputs=prompt, generation_config=gen_cfg)
    )
    while not collector.finished:
        engine.step()
    return collector.tokens[0] if collector.tokens else None


def check_teacher_forced(engine, cache, config: dict, build_image, args) -> bool:
    """Gate B: every reference position, re-scored through the engine."""
    model_config = config["model_config"]
    image_token_id = int(model_config["image_token_id"])
    vision_start = int(model_config["vision_start_token_id"])

    print("\n[gate B] teacher-forced agreement through the engine")
    print(f"{'prompt':>7}{'steps':>8}{'agree':>10}{'seconds':>10}")
    totals = [0, 0]
    disagree = []
    request_id = 0
    for i, p in enumerate(cache["prompts"]):
        ids = np.asarray(p["input_ids"][0])
        prefix, suffix, _ = _split_prompt(ids, image_token_id, vision_start)
        ref_toks = list(p["generated_token_ids"])
        ref_margins = list(p.get("margins", []))
        if args.max_steps:
            ref_toks = ref_toks[: args.max_steps]

        agree = 0
        started = time.time()
        for step, want in enumerate(ref_toks):
            prompt = [
                data.TokenData(prefix),
                build_image(),
                # Teacher forcing: the *reference's* tokens, never our own.
                data.TokenData(suffix + ref_toks[:step]),
            ]
            got = _next_token(engine, prompt, str(request_id))
            request_id += 1
            if got == want:
                agree += 1
            else:
                margin = ref_margins[step] if step < len(ref_margins) else float("nan")
                disagree.append((i + 1, step, margin, got, want))
        elapsed = time.time() - started
        # Flushed: redirected stdout is block-buffered, and a run this long is worth
        # being able to watch.
        print(
            f"{i + 1:>7}{len(ref_toks):>8}{f'{agree}/{len(ref_toks)}':>10}{elapsed:>10.1f}",
            flush=True,
        )
        totals[0] += agree
        totals[1] += len(ref_toks)

    pct = 100 * totals[0] / totals[1] if totals[1] else 0.0
    print(f"\nTEACHER-FORCED AGREEMENT (engine): {totals[0]}/{totals[1]}  ({pct:.1f}%)")

    wide = [d for d in disagree if not np.isnan(d[2]) and d[2] >= TAU]
    near = [d for d in disagree if not np.isnan(d[2]) and d[2] < TAU]
    print(
        f"\n{len(disagree)} disagreement(s): {len(near)} near-tie (< {TAU} nats), "
        f"{len(wide)} wide-margin (>= {TAU})"
    )
    for pi, st, m, got, want in sorted(
        disagree, key=lambda d: -d[2] if not np.isnan(d[2]) else 0
    ):
        tag = "WIDE" if (not np.isnan(m) and m >= TAU) else "near-tie"
        print(f"    prompt {pi} step {st:>2}: ours={got} ref={want} margin {m:6.3f} nats [{tag}]")
    print(f"\n[gate B] {'PASS' if not wide else 'FAIL'}: {len(wide)} wide-margin at tau={TAU}")
    return not wide


def check_free_running(engine, cache, config: dict, build_image, args) -> None:
    """Diagnostic, not a gate: the same prompts decoded free-running.

    Gate B teacher-forces by *extending the prompt*, so every position it scores goes
    through `batch_prefill`. The VM gate prefills once and then `batch_decode`s. Those
    are different kernels with different fp16 reduction orders, so a position where the
    reference is within a fifth of a nat of indifferent can land either way — which is
    the shape of the two flips gate B reports.

    Free-running routes every step but the first through decode. If it reproduces the
    reference at exactly the positions gate B flipped, the flips are the prefill path's
    rounding rather than anything the engine got wrong. Read the prefix length, not the
    total: after the first genuine divergence nothing downstream is comparable.
    """
    model_config = config["model_config"]
    image_token_id = int(model_config["image_token_id"])
    vision_start = int(model_config["vision_start_token_id"])

    print("\n[diag] free-running (decode path), reference trajectory as the target")
    print(f"{'prompt':>7}{'steps':>8}{'matching prefix':>17}{'total':>8}")
    for i, p in enumerate(cache["prompts"]):
        ids = np.asarray(p["input_ids"][0])
        prefix, suffix, _ = _split_prompt(ids, image_token_id, vision_start)
        ref_toks = list(p["generated_token_ids"])

        collector = _Collector()
        engine._ffi["set_request_stream_callback"](collector)  # noqa: SLF001
        engine.add_request(
            engine.create_request(
                request_id=f"free{i}",
                inputs=[data.TokenData(prefix), build_image(), data.TokenData(suffix)],
                generation_config=GenerationConfig(
                    temperature=0.0, max_tokens=len(ref_toks), stop_strs=[], stop_token_ids=[]
                ),
            )
        )
        while not collector.finished:
            engine.step()

        got = collector.tokens
        run = 0
        while run < min(len(got), len(ref_toks)) and got[run] == ref_toks[run]:
            run += 1
        total = sum(1 for a, b in zip(got, ref_toks) if a == b)
        print(f"{i + 1:>7}{len(ref_toks):>8}{f'{run}/{len(ref_toks)}':>17}{total:>8}", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--lib", default=DEFAULT_LIB)
    p.add_argument("--cache", default=DEFAULT_CACHE)
    # This gate issues one request at a time, so batch capacity buys nothing — and on
    # unified memory "server" sizes the KV cache off total RAM and OOMs at cudaMalloc.
    p.add_argument("--mode", default="interactive", choices=["local", "interactive", "server"])
    p.add_argument(
        "--prefix-cache",
        default="radix",
        choices=["radix", "disable"],
        help="radix is the default and what makes this affordable; `disable` re-prefills "
        "every step, which is slower but independent of B4.",
    )
    p.add_argument("--positions-only", action="store_true", help="Gate A alone. No GPU.")
    p.add_argument(
        "--free-running",
        action="store_true",
        help="Also decode each prompt free-running. Diagnostic for whether a gate B flip "
        "is the prefill path's fp16 rounding rather than a defect — see check_free_running.",
    )
    p.add_argument("--max-steps", type=int, default=0, help="Cap steps per prompt (0 = all).")
    args = p.parse_args()

    config = json.loads(Path(args.model_dir, "mlc-chat-config.json").read_text())
    config["_model_dir"] = args.model_dir
    model_config = config.get("model_config", {})
    if model_config.get("vision_config") is None or model_config.get("mrope_section") is None:
        print(f"[gate] {args.model_dir} is not a dynamic-resolution VL build.")
        return 1

    cache = torch.load(args.cache, weights_only=False)
    print(f"[gate] model={args.model_dir}\n[gate] cache={args.cache} ({cache['n_prompts']} prompts)")

    build_image, embed_size, grid_thw = _make_image(cache, config, args.model_dir)
    print(f"[gate] image={cache['image_path']} grid_thw={grid_thw} embed_size={embed_size}")

    # `create_request` needs a tokenizer only for TextData, and this gate feeds TokenData.
    def _ftokenize(text):
        raise AssertionError(f"unexpected TextData in the gate's prompt: {text!r}")

    if not check_positions(cache, config, build_image, _ftokenize):
        return 1
    if args.positions_only:
        return 0

    from mlc_llm.serve.sync_engine import SyncMLCEngine

    print("\n[gate] starting the engine (~90 s on the 0.8B before the first log line)…", flush=True)
    engine = SyncMLCEngine(
        model=args.model_dir,
        model_lib=args.lib,
        mode=args.mode,
        engine_config=EngineConfig(prefix_cache_mode=args.prefix_cache),
    )
    passed = check_teacher_forced(engine, cache, config, build_image, args)
    if args.free_running:
        check_free_running(engine, cache, config, build_image, args)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
