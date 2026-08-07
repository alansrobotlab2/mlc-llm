"""Does a video actually run end to end — through the tower and the LM?

Every video result before this one was host-side: positions against HF's `get_rope_index`,
pixels against HF's `Qwen3VLVideoProcessor`, the rendered prompt against both. All of it
correct, none of it having put a clip through the model.

Four checks, cheapest first.

**1. Static-clip equivalence (CPU, exact).** A 2-frame clip of the *same* frame twice must
produce bit-identical `pixel_values` to `preprocess_image` on that image. It is not a
tautology — the two paths have different resize rules and different pixel budgets, and
they only coincide because the fixture lands in the no-rescale branch of both (asserted,
not assumed: the grids are compared first and the check is skipped loudly if they differ).
Any error in temporal padding, patch layout, or block splitting breaks it.

**2. Positions on the rendered prompt (CPU).** The `video_url` message, rendered through
the real template and flattened, must give HF's `get_rope_index` output exactly.

**3. A moving clip through the engine (GPU).** A pan across the fixture, so frames
genuinely differ. Confirms the tower and LM accept N vision blocks in one prompt and that
an answer comes back.

**4. Static clip vs the image, side by side (GPU).** The vision embeds are identical by
check 1, so the answers should describe the same thing. Not byte-equality — the video
prompt carries timestamp text the image prompt does not — so this is read, not asserted.

    python scripts/vl_video_gate.py --prompt-only     # checks 1-2, no GPU, seconds
    python scripts/vl_video_gate.py                   # all four, ~3 min on the 0.8B
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import types
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_MODEL_DIR = "dist/qwen3_5-0.8B-vl-q0f16"
DEFAULT_LIB = "dist/qwen3_5-0.8B-vl-q0f16/lib_vl5.so"
DEFAULT_IMAGE = "tests/multimodal/cat.jpeg"
DEFAULT_QUERY = "Describe what happens in this video in one short sentence."


def _load_config(model_dir: str) -> dict:
    config = json.loads(Path(model_dir, "mlc-chat-config.json").read_text())
    config["_model_dir"] = model_dir
    return config


def _gif_uri(frames: list[Image.Image], duration_ms: int) -> str:
    buf = io.BytesIO()
    frames[0].save(
        buf, format="GIF", save_all=True, append_images=frames[1:],
        duration=duration_ms, loop=0,
    )
    return "data:video/gif;base64," + base64.b64encode(buf.getvalue()).decode()


def _mp4_uri(frames: list[Image.Image], duration_ms: int) -> str:
    """The same clip as a real container, so the run goes through PyAV.

    The rate is `duration_ms`'s reciprocal, which is what the GIF's per-frame duration
    means, so the two forms sample and timestamp identically and `--container` changes
    only which decoder reads the bytes. h264 needs even dimensions, hence the crop.
    """
    import av

    fps = Fraction(1000, duration_ms)
    buf = io.BytesIO()
    container = av.open(buf, mode="w", format="mp4")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = frames[0].width - frames[0].width % 2
    stream.height = frames[0].height - frames[0].height % 2
    stream.pix_fmt = "yuv420p"
    for image in frames:
        frame = av.VideoFrame.from_ndarray(
            np.asarray(image.convert("RGB"))[: stream.height, : stream.width], format="rgb24"
        )
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return "data:video/mp4;base64," + base64.b64encode(buf.getvalue()).decode()


def _clip_uri(frames: list[Image.Image], duration_ms: int, container: str) -> str:
    return _mp4_uri(frames, duration_ms) if container == "mp4" else _gif_uri(frames, duration_ms)


def _panning_clip(path: str, num_frames: int, duration_ms: int, container: str = "gif") -> str:
    """A window panned across the fixture — real motion, recognisable content.

    Noise frames would exercise the same code and tell you nothing about whether the model
    saw anything, which is half of what check 3 is for.
    """
    full = Image.open(path).convert("RGB")
    w, h = full.size
    win_w = int(w * 0.75)
    frames = []
    for i in range(num_frames):
        left = round((w - win_w) * (i / max(1, num_frames - 1)))
        frames.append(full.crop((left, 0, left + win_w, h)))
    return _clip_uri(frames, duration_ms, container)


def _static_clip(path: str, duration_ms: int, container: str = "gif") -> str:
    image = Image.open(path).convert("RGB")
    return _clip_uri([image, image], duration_ms, container)


def check_static_clip_matches_image(config: dict, image_path: str) -> bool:
    """Check 1: a 2-frame still clip and the image must give identical tensors."""
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import (
        QWEN3_VL_MAX_PIXELS,
        QWEN3_VL_MIN_PIXELS,
        QWEN3_VL_VIDEO_MAX_PIXELS,
        QWEN3_VL_VIDEO_MIN_PIXELS,
        preprocess_image,
        preprocess_video,
        split_temporal_blocks,
    )
    from mlc_llm.serve.data import _load_qwen3_vl_pos_embed

    vc = config["model_config"]["vision_config"]
    common = dict(
        pos_embed_weight=_load_qwen3_vl_pos_embed(config),
        patch_size=int(vc["patch_size"]),
        temporal_patch_size=int(vc["temporal_patch_size"]),
        spatial_merge_size=int(vc["spatial_merge_size"]),
        vision_hidden_size=int(vc["hidden_size"]),
        vision_num_heads=int(vc["num_heads"]),
        num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
    )
    rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)

    as_image = preprocess_image(
        rgb,
        min_pixels=int(vc.get("min_pixels", QWEN3_VL_MIN_PIXELS)),
        max_pixels=int(vc.get("max_pixels", QWEN3_VL_MAX_PIXELS)),
        **common,
    )
    as_video = preprocess_video(
        np.stack([rgb, rgb]),
        min_pixels=int(vc.get("video_min_pixels", QWEN3_VL_VIDEO_MIN_PIXELS)),
        max_pixels=int(vc.get("video_max_pixels", QWEN3_VL_VIDEO_MAX_PIXELS)),
        **common,
    )
    print("\n[1] static 2-frame clip vs the same image")
    print(f"    image grid {as_image.grid_thw}   video grid {as_video.grid_thw}")
    if as_image.grid_thw != as_video.grid_thw:
        # Not a failure of the code — the budgets genuinely differ, and this fixture just
        # is not in the region where they agree. Say so rather than reporting a diff.
        print("    SKIP: the two resize budgets put this image on different grids, so the "
              "tensors are not comparable. Use an image that lands in both no-rescale bands.")
        return True

    blocks = split_temporal_blocks(as_video)
    if len(blocks) != 1:
        print(f"    FAIL: a 2-frame clip must be exactly one temporal patch, got {len(blocks)}")
        return False
    diff = np.abs(
        blocks[0].pixel_values.astype(np.float32) - as_image.pixel_values.astype(np.float32)
    ).max()
    same_pos = np.array_equal(blocks[0].pos_embeds, as_image.pos_embeds)
    same_rot = np.array_equal(blocks[0].rotary_cos, as_image.rotary_cos) and np.array_equal(
        blocks[0].rotary_sin, as_image.rotary_sin
    )
    ok = diff == 0.0 and same_pos and same_rot
    print(f"    pixel_values max|diff| = {diff:.3e}   pos_embeds {'==' if same_pos else '!='}"
          f"   rotary {'==' if same_rot else '!='}")
    print(f"[1] {'PASS' if ok else 'FAIL'}")
    return ok


def _render(config: dict, content: list, nothink: bool):
    from mlc_llm.conversation_template import ConvTemplateRegistry

    name = "qwen3_5_vl_nothink" if nothink else "qwen3_5_vl"
    # The registry returns its own object; mutating it leaks into later callers.
    conv = ConvTemplateRegistry.get_conv_template(name).model_copy(deep=True)
    conv.messages = [("user", content)]
    return conv.as_prompt(config)


def check_prompt_positions(config: dict, video_uri: str, query: str, nothink: bool) -> bool:
    """Check 2: the rendered video prompt must give HF's positions exactly."""
    try:
        import torch
        from transformers import AutoTokenizer
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    except ImportError as exc:
        print(f"\n[2] SKIP: {exc}")
        return True

    from mlc_llm.op.mrope import VisionPositionMetadata, get_mrope_position_ids
    from mlc_llm.serve import data as serve_data

    mc = config["model_config"]
    merge = int(mc["vision_config"]["spatial_merge_size"])
    prompt = _render(
        config,
        [{"type": "video_url", "video_url": video_uri}, {"type": "text", "text": query}],
        nothink,
    )
    blocks = [p for p in prompt if isinstance(p, serve_data.ImageData)]
    print(f"\n[2] rendered prompt: {len(prompt)} parts, {len(blocks)} vision blocks, "
          f"{sum(b.embed_size for b in blocks)} slots")
    if not blocks:
        print("[2] FAIL: the video expanded to no vision blocks at all")
        return False

    tokenizer = AutoTokenizer.from_pretrained(config["_model_dir"])
    token_ids: list[int] = []
    mm_types: list[int] = []
    grids: list[list[int]] = []
    for part in prompt:
        if isinstance(part, str):
            ids = tokenizer(part, add_special_tokens=False)["input_ids"]
            token_ids += ids
            mm_types += [0] * len(ids)
        else:
            token_ids += [int(mc["video_token_id"])] * part.embed_size
            mm_types += [2] * part.embed_size
            grids.append([1, part.grid_thw[1], part.grid_thw[2]])

    stub = types.SimpleNamespace()
    stub.config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=merge)
    )
    stub.get_vision_position_ids = types.MethodType(Qwen3_5Model.get_vision_position_ids, stub)
    stub.get_rope_index = types.MethodType(Qwen3_5Model.get_rope_index, stub)
    want, want_delta = stub.get_rope_index(
        torch.tensor([token_ids]), torch.tensor([mm_types]), video_grid_thw=torch.tensor(grids)
    )
    meta = VisionPositionMetadata(
        vision_start_token_id=int(mc["vision_start_token_id"]),
        image_token_id=int(mc["image_token_id"]),
        video_token_id=int(mc["video_token_id"]),
        spatial_merge_size=merge,
        tokens_per_second=1.0,
    )
    got, got_delta = get_mrope_position_ids(
        np.array([token_ids], dtype=np.int64), meta, video_grid_thw=np.asarray(grids)
    )
    same = np.array_equal(np.asarray(got)[:, 0, :], want.numpy()[:, 0, :])
    same_delta = int(np.asarray(got_delta).reshape(-1)[0]) == int(want_delta.reshape(-1)[0])
    print(f"    {len(token_ids)} tokens: positions {'MATCH' if same else 'DIFFER'}, "
          f"delta {'match' if same_delta else 'differ'}")
    print(f"[2] {'PASS' if same and same_delta else 'FAIL'}")
    return bool(same and same_delta)


def serve_clips(args, config: dict) -> bool:
    """Checks 3 and 4: a moving clip, then the static clip against the image."""
    from mlc_llm.serve import MLCEngine

    print("\n[3/4] starting the engine (~90 s on the 0.8B before the first log line)…",
          flush=True)
    engine = MLCEngine(model=args.model_dir, model_lib=args.lib, mode=args.mode)
    ok = True
    try:
        def ask(content, label):
            response = engine.chat.completions.create(
                messages=[{"role": "user", "content": content}],
                max_tokens=args.max_tokens,
                temperature=0.0,
                stream=False,
            )
            text = (response.choices[0].message.content or "").strip()
            print(f"    {label}: {text[:220]!r}")
            return text

        moving = _panning_clip(args.image, args.frames, args.duration_ms, args.container)
        print(f"\n[3] a {args.frames}-frame panning clip ({args.container}) through the engine")
        answer = ask(
            [{"type": "video_url", "video_url": moving},
             {"type": "text", "text": args.query}],
            "video",
        )
        if not answer:
            print("[3] FAIL: the engine returned nothing for a video request")
            ok = False
        else:
            print("[3] PASS: a video ran through the tower and the LM")

        print("\n[4] the static clip and the plain image, side by side")
        still = _static_clip(args.image, args.duration_ms, args.container)
        image_uri = "data:image/jpeg;base64," + base64.b64encode(
            Path(args.image).read_bytes()
        ).decode()
        still_answer = ask(
            [{"type": "video_url", "video_url": still},
             {"type": "text", "text": args.still_query}],
            "still clip",
        )
        image_answer = ask(
            [{"type": "image_url", "image_url": image_uri},
             {"type": "text", "text": args.still_query}],
            "image     ",
        )
        # Read, not asserted: the vision embeds are identical by check 1, but the prompts
        # differ by the timestamp text, so the trajectories may legitimately part.
        print(f"[4] {'identical' if still_answer == image_answer else 'differ'} — "
              "informational; the prompts are not the same token stream")
        if not still_answer or not image_answer:
            print("[4] FAIL: one of the two returned nothing")
            ok = False
    finally:
        engine.terminate()
    return ok


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--lib", default=DEFAULT_LIB)
    p.add_argument("--image", default=DEFAULT_IMAGE, help="Fixture the clips are built from.")
    p.add_argument("--query", default=DEFAULT_QUERY)
    p.add_argument("--still-query", default="Describe this picture in one short sentence.")
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--duration-ms", type=int, default=250, help="Per frame; 250 ms = 4 fps.")
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--mode", default="interactive", choices=["local", "interactive", "server"])
    p.add_argument("--nothink", action="store_true", help="One-line answers instead of reasoning.")
    p.add_argument("--prompt-only", action="store_true", help="Checks 1-2 only. No GPU.")
    p.add_argument(
        "--container", default="gif", choices=["gif", "mp4"],
        help="How the clip is muxed. `gif` is PIL's own path; `mp4` goes through PyAV, "
             "at the same rate, so the two differ only in which decoder reads the bytes.",
    )
    args = p.parse_args()

    config = _load_config(args.model_dir)
    mc = config.get("model_config", {})
    if mc.get("vision_config") is None or mc.get("mrope_section") is None:
        print(f"[gate] {args.model_dir} is not a dynamic-resolution VL build.")
        return 1
    print(f"[gate] model={args.model_dir}\n[gate] fixture={args.image}")

    ok = check_static_clip_matches_image(config, args.image)
    clip = _panning_clip(args.image, args.frames, args.duration_ms, args.container)
    ok &= check_prompt_positions(config, clip, args.query, args.nothink)
    if args.prompt_only:
        print(f"\n[gate] {'PASS' if ok else 'FAIL'} (prompt-only)")
        return 0 if ok else 1

    ok &= serve_clips(args, config)
    print(f"\n[gate] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
