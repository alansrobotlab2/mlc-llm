"""`preprocess_video` against HF's real `Qwen3VLVideoProcessor`.

The image path had `test_preproc_parity.py`; video had nothing, and video is not the image
rule with different constants (§5.6 of the vision handoff):

  * the resize budget is spent on a **volume**, ``t_bar * h_bar * w_bar`` with
    ``t_bar = ceil(F / temporal_patch_size)`` — so frame count shrinks each frame, and a
    still that survives at full size alone will not inside a clip;
  * the over-budget branch floors and the under-budget branch ceils, where the image rule
    truncates and adds one;
  * the budget itself lives in `video_preprocessor_config.json` (`longest_edge` 25165824,
    `shortest_edge` 4096) rather than `preprocessor_config.json` (16777216 / 65536). Trap
    14 is what a wrong budget costs: an 8.7x loss of grid on a 4K image, silently.

The oracle is HF's processor loaded from the local snapshot, driven with synthetic frames —
`do_sample_frames=False` skips the container-metadata path, so no video file and no decoder
are needed.

Also pins the block contract that §5.6 and `test_mrope_video_vs_hf.py` depend on: a clip is
``grid_t`` vision blocks of ``(grid_h * grid_w) / merge**2`` tokens each, where ``grid_t``
counts **temporal patches**, not raw frames. `Qwen3VLProcessor.replace_video_token` loops
``video_grid_thw[0]`` — so a 4-frame clip opens 2 blocks, and building one block per raw
frame would be wrong by exactly ``temporal_patch_size``.
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import (
    QWEN3_VL_VIDEO_MAX_PIXELS,
    QWEN3_VL_VIDEO_MIN_PIXELS,
    preprocess_video,
    smart_resize_video,
)

SNAPSHOT_GLOB = "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"


def _snapshot() -> str:
    matches = glob.glob(os.path.expanduser(SNAPSHOT_GLOB))
    if not matches:
        pytest.skip(f"no Qwen3.5-0.8B snapshot under {SNAPSHOT_GLOB}")
    return matches[0]


@pytest.fixture(scope="module")
def hf_processor():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    try:
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
    except ImportError:  # pragma: no cover - depends on the installed transformers
        pytest.skip("transformers has no qwen3_vl video processor")
    return Qwen3VLVideoProcessor.from_pretrained(_snapshot())


@pytest.fixture(scope="module")
def vision_cfg():
    cfg = json.load(open(os.path.join(_snapshot(), "config.json"), encoding="utf-8"))
    return cfg["vision_config"]


def _frames(num_frames: int, height: int, width: int, seed: int = 0) -> np.ndarray:
    """Deterministic noise. Content is irrelevant — resize and patch layout are what is
    under test, and noise stresses interpolation harder than a smooth fixture."""
    return np.random.default_rng(seed).integers(
        0, 256, (num_frames, height, width, 3), dtype=np.uint8
    )


def _hf(processor, frames):
    out = processor(videos=[list(frames)], do_sample_frames=False, return_tensors="pt")
    return out["pixel_values_videos"].numpy(), out["video_grid_thw"].numpy()[0].tolist()


def _ours(frames, vision_cfg, pos_embed_weight):
    return preprocess_video(
        frames,
        patch_size=int(vision_cfg["patch_size"]),
        temporal_patch_size=int(vision_cfg["temporal_patch_size"]),
        spatial_merge_size=int(vision_cfg["spatial_merge_size"]),
        vision_hidden_size=int(vision_cfg["hidden_size"]),
        vision_num_heads=int(vision_cfg["num_heads"]),
        num_position_embeddings=int(vision_cfg.get("num_position_embeddings", 2304)),
        pos_embed_weight=pos_embed_weight,
    )


# (frames, height, width) — varied so every branch of the resize rule is hit.
SHAPES = [
    (4, 64, 96),      # exact multiples of factor=32, even frame count
    (3, 64, 96),      # odd frame count -> last frame repeated
    (1, 64, 96),      # single frame still becomes one whole temporal patch
    (6, 100, 70),     # both sides need rounding, and h > w
    (2, 70, 100),     # w > h, so an axis swap cannot hide
    (5, 33, 33),      # just above `factor`, near the raise
    (8, 200, 120),    # more frames, larger volume
]


@pytest.mark.parametrize("num_frames,height,width", SHAPES,
                         ids=[f"F{f}_{h}x{w}" for f, h, w in SHAPES])
def test_video_pixel_values_and_grid_match_hf(hf_processor, vision_cfg, num_frames, height, width):
    frames = _frames(num_frames, height, width)
    hf_pixels, hf_grid = _hf(hf_processor, frames)

    rng = np.random.default_rng(1)
    pos_embed_weight = rng.standard_normal(
        (int(vision_cfg.get("num_position_embeddings", 2304)), int(vision_cfg["hidden_size"])),
        dtype=np.float32,
    )
    out = _ours(frames, vision_cfg, pos_embed_weight)

    assert list(out.grid_thw) == hf_grid, f"grid {out.grid_thw} vs HF {hf_grid}"
    assert out.pixel_values.shape == hf_pixels.shape, (
        f"pixel_values {out.pixel_values.shape} vs HF {hf_pixels.shape}"
    )
    # Same tolerance as the image gate: we emit fp16, HF fp32, so this is the storage
    # format's floor rather than an algorithmic difference.
    diff = np.abs(out.pixel_values.astype(np.float32) - hf_pixels.astype(np.float32)).max()
    assert diff < 1e-2, f"max abs pixel diff {diff:.3e}"


@pytest.mark.parametrize("num_frames,height,width", SHAPES,
                         ids=[f"F{f}_{h}x{w}" for f, h, w in SHAPES])
def test_smart_resize_video_matches_hf_exactly(vision_cfg, num_frames, height, width):
    """Integer sizes, so exact — a tolerance here would hide a rounding-edge bug."""
    hf_video = pytest.importorskip(
        "transformers.models.qwen3_vl.video_processing_qwen3_vl"
    )
    patch = int(vision_cfg["patch_size"])
    merge = int(vision_cfg["spatial_merge_size"])
    tps = int(vision_cfg["temporal_patch_size"])
    kwargs = dict(
        num_frames=num_frames, height=height, width=width, temporal_factor=tps,
        factor=patch * merge, min_pixels=QWEN3_VL_VIDEO_MIN_PIXELS,
        max_pixels=QWEN3_VL_VIDEO_MAX_PIXELS,
    )
    assert smart_resize_video(**kwargs) == tuple(hf_video.smart_resize(**kwargs))


def test_volume_budget_shrinks_frames_that_would_survive_alone(vision_cfg):
    """The property that makes video's rule different, not just differently tuned.

    One frame at this size is under the ceiling; enough of them are not, and every frame
    then shrinks. If this ever reads equal, the budget has been applied per-frame.
    """
    patch, merge = int(vision_cfg["patch_size"]), int(vision_cfg["spatial_merge_size"])
    tps = int(vision_cfg["temporal_patch_size"])
    big = 4096
    alone = smart_resize_video(2, big, big, temporal_factor=tps, factor=patch * merge)
    crowded = smart_resize_video(64, big, big, temporal_factor=tps, factor=patch * merge)
    assert crowded[0] < alone[0] and crowded[1] < alone[1], (
        f"{crowded} not smaller than {alone} — budget is not being spent on the volume"
    )


@pytest.mark.parametrize("side", [16, 31])
def test_side_below_factor_raises(side):
    """HF raises rather than clamping up, unlike the image rule. Worth pinning: the
    difference decides whether a thumbnail-sized frame errors or is silently upscaled."""
    with pytest.raises(ValueError, match="must be larger than factor"):
        smart_resize_video(2, side, 64, temporal_factor=2, factor=32)


@pytest.mark.parametrize("num_frames,expected_grid_t", [(1, 1), (2, 1), (3, 2), (4, 2), (7, 4)])
def test_grid_t_counts_temporal_patches_not_frames(
    hf_processor, vision_cfg, num_frames, expected_grid_t
):
    """`grid_t == ceil(F / temporal_patch_size)`, and that is the vision-block count.

    This is the number `test_mrope_video_vs_hf.py` needs one `[1, h, w]` row for, and the
    number of `<|vision_start|>` markers the prompt must emit. Checked against HF's own
    grid so the two files cannot drift apart.
    """
    frames = _frames(num_frames, 64, 96)
    _hf_pixels, hf_grid = _hf(hf_processor, frames)
    assert hf_grid[0] == expected_grid_t

    rng = np.random.default_rng(1)
    out = _ours(frames, vision_cfg, rng.standard_normal(
        (int(vision_cfg.get("num_position_embeddings", 2304)), int(vision_cfg["hidden_size"])),
        dtype=np.float32))
    assert out.grid_thw[0] == expected_grid_t

    merge = int(vision_cfg["spatial_merge_size"])
    # HF's own formula in `replace_video_token`: frame_seqlen = grid[1:].prod() // merge**2,
    # emitted once per grid_t.
    assert out.tokens_per_block(merge) == (hf_grid[1] * hf_grid[2]) // merge**2
    assert out.num_image_tokens(merge) == out.tokens_per_block(merge) * expected_grid_t


def test_pos_embeds_and_rotary_tile_over_temporal_patches(hf_processor, vision_cfg):
    """Both tables repeat per temporal patch — which is why video needed nothing new here.

    Asserted rather than assumed: if a later change makes either depend on the temporal
    index, the vision tower would silently see different position information per frame
    pair.
    """
    merge = int(vision_cfg["spatial_merge_size"])
    rng = np.random.default_rng(1)
    pos_embed_weight = rng.standard_normal(
        (int(vision_cfg.get("num_position_embeddings", 2304)), int(vision_cfg["hidden_size"])),
        dtype=np.float32,
    )
    out = _ours(_frames(6, 64, 96), vision_cfg, pos_embed_weight)
    grid_t, grid_h, grid_w = out.grid_thw
    assert grid_t > 1, "need more than one temporal patch for this to mean anything"
    per_step = grid_h * grid_w
    for name, table in (
        ("pos_embeds", out.pos_embeds),
        ("rotary_cos", out.rotary_cos),
        ("rotary_sin", out.rotary_sin),
    ):
        assert table.shape[0] == grid_t * per_step, f"{name}: {table.shape}"
        first = table[:per_step]
        for step in range(1, grid_t):
            block = table[step * per_step : (step + 1) * per_step]
            assert np.array_equal(block, first), f"{name}: step {step} differs from step 0"
    _ = merge
