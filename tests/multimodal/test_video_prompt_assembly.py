"""A whole video prompt, assembled the way the engine would, checked against HF.

The two halves are already gated separately: positions in `test_mrope_video_vs_hf.py`,
pixels in `test_video_preproc_parity.py`. This is the join — take frames, preprocess,
split into temporal-patch blocks, lay out the token stream with timestamps, and check the
result against HF's `get_rope_index` on the prompt that was actually built.

**What the position comparison can and cannot catch**, established by mutating the
assembly and re-running it rather than by assuming:

  * a missing `<|vision_start|>` → caught, the two disagree;
  * one block per raw *frame* instead of per temporal patch → **not** caught by positions
    alone. Doubling the blocks and the grid rows together is internally consistent, so
    ours and HF agree about the same wrong video. What catches it is the link back to the
    pixels: `test_prompt_token_budget_matches_the_pixels` requires the pad count to equal
    the tokens preprocessing actually produced, and `test_block_count_and_token_budget`
    pins the count to `grid_t`;
  * a missing timestamp between blocks → not caught, and correctly so. `<|vision_end|>`
    and `<|vision_start|>` are already type-0, so the runs still separate and the layout
    is still valid; the timestamp carries content, not position. It is checked as text,
    against HF's own formula, in `test_timestamps_match_hf_formula`.

Why no new engine plumbing is needed for any of this: `get_vision_cu_seqlens` opens one
attention window per temporal patch, so the tower never attends across patches — running
a clip in one pass is bit-identical to running its patches one at a time (measured 0.0 on
the 0.8B tower at grid_t=3). A clip is therefore just N images plus text, and `ImageData`,
`Model::ImageEmbed`, and `compute_mrope_payload` all already do the right thing.
"""

from __future__ import annotations

import glob
import json
import os
import types

import numpy as np
import pytest

from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import (
    format_timestamp,
    preprocess_video,
    split_temporal_blocks,
    video_timestamps,
)
from mlc_llm.op.mrope import VisionPositionMetadata, get_mrope_position_ids

SNAPSHOT_GLOB = "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"


def _snapshot() -> str:
    matches = glob.glob(os.path.expanduser(SNAPSHOT_GLOB))
    if not matches:
        pytest.skip(f"no Qwen3.5-0.8B snapshot under {SNAPSHOT_GLOB}")
    return matches[0]


@pytest.fixture(scope="module")
def cfg():
    return json.load(open(os.path.join(_snapshot(), "config.json"), encoding="utf-8"))


@pytest.fixture(scope="module")
def oracle():
    """HF's `get_rope_index`, bound to a stub — no weights, no GPU."""
    torch = pytest.importorskip("torch")
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    except ImportError:  # pragma: no cover
        pytest.skip("transformers has no qwen3_5 modeling module")
    cfg = json.load(open(os.path.join(_snapshot(), "config.json"), encoding="utf-8"))
    merge = int(cfg["vision_config"]["spatial_merge_size"])
    stub = types.SimpleNamespace()
    stub.config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=merge)
    )
    stub.get_vision_position_ids = types.MethodType(Qwen3_5Model.get_vision_position_ids, stub)
    stub.get_rope_index = types.MethodType(Qwen3_5Model.get_rope_index, stub)

    def run(token_ids, mm_types, video_grid_thw):
        pos, delta = stub.get_rope_index(
            torch.tensor([token_ids]),
            torch.tensor([mm_types]),
            video_grid_thw=torch.tensor(video_grid_thw),
        )
        return pos.numpy()[:, 0, :], int(delta.reshape(-1)[0])

    return run


def _preprocess(frames, cfg):
    vc = cfg["vision_config"]
    rng = np.random.default_rng(7)
    return preprocess_video(
        frames,
        patch_size=int(vc["patch_size"]),
        temporal_patch_size=int(vc["temporal_patch_size"]),
        spatial_merge_size=int(vc["spatial_merge_size"]),
        vision_hidden_size=int(vc["hidden_size"]),
        vision_num_heads=int(vc["num_heads"]),
        num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
        pos_embed_weight=rng.standard_normal(
            (int(vc.get("num_position_embeddings", 2304)), int(vc["hidden_size"])),
            dtype=np.float32,
        ),
    )


def _assemble(pre, cfg, timestamp_token=300):
    """Build the token stream a video turn produces, plus HF's `mm_token_type_ids`.

    Mirrors `Qwen3VLProcessor.replace_video_token`: for each temporal patch, a timestamp
    then `<|vision_start|>`, the pad run, `<|vision_end|>`. The timestamp text is stood in
    for by one token id — what matters to the layout is only that it is *not* a video
    token, since HF segments by `mm_token_type_ids` runs.
    """
    merge = int(cfg["vision_config"]["spatial_merge_size"])
    blocks = split_temporal_blocks(pre)
    token_ids: list[int] = []
    mm_types: list[int] = []
    for block in blocks:
        pads = block.tokens_per_block(merge)
        token_ids += [timestamp_token, int(cfg["vision_start_token_id"])]
        token_ids += [int(cfg["video_token_id"])] * pads
        token_ids += [int(cfg["vision_end_token_id"])]
        mm_types += [0, 0] + [2] * pads + [0]
    grids = [[1, block.image_grid_thw[1], block.image_grid_thw[2]] for block in blocks]
    return token_ids, mm_types, grids, blocks


FRAME_COUNTS = [1, 2, 3, 4, 7, 8]


@pytest.mark.parametrize("num_frames", FRAME_COUNTS)
def test_assembled_prompt_positions_match_hf(cfg, oracle, num_frames):
    """The join: real preprocessing -> real split -> real layout -> HF's positions."""
    frames = np.random.default_rng(0).integers(0, 256, (num_frames, 64, 96, 3), dtype=np.uint8)
    pre = _preprocess(frames, cfg)
    token_ids, mm_types, grids, _blocks = _assemble(pre, cfg)

    want_pos, want_delta = oracle(token_ids, mm_types, grids)

    vc = cfg["vision_config"]
    meta = VisionPositionMetadata(
        vision_start_token_id=int(cfg["vision_start_token_id"]),
        image_token_id=int(cfg["image_token_id"]),
        video_token_id=int(cfg["video_token_id"]),
        spatial_merge_size=int(vc["spatial_merge_size"]),
        tokens_per_second=1.0,
    )
    got_pos, got_delta = get_mrope_position_ids(
        np.array([token_ids], dtype=np.int64), meta, video_grid_thw=np.asarray(grids)
    )
    got_pos = np.asarray(got_pos)[:, 0, :]

    assert got_pos.shape == want_pos.shape
    assert np.array_equal(got_pos, want_pos), (
        f"{int((got_pos != want_pos).sum())} of {want_pos.size} positions differ"
    )
    assert int(np.asarray(got_delta).reshape(-1)[0]) == want_delta


@pytest.mark.parametrize("num_frames", FRAME_COUNTS)
def test_block_count_and_token_budget(cfg, num_frames):
    """`grid_t` blocks, each of `(gh*gw)/merge**2` tokens, and the split preserves pixels."""
    tps = int(cfg["vision_config"]["temporal_patch_size"])
    merge = int(cfg["vision_config"]["spatial_merge_size"])
    pre = _preprocess(
        np.random.default_rng(0).integers(0, 256, (num_frames, 64, 96, 3), dtype=np.uint8), cfg
    )
    blocks = split_temporal_blocks(pre)

    assert len(blocks) == -(-num_frames // tps) == pre.grid_thw[0]
    for block in blocks:
        assert block.grid_thw == (1, pre.grid_thw[1], pre.grid_thw[2])
        assert block.tokens_per_block(merge) == pre.tokens_per_block(merge)
    # Splitting must be a partition of the clip's patches, in order — not a re-derivation.
    assert np.array_equal(
        np.concatenate([b.pixel_values for b in blocks]), pre.pixel_values
    )
    assert sum(b.num_image_tokens(merge) for b in blocks) == pre.num_image_tokens(merge)


@pytest.mark.parametrize("num_frames", FRAME_COUNTS)
def test_prompt_token_budget_matches_the_pixels(cfg, num_frames):
    """The prompt must ask for exactly as many embeds as preprocessing produced.

    This is the assertion that catches building one block per raw frame — the position
    comparison cannot, because doubling blocks *and* grid rows is self-consistent and both
    implementations then agree about the same wrong video. Here the pad count is checked
    against the pixels, so it cannot drift from what the tower will hand back. A mismatch
    is exactly the class of bug that reaches the model as a shape error at best, and a
    silent misalignment of image embeds against pad slots at worst.
    """
    merge = int(cfg["vision_config"]["spatial_merge_size"])
    frames = np.random.default_rng(0).integers(0, 256, (num_frames, 64, 96, 3), dtype=np.uint8)
    pre = _preprocess(frames, cfg)
    token_ids, _mm, _grids, blocks = _assemble(pre, cfg)

    pads = sum(1 for t in token_ids if t == int(cfg["video_token_id"]))
    assert pads == pre.num_image_tokens(merge), (
        f"prompt reserves {pads} slots but preprocessing yields {pre.num_image_tokens(merge)}"
    )
    assert pads == sum(b.tokens_per_block(merge) for b in blocks)
    # And one <|vision_start|> per block, since mRoPE locates blocks by that marker.
    assert sum(1 for t in token_ids if t == int(cfg["vision_start_token_id"])) == len(blocks)


def test_timestamps_match_hf_formula(cfg):
    """Averaged within each temporal patch, from source indices, odd tail repeated."""
    processing = pytest.importorskip("transformers.models.qwen3_vl.processing_qwen3_vl")
    tps = int(cfg["vision_config"]["temporal_patch_size"])

    stub = types.SimpleNamespace()
    hf_calc = types.MethodType(processing.Qwen3VLProcessor._calculate_timestamps, stub)

    for indices, fps in [
        ([0, 12, 24, 36], 24.0),
        ([0, 12, 24], 24.0),            # odd -> last index repeated
        ([0, 1], 2.0),
        ([0, 5, 10, 15, 20, 25], 30.0),
        ([7], 24.0),                    # single frame
    ]:
        assert video_timestamps(indices, fps, tps) == pytest.approx(
            hf_calc(list(indices), fps, tps)
        )


def test_timestamp_spelling_matches_hf():
    """One decimal place, the literal word ``seconds``, angle-bracketed."""
    assert format_timestamp(0.0) == "<0.0 seconds>"
    assert format_timestamp(1.25) == "<1.2 seconds>"  # .1f rounds, it does not truncate
    assert format_timestamp(13.96) == "<14.0 seconds>"


def test_timestamps_line_up_one_per_block(cfg):
    """A label per block, so the prompt cannot run out of either."""
    tps = int(cfg["vision_config"]["temporal_patch_size"])
    num_frames, fps = 7, 2.0
    pre = _preprocess(
        np.random.default_rng(0).integers(0, 256, (num_frames, 64, 96, 3), dtype=np.uint8), cfg
    )
    blocks = split_temporal_blocks(pre)
    stamps = video_timestamps(list(range(num_frames)), fps, tps)
    assert len(stamps) == len(blocks)
    assert [format_timestamp(s) for s in stamps][:2] == ["<0.2 seconds>", "<1.2 seconds>"]
