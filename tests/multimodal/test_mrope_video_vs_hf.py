"""Video mRoPE against HF's own `Qwen3_5Model.get_rope_index`.

§5.6 of the vision handoff said the temporal branch in `mrope.py` was "the hard math,
present and untested". Half of that is wrong, and this file is what establishes it:
the temporal branch present implements **Qwen2.5-VL**, and Qwen3.5 does not use that
convention for video at all.

  * Qwen2.5-VL: one vision block per clip carrying `[T, h, w]`, T row scaled by
    `second_per_grid_ts * tokens_per_second`.
  * Qwen3.5: a timestamp and a fresh `<|vision_start|>` per **temporal patch**, so every
    block is `t == 1`. HF splits `video_grid_thw` itself — `repeat_interleave(..., grid[:, 0])`
    then `[:, 0] = 1` — and there is no `second_per_grid_ts` in its signature at all.

A temporal patch is `temporal_patch_size` raw frames (2 here). The processor returns
`grid_t = ceil(num_frames / 2)`, and `Qwen3VLProcessor.replace_video_token` opens one block
per `grid_t` — **not** per raw frame, so a 4-frame clip is 2 blocks.
`tests/multimodal/test_video_preproc_parity.py` pins that. One "step" below is one block.

So Qwen3.5 video needs no new temporal math. What it needs is the caller emitting one
`[1, h, w]` row per temporal patch with timestamps interleaved, and under that contract
`get_mrope_position_ids` already matches HF element for element. These tests pin that
contract down so a later change cannot quietly regress it, and pin the two facts a
reader would otherwise have to rediscover: that the Qwen2.5 temporal knobs are inert
here, and that handing HF-shaped `[[grid_t, h, w]]` video in is a diagnosable error rather
than a silent wrong answer.

The oracle is HF's real method, bound to a stub. `get_rope_index` touches only
`self.config.vision_config.spatial_merge_size` and `self.get_vision_position_ids`, so it
runs with no weights, no GPU, and no model instantiation — which is what makes this a
test rather than a 40 GB gate.
"""

from __future__ import annotations

import glob
import json
import os
import types

import numpy as np
import pytest

from mlc_llm.op.mrope import VisionPositionMetadata, get_mrope_position_ids

SNAPSHOT_GLOB = "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"


def _hf_config() -> dict:
    matches = glob.glob(os.path.expanduser(SNAPSHOT_GLOB))
    if not matches:
        pytest.skip(f"no Qwen3.5-0.8B snapshot under {SNAPSHOT_GLOB}")
    return json.load(open(os.path.join(matches[0], "config.json"), encoding="utf-8"))


@pytest.fixture(scope="module")
def env():
    """(oracle, ours, token ids) — HF's method bound to a stub, plus our wrapper."""
    pytest.importorskip("torch")
    torch = pytest.importorskip("torch")
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    except ImportError:  # pragma: no cover - depends on the installed transformers
        pytest.skip("transformers has no qwen3_5 modeling module")
    if not hasattr(Qwen3_5Model, "get_rope_index") or not hasattr(
        Qwen3_5Model, "get_vision_position_ids"
    ):
        pytest.skip("this transformers' Qwen3_5Model does not expose the methods we bind")

    cfg = _hf_config()
    merge = int(cfg["vision_config"]["spatial_merge_size"])
    ids = types.SimpleNamespace(
        image=int(cfg["image_token_id"]),
        video=int(cfg["video_token_id"]),
        start=int(cfg["vision_start_token_id"]),
        end=int(cfg["vision_end_token_id"]),
        merge=merge,
    )

    stub = types.SimpleNamespace()
    stub.config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=merge)
    )
    stub.get_vision_position_ids = types.MethodType(Qwen3_5Model.get_vision_position_ids, stub)
    stub.get_rope_index = types.MethodType(Qwen3_5Model.get_rope_index, stub)

    def oracle(input_ids, mm_types, image_grid_thw=None, video_grid_thw=None):
        pos, delta = stub.get_rope_index(
            torch.tensor([input_ids]),
            torch.tensor([mm_types]),
            image_grid_thw=None if image_grid_thw is None else torch.tensor(image_grid_thw),
            video_grid_thw=None if video_grid_thw is None else torch.tensor(video_grid_thw),
        )
        return pos.numpy()[:, 0, :], int(delta.reshape(-1)[0])

    def ours(input_ids, image_grid_thw=None, video_grid_thw=None, spgts=None, tps=1.0):
        meta = VisionPositionMetadata(
            vision_start_token_id=ids.start,
            image_token_id=ids.image,
            video_token_id=ids.video,
            spatial_merge_size=merge,
            tokens_per_second=tps,
        )
        pos, delta = get_mrope_position_ids(
            np.array([input_ids], dtype=np.int64),
            meta,
            image_grid_thw=None if image_grid_thw is None else np.asarray(image_grid_thw),
            video_grid_thw=None if video_grid_thw is None else np.asarray(video_grid_thw),
            second_per_grid_ts=spgts,
        )
        return np.asarray(pos)[:, 0, :], int(np.asarray(delta).reshape(-1)[0])

    return oracle, ours, ids


def _build(items, ids):
    """Render a prompt in Qwen3.5's own encoding.

    Returns `(input_ids, mm_token_type_ids, image_grids, video_grids_hf,
    video_grids_per_step)`. Video emits one timestamp token and one `<|vision_start|>` per
    **temporal patch**, which is what makes each one its own contiguous mm-type run — the
    thing HF's `itertools.groupby` over `mm_token_type_ids` keys off. `video_grids_hf` is
    the `[grid_t, h, w]` form HF is handed (it splits internally); `video_grids_per_step`
    is the split form our function requires. The first number in each `("video", ...)`
    entry below is therefore `grid_t` — temporal patches, i.e. frame pairs — not raw frames.
    """
    merge = ids.merge
    token_ids: list[int] = []
    mm_types: list[int] = []
    image_grids: list[list[int]] = []
    video_grids_hf: list[list[int]] = []
    video_grids_per_step: list[list[int]] = []

    for kind, arg in items:
        if kind == "text":
            token_ids += [100 + i for i in range(arg)]
            mm_types += [0] * arg
        elif kind == "image":
            grid_t, height, width = arg
            count = grid_t * (height // merge) * (width // merge)
            token_ids += [ids.start] + [ids.image] * count + [ids.end]
            mm_types += [0] + [1] * count + [0]
            image_grids.append([grid_t, height, width])
        elif kind == "video":
            steps, height, width = arg
            per_step = (height // merge) * (width // merge)
            for step in range(steps):
                # 200 + step stands in for the timestamp text Qwen3.5 emits before each
                # temporal patch; only its being non-video matters to the layout.
                token_ids += [200 + step, ids.start] + [ids.video] * per_step + [ids.end]
                mm_types += [0, 0] + [2] * per_step + [0]
            video_grids_hf.append([steps, height, width])
            video_grids_per_step += [[1, height, width]] * steps
        else:  # pragma: no cover - guards the table below against typos
            raise AssertionError(f"unknown item kind {kind!r}")

    return (
        token_ids,
        mm_types,
        image_grids or None,
        video_grids_hf or None,
        video_grids_per_step or None,
    )


# Layouts chosen to vary every axis the position maths touches: temporal-patch count, whether the
# frame is tall/wide/square (the advance is max(h, w) // merge, so h == w would hide an
# axis swap), interleaving with images, more than one clip, and clips with no separating
# text at either end.
LAYOUTS = [
    ("one step", [("text", 3), ("video", (1, 4, 6)), ("text", 2)]),
    ("two steps", [("text", 3), ("video", (2, 4, 6)), ("text", 2)]),
    ("three steps", [("text", 1), ("video", (3, 4, 6)), ("text", 1)]),
    ("five steps", [("text", 2), ("video", (5, 6, 4)), ("text", 3)]),
    ("tall steps h>w", [("text", 2), ("video", (3, 12, 4))]),
    ("wide steps w>h", [("text", 2), ("video", (3, 4, 12))]),
    ("square steps", [("text", 2), ("video", (4, 8, 8))]),
    ("video then image", [("video", (2, 4, 6)), ("image", (1, 6, 8))]),
    ("image then video", [("image", (1, 6, 8)), ("video", (2, 4, 6))]),
    ("two videos", [("video", (2, 4, 6)), ("text", 2), ("video", (3, 6, 4))]),
    ("video image video", [("video", (2, 4, 6)), ("image", (1, 4, 4)), ("video", (2, 8, 6))]),
    ("no surrounding text", [("video", (2, 4, 6))]),
    ("adjacent clips", [("video", (2, 4, 6)), ("video", (2, 4, 6))]),
]


@pytest.mark.parametrize("name,items", LAYOUTS, ids=[n for n, _ in LAYOUTS])
def test_video_positions_match_hf_exactly(env, name, items):
    """One `[1, h, w]` row per temporal patch reproduces HF element for element."""
    oracle, ours, ids = env
    token_ids, mm_types, image_grids, video_hf, video_split = _build(items, ids)

    want_pos, want_delta = oracle(
        token_ids, mm_types, image_grid_thw=image_grids, video_grid_thw=video_hf
    )
    got_pos, got_delta = ours(
        token_ids, image_grid_thw=image_grids, video_grid_thw=video_split
    )

    assert got_pos.shape == want_pos.shape, f"{name}: {got_pos.shape} vs HF {want_pos.shape}"
    # Exact: these are integer positions, so any tolerance would hide a bug rather than
    # absorb arithmetic noise.
    assert np.array_equal(got_pos, want_pos), (
        f"{name}: {int((got_pos != want_pos).sum())} of {want_pos.size} positions differ"
    )
    assert got_delta == want_delta, f"{name}: delta {got_delta} vs HF {want_delta}"


@pytest.mark.parametrize(
    "second_per_grid,tokens_per_second",
    [(None, 1.0), (0.0, 1.0), (1.0, 1.0), (5.0, 1.0), (1.0, 25.0), (13.7, 2.0)],
)
def test_temporal_knobs_are_inert_for_qwen3_5(env, second_per_grid, tokens_per_second):
    """`second_per_grid_ts` and `tokens_per_second` cannot affect a Qwen3.5 video.

    Every temporal patch is its own `t == 1` block, so the T row is just the block's start
    position and there is nothing for a temporal scale to multiply. HF's Qwen3.5
    `get_rope_index` has no such argument at all. Asserted rather than commented because
    it is the reason video needs no new temporal maths — if this ever fails, the two
    conventions have been crossed somewhere.
    """
    oracle, ours, ids = env
    items = [("text", 2), ("video", (4, 6, 8)), ("text", 2)]
    token_ids, mm_types, _, video_hf, video_split = _build(items, ids)

    want_pos, want_delta = oracle(token_ids, mm_types, video_grid_thw=video_hf)
    spgts = (
        None
        if second_per_grid is None
        else np.full(len(video_split), second_per_grid, dtype=np.float32)
    )
    got_pos, got_delta = ours(
        token_ids, video_grid_thw=video_split, spgts=spgts, tps=tokens_per_second
    )

    assert np.array_equal(got_pos, want_pos)
    assert got_delta == want_delta


def test_hf_shaped_video_grid_is_a_clear_error(env):
    """Handing in HF's own `[[grid_t, h, w]]` must explain itself, not raise IndexError.

    This is the mistake anyone wiring up video will make first, because `[[grid_t, h, w]]`
    is exactly what HF's video processor emits. It has to fail — the per-step blocks would
    otherwise consume grids that do not exist — but it must fail legibly.
    """
    _oracle, ours, ids = env
    token_ids, _mm, _ig, video_hf, _split = _build([("text", 2), ("video", (3, 4, 6))], ids)

    with pytest.raises(ValueError, match=r"one \[1, h, w\] row per frame"):
        ours(token_ids, video_grid_thw=video_hf)


def test_single_image_still_matches_the_same_oracle(env):
    """Sanity on the harness itself.

    `test_mrope_position_ids_vs_hf.py` checks images against the cached reference; this
    checks them against the live HF method, so a MATCH here is what licenses trusting the
    same oracle's video verdict above.
    """
    oracle, ours, ids = env
    token_ids, mm_types, image_grids, _vhf, _vsplit = _build(
        [("text", 2), ("image", (1, 4, 6)), ("text", 1)], ids
    )
    want_pos, want_delta = oracle(token_ids, mm_types, image_grid_thw=image_grids)
    got_pos, got_delta = ours(token_ids, image_grid_thw=image_grids)
    assert np.array_equal(got_pos, want_pos)
    assert got_delta == want_delta
