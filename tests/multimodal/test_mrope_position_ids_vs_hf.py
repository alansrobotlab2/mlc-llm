"""`get_mrope_position_ids` must reproduce HF's `get_rope_index` exactly.

This is the foundation the whole VL serving path stands on. The compiled VL spec takes
`position_ids (3, 1, seq_len)` on every prefill entry and `mrope_deltas` on every
decode/verify entry; if the host computes either differently from HF, K is written to
the KV cache rotated by the wrong positions and the failure is silent — plausible text,
wrong attention.

Until now nothing checked it: `validate.py`'s VL drivers read `rope_position_ids`
straight out of the HF reference cache, so the parity gate passing said nothing about
our own implementation. This closes that gap using the same cache as an oracle — it
already stores HF's `get_rope_index` output for all five prompts, so the check is free
and needs neither the model nor a GPU.

Skips (rather than fails) when the cache is absent; rebuild it with:
    python validate.py --reference-vl5 --model Qwen/Qwen3.5-0.8B --device cuda:0
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mlc_llm.op.mrope import VisionPositionMetadata, get_mrope_position_ids

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "reference_outputs_vl5.pt"
MODEL_DIR = REPO / "dist" / "qwen3_5-0.8B-vl-q0f16"


def _load():
    torch = pytest.importorskip("torch")
    if not CACHE.exists():
        pytest.skip(f"no HF reference cache at {CACHE}")
    if not (MODEL_DIR / "mlc-chat-config.json").exists():
        pytest.skip(f"no built VL model at {MODEL_DIR}")
    cache = torch.load(CACHE, weights_only=False)
    cfg = json.loads((MODEL_DIR / "mlc-chat-config.json").read_text())["model_config"]
    meta = VisionPositionMetadata(
        vision_start_token_id=cfg["vision_start_token_id"],
        image_token_id=cfg["image_token_id"],
        video_token_id=cfg["video_token_id"],
        spatial_merge_size=cfg["vision_config"]["spatial_merge_size"],
        tokens_per_second=1.0,
    )
    return cache, meta


def test_position_ids_match_hf_exactly():
    cache, meta = _load()
    for i, prompt in enumerate(cache["prompts"]):
        pos, _ = get_mrope_position_ids(
            np.asarray(prompt["input_ids"]),
            meta,
            image_grid_thw=np.asarray(prompt["image_grid_thw"]),
        )
        ref = np.asarray(prompt["rope_position_ids"])
        pos = np.asarray(pos)
        assert pos.shape == ref.shape, f"prompt {i}: {pos.shape} vs HF {ref.shape}"
        # Exact, not approximate: these are integer positions, so any tolerance here
        # would be hiding a bug rather than absorbing arithmetic noise.
        assert np.array_equal(pos, ref), (
            f"prompt {i}: {int((pos != ref).sum())} of {ref.size} positions differ"
        )


def test_deltas_match_hf_exactly():
    cache, meta = _load()
    for i, prompt in enumerate(cache["prompts"]):
        _, delta = get_mrope_position_ids(
            np.asarray(prompt["input_ids"]),
            meta,
            image_grid_thw=np.asarray(prompt["image_grid_thw"]),
        )
        ref = np.asarray(prompt["rope_deltas"]).reshape(-1)
        assert np.array_equal(np.asarray(delta).reshape(-1), ref), (
            f"prompt {i}: delta {np.asarray(delta).reshape(-1)} vs HF {ref}"
        )


def test_text_only_collapses_to_linear_positions():
    """With no image tokens the three rows must collapse to plain 0..n-1.

    This is what makes a text-only prompt on a VL build behave identically to the
    text-only model, and it is the property that lets one lib serve both.
    """
    _, meta = _load()
    ids = np.array([[5, 6, 7, 8, 9, 10]], dtype=np.int64)
    pos, delta = get_mrope_position_ids(ids, meta)
    pos = np.asarray(pos)
    assert pos.shape == (3, 1, 6)
    expected = np.arange(6, dtype=pos.dtype)
    for row in range(3):
        assert np.array_equal(pos[row, 0], expected), f"row {row} is not linear: {pos[row, 0]}"
    assert int(np.asarray(delta).reshape(-1)[0]) == 0
