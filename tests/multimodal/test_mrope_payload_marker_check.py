"""`compute_mrope_payload` must refuse a prompt whose images are not marked.

mRoPE locates images by a `<|vision_start|>` immediately followed by an image token
(HF's rule). A conversation template that omits the marker does not produce a wrong
*shape* — it produces plain-text positions for the image span, which decode into
something plausible. That is the failure mode this guard exists to make loud, and it
is what stands between a VL build accidentally configured with the text-only
`qwen3_5` template and a silently degraded answer.

CPU only: the ImageData carries dummy tensors, since only `grid_thw` and `embed_size`
reach the position math.
"""

import numpy as np
import pytest
import tvm

from mlc_llm.serve import data
from mlc_llm.serve.engine_base import compute_mrope_payload

VISION_START = 151652
IMAGE_TOKEN = 151655
GRID = (1, 4, 6)
EMBED_SIZE = GRID[1] * GRID[2] // 4

CONFIG = {
    "model_config": {
        "mrope_section": [24, 20, 20],
        "image_token_id": IMAGE_TOKEN,
        "video_token_id": 151656,
        "vision_start_token_id": VISION_START,
        "vision_end_token_id": 151653,
        "vision_config": {"spatial_merge_size": 2, "tokens_per_second": 25.0},
    }
}


def _image():
    patches = GRID[1] * GRID[2]
    return data.ImageData(
        tvm.runtime.tensor(np.zeros((patches, 1), dtype="float16")),
        EMBED_SIZE,
        aux=tuple(
            tvm.runtime.tensor(np.zeros((patches, 1), dtype="float16")) for _ in range(3)
        ),
        grid_thw=GRID,
    )


def _ftokenize(text):
    raise AssertionError(f"the test feeds TokenData only, but was asked to tokenize {text!r}")


def test_marked_image_is_accepted():
    prompt = [data.TokenData([1, 2, VISION_START]), _image(), data.TokenData([3, 4])]
    positions, delta = compute_mrope_payload(prompt, CONFIG, _ftokenize)

    assert positions is not None
    # Three rows (t, h, w) over the whole prompt: 3 prefix + EMBED_SIZE image + 2 suffix.
    assert tuple(positions.shape) == (3, 5 + EMBED_SIZE)
    # The image compresses positions, so the next token starts before the token count.
    assert delta != 0


def test_unmarked_image_raises():
    prompt = [data.TokenData([1, 2, 3]), _image(), data.TokenData([4, 5])]
    with pytest.raises(ValueError, match="marks 0 image"):
        compute_mrope_payload(prompt, CONFIG, _ftokenize)


def test_text_only_prompt_needs_no_marker():
    positions, delta = compute_mrope_payload([data.TokenData([1, 2, 3])], CONFIG, _ftokenize)

    assert positions is not None
    assert delta == 0


def test_a_text_model_gets_no_payload():
    positions, delta = compute_mrope_payload(
        [data.TokenData([1, 2, 3])], {"model_config": {}}, _ftokenize
    )

    assert positions is None
    assert delta == 0
