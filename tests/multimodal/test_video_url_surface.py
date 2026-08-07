"""A `video_url` content part, from an ordinary client request down to vision blocks.

This is the surface: `Conversation.as_prompt` given a `video_url` item must produce the
same interleaving the model was trained on — a timestamp, then `<|vision_start|>`, an
`ImageData`, `<|vision_end|>`, once per **temporal patch**. Everything below it is already
gated (positions, preprocessing, prompt assembly); what this adds is that the request
shape reaches that layout at all, and that the pieces line up with each other.

Two of the input forms need no container decoder at all — an animated GIF, which PIL
iterates natively and which carries a real per-frame duration, and a list of per-frame
image URLs — and those are exercised unconditionally. The container tests below skip
without PyAV, and build their own fixtures with it rather than shipping a binary clip.
Whatever the source, nothing may half-decode: a clip that will not read has to raise.
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os

import numpy as np
import pytest

SNAPSHOT_GLOB = "~/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "dist", "qwen3_5-0.8B-vl-q0f16")


def _config():
    """The serving config, with the video budget present whether or not gen_config ran."""
    path = os.path.join(MODEL_DIR, "mlc-chat-config.json")
    if not os.path.exists(path):
        pytest.skip(f"no built VL model at {MODEL_DIR}")
    cfg = json.load(open(path, encoding="utf-8"))
    cfg["_model_dir"] = os.path.abspath(MODEL_DIR)
    snaps = glob.glob(os.path.expanduser(SNAPSHOT_GLOB))
    if not snaps:
        pytest.skip("no Qwen3.5-0.8B snapshot")
    video_cfg = os.path.join(snaps[0], "video_preprocessor_config.json")
    if os.path.exists(video_cfg):
        size = json.load(open(video_cfg, encoding="utf-8")).get("size", {})
        vc = cfg["model_config"]["vision_config"]
        vc.setdefault("video_min_pixels", int(size["shortest_edge"]))
        vc.setdefault("video_max_pixels", int(size["longest_edge"]))
    return cfg


def _gif_data_url(num_frames: int, size=(96, 64), duration_ms: int = 100) -> str:
    """An animated GIF, so PIL supplies both the frames and a real fps."""
    from PIL import Image

    rng = np.random.default_rng(0)
    frames = [
        Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
        for _ in range(num_frames)
    ]
    buf = io.BytesIO()
    frames[0].save(
        buf, format="GIF", save_all=True, append_images=frames[1:], duration=duration_ms, loop=0
    )
    return "data:video/gif;base64," + base64.b64encode(buf.getvalue()).decode()


def _png_data_url(size=(96, 64), seed: int = 0) -> str:
    from PIL import Image

    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)).save(
        buf, format="PNG"
    )
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _prompt_for(content):
    """Render one user turn through the real template, as the engine would."""
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from mlc_llm.conversation_template import ConvTemplateRegistry

    # The registry hands back its own object; mutating it leaks into every later caller
    # (the engine deep-copies per request, so tests must too).
    conv = ConvTemplateRegistry.get_conv_template("qwen3_5_vl").model_copy(deep=True)
    conv.messages = [("user", content)]
    return conv.as_prompt(_config())


def _split_blocks(prompt, cfg):
    """(text chunks, ImageData blocks) out of a rendered prompt."""
    from mlc_llm.serve import data as serve_data

    texts = [p for p in prompt if isinstance(p, str)]
    blocks = [p for p in prompt if isinstance(p, serve_data.ImageData)]
    _ = cfg
    return texts, blocks


@pytest.mark.parametrize("num_frames", [1, 2, 5, 8])
def test_gif_expands_to_one_block_per_temporal_patch(num_frames):
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import sample_frame_indices

    cfg = _config()
    tps = int(cfg["model_config"]["vision_config"]["temporal_patch_size"])
    prompt = _prompt_for(
        [
            {"type": "video_url", "video_url": _gif_data_url(num_frames)},
            {"type": "text", "text": "What happens?"},
        ]
    )
    _texts, blocks = _split_blocks(prompt, cfg)

    # Sampling runs first, so the block count follows the *kept* frames, not the source.
    kept = len(sample_frame_indices(num_frames, source_fps=10.0))
    assert len(blocks) == -(-kept // tps), (
        f"{num_frames} source frames -> {kept} kept -> expected {-(-kept // tps)} blocks, "
        f"got {len(blocks)}"
    )
    for block in blocks:
        assert block.grid_thw is not None and block.grid_thw[0] == 1, (
            f"each block must be one temporal patch, got grid {block.grid_thw}"
        )
        assert block.embed_size == (block.grid_thw[1] * block.grid_thw[2]) // 4


def test_each_block_is_bracketed_and_timestamped():
    """`<timestamp><|vision_start|>` before every block, `<|vision_end|>` after."""
    cfg = _config()
    prompt = _prompt_for([{"type": "video_url", "video_url": _gif_data_url(6)}])
    from mlc_llm.serve import data as serve_data

    seen = 0
    for i, item in enumerate(prompt):
        if isinstance(item, serve_data.ImageData):
            seen += 1
            before, after = prompt[i - 1], prompt[i + 1]
            assert isinstance(before, str) and before.endswith("<|vision_start|>"), before[-40:]
            # The timestamp is part of the same text chunk, consecutive strings having
            # been merged; the shape that matters is "<N.N seconds><|vision_start|>".
            assert " seconds>" in before, before[-40:]
            assert isinstance(after, str) and after.startswith("<|vision_end|>"), after[:40]
    assert seen > 1, "need several blocks for this to mean anything"


def test_prompt_positions_match_hf(monkeypatch):
    """The rendered prompt, tokenized, must give HF's positions.

    Ties the surface to the same oracle the layer below uses: if `as_prompt` emitted the
    blocks in the wrong order, or dropped a marker, the position stream diverges.
    """
    torch = pytest.importorskip("torch")
    try:
        from transformers import AutoTokenizer
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    except ImportError:  # pragma: no cover
        pytest.skip("transformers lacks qwen3_5")
    import types

    from mlc_llm.serve import data as serve_data

    cfg = _config()
    snaps = glob.glob(os.path.expanduser(SNAPSHOT_GLOB))
    tokenizer = AutoTokenizer.from_pretrained(snaps[0])
    merge = int(cfg["model_config"]["vision_config"]["spatial_merge_size"])

    prompt = _prompt_for([{"type": "video_url", "video_url": _gif_data_url(6)}])

    # Flatten to (token_ids, mm_token_type_ids), expanding each block to its pad run —
    # which is exactly what the engine does when it substitutes embeds for slots.
    token_ids: list[int] = []
    mm_types: list[int] = []
    grids: list[list[int]] = []
    for item in prompt:
        if isinstance(item, str):
            ids = tokenizer(item, add_special_tokens=False)["input_ids"]
            token_ids += ids
            mm_types += [0] * len(ids)
        elif isinstance(item, serve_data.ImageData):
            token_ids += [int(cfg["model_config"]["video_token_id"])] * item.embed_size
            mm_types += [2] * item.embed_size
            grids.append([1, item.grid_thw[1], item.grid_thw[2]])

    stub = types.SimpleNamespace()
    stub.config = types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=merge)
    )
    stub.get_vision_position_ids = types.MethodType(Qwen3_5Model.get_vision_position_ids, stub)
    stub.get_rope_index = types.MethodType(Qwen3_5Model.get_rope_index, stub)
    want_pos, want_delta = stub.get_rope_index(
        torch.tensor([token_ids]), torch.tensor([mm_types]), video_grid_thw=torch.tensor(grids)
    )

    from mlc_llm.op.mrope import VisionPositionMetadata, get_mrope_position_ids

    meta = VisionPositionMetadata(
        vision_start_token_id=int(cfg["model_config"]["vision_start_token_id"]),
        image_token_id=int(cfg["model_config"]["image_token_id"]),
        video_token_id=int(cfg["model_config"]["video_token_id"]),
        spatial_merge_size=merge,
        tokens_per_second=1.0,
    )
    got_pos, got_delta = get_mrope_position_ids(
        np.array([token_ids], dtype=np.int64), meta, video_grid_thw=np.asarray(grids)
    )
    assert np.array_equal(np.asarray(got_pos)[:, 0, :], want_pos.numpy()[:, 0, :])
    assert int(np.asarray(got_delta).reshape(-1)[0]) == int(want_delta.reshape(-1)[0])
    _ = monkeypatch


def test_frame_list_input_needs_no_decoder():
    """A list of per-frame image URLs is a video. This is the form that always works."""
    cfg = _config()
    tps = int(cfg["model_config"]["vision_config"]["temporal_patch_size"])
    urls = [_png_data_url(seed=i) for i in range(5)]
    prompt = _prompt_for([{"type": "video_url", "video_url": urls}])
    _texts, blocks = _split_blocks(prompt, cfg)
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import sample_frame_indices

    kept = len(sample_frame_indices(len(urls), source_fps=None))
    assert len(blocks) == -(-kept // tps)


def test_corrupt_container_raises_rather_than_half_decoding():
    """A clip that will not read must fail loudly, decoder present or not.

    The message differs by which is true — an `ftyp` box with no `moov` is a container
    PyAV rejects at `open`, and without PyAV it is the install line — but the contract
    that matters is the same either way: a `ValueError`, never a partial clip captioned
    confidently.
    """
    from mlc_llm.serve.data import _load_video_frames

    fake_mp4 = "data:video/mp4;base64," + base64.b64encode(
        b"\x00\x00\x00\x20ftypisom\x00\x00\x02\x00isomiso2avc1mp41" + b"\x00" * 64
    ).decode()
    with pytest.raises(ValueError, match=r"Could not decode this video"):
        _load_video_frames(fake_mp4)


# ─────────────────────────────────────────────────────────────────────────────
# Real containers, via PyAV
# ─────────────────────────────────────────────────────────────────────────────


def _ramp_frames(n: int, size=(64, 48)):
    """Frames whose colour says which index they are, in steps far above codec noise.

    A 20-level step per frame survives h264's yuv420p round trip (it lands within ~1),
    so an off-by-one in the lazy decoder is unmistakable rather than a judgement call.
    """
    frames = []
    for i in range(n):
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = i * 20
        arr[:, :, 1] = 255 - i * 20
        arr[:, :, 2] = i * 7
        frames.append(arr)
    return frames


def _container_data_url(frames, codec="libx264", fmt="mp4", pix_fmt="yuv420p", fps=10) -> str:
    """Encode `frames` into an in-memory container and hand it back as a data URL."""
    av = pytest.importorskip("av")

    buf = io.BytesIO()
    container = av.open(buf, mode="w", format=fmt)
    stream = container.add_stream(codec, rate=fps)
    stream.height, stream.width = frames[0].shape[:2]
    stream.pix_fmt = pix_fmt
    for arr in frames:
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format=pix_fmt)
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return f"data:video/{fmt};base64," + base64.b64encode(buf.getvalue()).decode()


def test_mp4_decodes_with_the_header_frame_count_and_fps():
    """The ordinary case: an mp4 whose header knows its length and rate."""
    pytest.importorskip("av")
    from mlc_llm.serve.data import _load_video_frames

    frames, source_fps = _load_video_frames(_container_data_url(_ramp_frames(6), fps=10))
    assert len(frames) == 6
    assert source_fps == pytest.approx(10.0)
    # Order is the thing to prove — the lazy decoder walks a cursor, so a drift would
    # show up as frame i carrying frame i±1's ramp value.
    for i in range(6):
        assert frames[i][:, :, 0].mean() == pytest.approx(i * 20, abs=2)


def test_only_the_sampled_frames_are_ever_decoded():
    """`len()` is the SOURCE count so sampling is right, but decoding is pay-per-index.

    This is the property that keeps a long clip off the heap: HF's `read_video_pyav`
    gets it by sampling before it decodes, and this gets it by decoding lazily. If the
    container path ever eagerly materializes, this test is what notices.
    """
    pytest.importorskip("av")
    from mlc_llm.serve.data import _LazyContainerFrames, _load_video_frames

    frames, _ = _load_video_frames(_container_data_url(_ramp_frames(12), fps=10))
    assert isinstance(frames, _LazyContainerFrames)
    assert len(frames) == 12
    # Ascending is the real access pattern (`np.linspace` is sorted); a backwards index
    # has to re-seek rather than fail, because nothing guarantees it never happens.
    assert frames[7][:, :, 0].mean() == pytest.approx(140, abs=2)
    assert frames[2][:, :, 0].mean() == pytest.approx(40, abs=2)
    with pytest.raises(IndexError):
        frames[12]  # noqa: B018


def test_a_header_with_no_frame_count_is_counted_by_decoding():
    """Fragmented MP4, some MKV, anything live-muxed: `stream.frames` is 0.

    There is no sampling without a total, so that branch decodes through once to count.
    A `nut`/`rawvideo` clip reports 0 the same way and is pixel-exact besides, so it
    doubles as the check that the eager path does not disturb the frames.
    """
    pytest.importorskip("av")
    from mlc_llm.serve.data import _LazyContainerFrames, _load_video_frames

    source = _ramp_frames(6)
    url = _container_data_url(source, codec="rawvideo", fmt="nut", pix_fmt="rgb24", fps=10)
    frames, source_fps = _load_video_frames(url)
    assert not isinstance(frames, _LazyContainerFrames)  # counted, so materialized
    assert len(frames) == 6
    assert source_fps == pytest.approx(10.0)
    for want, got in zip(source, frames):
        assert np.array_equal(want, got)


def test_a_truncated_container_raises_instead_of_returning_short():
    """`stream.frames` is a header value and can overstate a truncated file.

    Constructed by lying to `_LazyContainerFrames` about the total rather than by
    corrupting bytes, so the assertion is about the decoder's own guard and not about
    which way a particular demuxer happens to fail.
    """
    av = pytest.importorskip("av")
    from mlc_llm.serve.data import _LazyContainerFrames

    url = _container_data_url(_ramp_frames(4), fps=10)
    raw = base64.b64decode(url.split(",", 1)[1])
    frames = _LazyContainerFrames(av.open(io.BytesIO(raw)), total=9)
    assert frames[3] is not None
    with pytest.raises(ValueError, match="truncated"):
        frames[8]  # noqa: B018


def test_a_container_and_the_same_frames_as_a_list_agree():
    """The container path must feed the pipeline what the always-works path does.

    Lossless `rawvideo`, so the pixels are identical going in and any difference is the
    plumbing — sampling, ordering, the resize budget — rather than the codec. The frame
    list has no knowable fps and falls back to 24 while the container reports 10, so
    sampling is pinned with an explicit `num_frames` to hold that one variable still.
    """
    pytest.importorskip("av")
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import sample_frame_indices
    from mlc_llm.serve.data import _load_video_frames

    source = _ramp_frames(6)
    url = _container_data_url(source, codec="rawvideo", fmt="nut", pix_fmt="rgb24", fps=10)
    from_container, _ = _load_video_frames(url)
    from_list, list_fps = _load_video_frames([_array_data_url(a) for a in source])

    assert list_fps is None  # a frame list carries no rate; HF's 24 fallback applies
    assert len(from_container) == len(from_list)
    keep = sample_frame_indices(len(source), num_frames=4)
    for i in keep:
        assert np.array_equal(from_container[i], from_list[i])


def _array_data_url(arr) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_an_mp4_reaches_the_same_layout_a_frame_list_does():
    """End of the surface: a container in a `video_url` renders real vision blocks."""
    pytest.importorskip("av")
    cfg = _config()
    tps = int(cfg["model_config"]["vision_config"]["temporal_patch_size"])
    url = _container_data_url(_ramp_frames(6, size=(96, 64)), fps=10)

    prompt = _prompt_for([{"type": "video_url", "video_url": url}])
    _texts, blocks = _split_blocks(prompt, cfg)

    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import sample_frame_indices

    kept = len(sample_frame_indices(6, source_fps=10.0))
    assert len(blocks) == -(-kept // tps)
    assert all(b.grid_thw[0] == 1 for b in blocks)


def test_image_and_video_in_one_message():
    """A turn may carry both; the image is one block, the clip several."""
    cfg = _config()
    prompt = _prompt_for(
        [
            {"type": "text", "text": "Compare these."},
            {"type": "image_url", "image_url": _png_data_url()},
            {"type": "video_url", "video_url": _gif_data_url(4)},
        ]
    )
    _texts, blocks = _split_blocks(prompt, cfg)
    # One image block, then the clip's blocks — all with grid_t == 1, which is what lets
    # them share the ImageData path.
    assert len(blocks) >= 3
    assert all(b.grid_thw[0] == 1 for b in blocks)
