"""Qwen3.5-VL image preprocessor (Python-side, pure numpy).

Mirrors the deterministic prep that ``Qwen2VLImageProcessorFast`` performs and
the ``visual.fast_pos_embed_interpolate`` / ``visual.rot_pos_emb`` helpers in
``transformers.models.qwen3_5.modeling_qwen3_5``. Outputs the four tensors the
MLC ``image_embed`` spec entry expects:

  * ``pixel_values``        — shape ``(N, C·T·P·P)`` flattened patches
  * ``pos_embeds``          — shape ``(N, vision_hidden)`` interpolated learned pos embed
  * ``rotary_cos`` / ``sin``— shape ``(N, vision_head_dim)`` per-token vision rotary

plus ``image_grid_thw = (T, H, W)`` for the engine-side substitution path.

Stage 5a scope: math is staged here so the Stage 5b parity bench can call it
without pulling in TVM. The interpolation / rotary derivations were validated
end-to-end against HF in ``tests/multimodal/test_vit_parity.py`` (rel ≤ 1e-2
through 12 blocks, merger output PASS).
"""

from __future__ import annotations

import dataclasses
from typing import Tuple  # noqa: UP035

import numpy as np


# Qwen2VL image normalization (NOT ImageNet)
QWEN_IMAGE_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
QWEN_IMAGE_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)

# Qwen3-VL's own resize budget, from `preprocessor_config.json`'s
# ``size.shortest_edge`` / ``size.longest_edge``. It is NOT the Qwen2-VL constant that
# `smart_resize` defaults to — the ceiling is 16.7x higher (16777216 vs 1003520), so a
# large image that HF keeps at full grid would be silently downsampled by the Qwen2-VL
# default. Small images (the cat fixture is 645120 px) sit between both floors and both
# ceilings, which is why this never showed up in the parity gates.
QWEN3_VL_MIN_PIXELS = 65536
QWEN3_VL_MAX_PIXELS = 16777216

# Video has its **own** budget, in ``video_preprocessor_config.json`` rather than
# ``preprocessor_config.json``, and it is not the image one: the ceiling is 1.5x higher and
# the floor 16x lower. It is also spent on a *volume* — ``t_bar * h_bar * w_bar``, with
# ``t_bar`` the frame count padded up to ``temporal_patch_size`` — so the same frame that
# fits alone shrinks once there are more of them. Present in all three local snapshots.
QWEN3_VL_VIDEO_MIN_PIXELS = 4096
QWEN3_VL_VIDEO_MAX_PIXELS = 25165824


@dataclasses.dataclass
class Qwen3VLPreprocOutput:
    """Container for the four ``image_embed`` inputs + grid metadata."""

    pixel_values: np.ndarray  # (N, C*T*P*P) fp16
    pos_embeds: np.ndarray  # (N, hidden) fp16
    rotary_cos: np.ndarray  # (N, head_dim) fp16
    rotary_sin: np.ndarray  # (N, head_dim) fp16
    image_grid_thw: Tuple[int, int, int]  # noqa: UP006

    @property
    def num_patches(self) -> int:
        return self.pixel_values.shape[0]

    @property
    def grid_thw(self) -> Tuple[int, int, int]:  # noqa: UP006
        """Modality-neutral alias. Video fills the same field, and ``grid_t`` is then the
        number of temporal patches rather than 1."""
        return self.image_grid_thw

    def num_image_tokens(self, spatial_merge_size: int) -> int:
        """Number of post-merger LM tokens this image contributes."""
        return self.num_patches // (spatial_merge_size ** 2)

    def tokens_per_block(self, spatial_merge_size: int) -> int:
        """LM tokens in ONE vision block.

        For an image that is the whole thing. For a video it is per *temporal patch*:
        Qwen3.5 opens a fresh ``<|vision_start|>`` for each of the ``grid_t`` steps, so a
        clip contributes this many tokens ``grid_t`` times, not once — see
        `Qwen3VLProcessor.replace_video_token`, which loops ``video_grid_thw[0]``.
        """
        _grid_t, grid_h, grid_w = self.image_grid_thw
        return (grid_h * grid_w) // (spatial_merge_size ** 2)


def smart_resize(
    height: int,
    width: int,
    factor: int,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
) -> Tuple[int, int]:  # noqa: UP006
    """Round to multiples of ``factor`` while preserving aspect ratio and total pixel budget.

    Mirrors ``transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize``.
    """
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio must be < 200")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = ((height * width) / max_pixels) ** 0.5
        h_bar = max(factor, int(height / beta // factor) * factor)
        w_bar = max(factor, int(width / beta // factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = (min_pixels / (height * width)) ** 0.5
        h_bar = int(height * beta // factor + 1) * factor
        w_bar = int(width * beta // factor + 1) * factor
    return h_bar, w_bar


def smart_resize_video(
    num_frames: int,
    height: int,
    width: int,
    temporal_factor: int = 2,
    factor: int = 32,
    min_pixels: int = QWEN3_VL_VIDEO_MIN_PIXELS,
    max_pixels: int = QWEN3_VL_VIDEO_MAX_PIXELS,
) -> Tuple[int, int]:  # noqa: UP006
    """Video's resize rule. Mirrors ``qwen3_vl.video_processing_qwen3_vl.smart_resize``.

    Deliberately a separate function rather than a flag on `smart_resize`, because it is a
    different rule and not merely different constants:

    * the budget is spent on the **volume** ``t_bar * h_bar * w_bar``, where
      ``t_bar = ceil(num_frames / temporal_factor) * temporal_factor`` — so frame count
      shrinks each frame, and a still that survives at full size alone will not in a clip;
    * the over-budget branch uses ``floor`` and the under-budget branch ``ceil``, where the
      image rule uses truncation and a ``+ 1``. Same intent, different edges;
    * a side smaller than ``factor`` raises here instead of being clamped up to it.

    ``round`` is Python's banker's rounding, matching HF — ``round(48 / 32) == 2``, not 1.
    """
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            "absolute aspect ratio must be smaller than 200, got "
            f"{max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = -(-num_frames // temporal_factor) * temporal_factor

    if t_bar * h_bar * w_bar > max_pixels:
        beta = ((num_frames * height * width) / max_pixels) ** 0.5
        h_bar = max(factor, int(np.floor(height / beta / factor)) * factor)
        w_bar = max(factor, int(np.floor(width / beta / factor)) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = (min_pixels / (num_frames * height * width)) ** 0.5
        h_bar = int(np.ceil(height * beta / factor)) * factor
        w_bar = int(np.ceil(width * beta / factor)) * factor
    return int(h_bar), int(w_bar)


def _normalize_frames(frames_u8: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize ``(F, H, W, 3)`` uint8 to ``(F, 3, height, width)`` fp32, normalized.

    Match HF's ``Qwen2VLImageProcessorFast`` / ``BaseVideoProcessor``: BICUBIC with
    ``antialias=True``. ``PIL.Image.resize(BICUBIC)`` does **not** antialias on downscale
    and lands ~0.3 max-abs off post-normalize on the cat fixture.

    **It must be `torchvision.transforms.v2`, not v1.** Both expose `resize` with the same
    signature and they disagree on uint8 — up to 20 levels out of 255 on noisy frames —
    and `image_processing_utils_fast` / `video_processing_utils` both bind v2, so v1 is
    simply a different resampler. This cost real confusion: with v1 the video parity check
    was off by 1.6e-1 while the *image* one still passed, because the cat fixture's worst
    disagreement is about one quantisation level (2/255 = 7.8e-3) and the image tolerance
    is 1e-2. Against v2 both are exact.
    """
    import torch as _torch

    try:
        import torchvision.transforms.v2.functional as _tvF
    except ImportError:  # pragma: no cover - torchvision < 0.16
        import torchvision.transforms.functional as _tvF  # v1 resamples differently; see above

    chw = np.transpose(frames_u8, (0, 3, 1, 2))  # (F, 3, H, W)
    tensor = _torch.from_numpy(np.ascontiguousarray(chw))
    tensor = _tvF.resize(
        tensor, [height, width], interpolation=_tvF.InterpolationMode.BICUBIC, antialias=True
    ).to(_torch.float32)
    out = tensor.numpy() / 255.0
    return (out - QWEN_IMAGE_MEAN.reshape(1, 3, 1, 1)) / QWEN_IMAGE_STD.reshape(1, 3, 1, 1)


def _patchify(
    frames: np.ndarray,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    temporal_patch_size: int,
    patch_size: int,
    spatial_merge_size: int,
) -> np.ndarray:
    """``(grid_t * tps, 3, h, w)`` normalized frames -> ``(N, 3*tps*p*p)`` fp16 patches.

    Shared by the image and video paths because the layout is identical and getting it
    wrong is silent. The ``(C, tps)`` order is the part that bites: HF puts channel
    **before** temporal patch in the innermost tuple, so each flattened patch reads
    ``(C, tps, p, p)`` and the conv3d weight — loaded as ``(embed, C, tps, p, p)`` — walks
    it in the right order. Reversing the two gives a 0.3 max-abs deviation against HF that
    still produces fluent-looking text.
    """
    patches = frames.reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // spatial_merge_size,
        spatial_merge_size,
        patch_size,
        grid_w // spatial_merge_size,
        spatial_merge_size,
        patch_size,
    )
    # source axes: (grid_t=0, tps=1, C=2, gh/m=3, m_h=4, p_h=5, gw/m=6, m_w=7, p_w=8)
    patches = np.transpose(patches, (0, 3, 6, 4, 7, 2, 1, 5, 8))
    n = grid_t * grid_h * grid_w
    return patches.reshape(n, 3 * temporal_patch_size * patch_size * patch_size).astype(np.float16)


def preprocess_video(
    frames: np.ndarray,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    vision_hidden_size: int = 768,
    vision_num_heads: int = 12,
    num_position_embeddings: int = 2304,
    pos_embed_weight: np.ndarray = None,
    rope_theta: float = 10000.0,
    min_pixels: int = QWEN3_VL_VIDEO_MIN_PIXELS,
    max_pixels: int = QWEN3_VL_VIDEO_MAX_PIXELS,
) -> Qwen3VLPreprocOutput:
    """Preprocess already-decoded video frames. Mirrors ``Qwen3VLVideoProcessor``.

    Args:
        frames: ``(F, H, W, 3)`` uint8, **already sampled**. HF samples to ``fps=2`` bounded
            by ``[min_frames=4, max_frames=768]`` inside `sample_frames`, which needs
            container metadata; that belongs with frame decoding, not here.

    Returns a `Qwen3VLPreprocOutput` whose ``grid_thw`` is ``(grid_t, grid_h, grid_w)`` with
    ``grid_t = ceil(F / temporal_patch_size)``. **That ``grid_t`` is the number of vision
    blocks the prompt must open**, each carrying `tokens_per_block` tokens — not one block
    for the clip, and not one per raw frame.

    Frames are padded to a multiple of ``temporal_patch_size`` by repeating the **last**
    frame, exactly as HF does.
    """
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[3] != 3:
        raise ValueError(f"expected (F, H, W, 3) RGB frames, got {frames.shape}")
    if frames.shape[0] == 0:
        raise ValueError("a video needs at least one frame")

    num_frames, h0, w0 = frames.shape[:3]
    factor = patch_size * spatial_merge_size
    height, width = smart_resize_video(
        num_frames,
        h0,
        w0,
        temporal_factor=temporal_patch_size,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )

    normalized = _normalize_frames(frames, height, width)  # (F, 3, h, w)

    # Pad to a whole number of temporal patches by repeating the last frame — HF's
    # `patches[:, -1:].expand(...)`, not zero-padding and not dropping the tail.
    remainder = (-num_frames) % temporal_patch_size
    if remainder:
        normalized = np.concatenate(
            [normalized, np.repeat(normalized[-1:], remainder, axis=0)], axis=0
        )

    grid_t = normalized.shape[0] // temporal_patch_size
    grid_h, grid_w = height // patch_size, width // patch_size

    pixel_values = _patchify(
        normalized, grid_t, grid_h, grid_w, temporal_patch_size, patch_size, spatial_merge_size
    )
    # Both of these already tile over grid_t, so video needs nothing new from them.
    pos_embeds = _fast_pos_embed_interpolate(
        grid_thw=(grid_t, grid_h, grid_w),
        spatial_merge_size=spatial_merge_size,
        pos_embed_weight=pos_embed_weight,
        num_position_embeddings=num_position_embeddings,
    )
    rotary_cos, rotary_sin = _rot_pos_emb(
        grid_thw=(grid_t, grid_h, grid_w),
        spatial_merge_size=spatial_merge_size,
        vision_hidden_size=vision_hidden_size,
        vision_num_heads=vision_num_heads,
        rope_theta=rope_theta,
    )
    return Qwen3VLPreprocOutput(
        pixel_values=pixel_values,
        pos_embeds=pos_embeds.astype(np.float16),
        rotary_cos=rotary_cos.astype(np.float16),
        rotary_sin=rotary_sin.astype(np.float16),
        image_grid_thw=(grid_t, grid_h, grid_w),
    )


QWEN3_VL_VIDEO_FPS = 2.0
QWEN3_VL_VIDEO_MIN_FRAMES = 4
QWEN3_VL_VIDEO_MAX_FRAMES = 768


def sample_frame_indices(
    total_num_frames: int,
    source_fps: float | None = None,
    target_fps: float = QWEN3_VL_VIDEO_FPS,
    num_frames: int | None = None,
    min_frames: int = QWEN3_VL_VIDEO_MIN_FRAMES,
    max_frames: int = QWEN3_VL_VIDEO_MAX_FRAMES,
) -> "list[int]":
    """Which source frames to keep. Mirrors ``Qwen3VLVideoProcessor.sample_frames``.

    Returns indices into the *source* video, which is what `video_timestamps` needs — a
    label has to say when a frame happened, not where it landed after sampling.

    ``source_fps`` unknown falls back to 24, exactly as HF does (it warns and carries on;
    the labels are then wrong in the same way HF's are, which is better than being wrong
    differently). ``num_frames`` and ``target_fps`` are mutually exclusive, per HF.
    """
    if total_num_frames <= 0:
        raise ValueError(f"total_num_frames must be positive, got {total_num_frames}")
    if num_frames is not None and target_fps is not None and num_frames > 0:
        # HF raises when both are passed explicitly; here target_fps has a default, so an
        # explicit num_frames simply wins.
        target = num_frames
    elif target_fps is not None:
        fps = source_fps if source_fps else 24.0
        target = int(total_num_frames / fps * target_fps)
        target = min(max(target, min_frames), max_frames, total_num_frames)
    else:
        target = min(max(total_num_frames, min_frames), max_frames)
    return np.linspace(0, total_num_frames - 1, target).round().astype(int).tolist()


def video_timestamps(
    frame_indices: "list[int]",
    fps: float,
    temporal_patch_size: int = 2,
) -> "list[float]":
    """Seconds label for each temporal patch. Mirrors ``Qwen3VLProcessor._calculate_timestamps``.

    One label per patch, averaged over the frames in it, from the **source** frame indices
    (so they reflect real time even though sampling dropped frames). An odd tail repeats
    the last index, matching the last-frame padding `preprocess_video` applies to pixels.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    indices = list(frame_indices)
    if not indices:
        raise ValueError("a video needs at least one frame index")
    if len(indices) % temporal_patch_size != 0:
        indices.extend(
            indices[-1] for _ in range(temporal_patch_size - len(indices) % temporal_patch_size)
        )
    seconds = [idx / fps for idx in indices]
    return [
        (seconds[i] + seconds[i + temporal_patch_size - 1]) / 2
        for i in range(0, len(seconds), temporal_patch_size)
    ]


def format_timestamp(seconds: float) -> str:
    """HF's exact spelling — ``f"<{t:.1f} seconds>"``, tokenized as ordinary text."""
    return f"<{seconds:.1f} seconds>"


def split_temporal_blocks(pre: Qwen3VLPreprocOutput) -> "list[Qwen3VLPreprocOutput]":
    """One clip -> one `Qwen3VLPreprocOutput` per temporal patch, each with ``grid_t == 1``.

    This is what lets video reuse the image plumbing unchanged: Qwen3.5 wants ``grid_t``
    separate vision blocks anyway, and the tower **already** treats them separately —
    `get_vision_cu_seqlens` opens one attention window per temporal patch, so running a
    clip in one pass is bit-identical to running its patches one at a time (measured: 0.0
    difference on the 0.8B tower at ``grid_t = 3``). Each block therefore goes through
    `ImageData` / `Model::ImageEmbed` exactly as an image does.

    Split **after** `preprocess_video`, never by preprocessing patches individually: the
    resize budget is a function of the total frame count, so a patch preprocessed alone
    would be resized to a different grid than the same patch inside its clip.
    """
    grid_t, grid_h, grid_w = pre.image_grid_thw
    per_block = grid_h * grid_w
    blocks = []
    for step in range(grid_t):
        lo, hi = step * per_block, (step + 1) * per_block
        blocks.append(
            Qwen3VLPreprocOutput(
                pixel_values=pre.pixel_values[lo:hi],
                # pos_embeds / rotary are the same tile for every step (asserted in
                # tests/multimodal/test_video_preproc_parity.py), so this slice is the
                # block's own table rather than a coincidence.
                pos_embeds=pre.pos_embeds[lo:hi],
                rotary_cos=pre.rotary_cos[lo:hi],
                rotary_sin=pre.rotary_sin[lo:hi],
                image_grid_thw=(1, grid_h, grid_w),
            )
        )
    return blocks


def preprocess_image(
    rgb_image: np.ndarray,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
    vision_hidden_size: int = 768,
    vision_num_heads: int = 12,
    num_position_embeddings: int = 2304,
    pos_embed_weight: np.ndarray = None,  # (num_position_embeddings, vision_hidden_size)
    rope_theta: float = 10000.0,
    min_pixels: int = QWEN3_VL_MIN_PIXELS,
    max_pixels: int = QWEN3_VL_MAX_PIXELS,
) -> Qwen3VLPreprocOutput:
    """Single-image preprocessor. Defers learned-pos-embed lookup to the caller
    (pos_embed_weight comes from the loaded HF visual.pos_embed.weight).

    Args:
        rgb_image: ``(H, W, 3)`` uint8 array.
        pos_embed_weight: ``(num_position_embeddings, vision_hidden_size)`` fp16/fp32
            learned pos embed grid. The vision config defaults to 48×48 = 2304.
        min_pixels / max_pixels: the resize budget. Defaults are Qwen3-VL's, and
            serving overrides them from the shipped config so one number governs
            both — they live in ``preprocessor_config.json``, not ``config.json``,
            and getting them wrong changes the *token count* rather than raising.
    Returns:
        ``Qwen3VLPreprocOutput`` with all four tensors populated as fp16.
    """
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) RGB, got {rgb_image.shape}")
    h0, w0 = rgb_image.shape[:2]
    factor = patch_size * spatial_merge_size  # 32 for 0.8B
    h, w = smart_resize(h0, w0, factor, min_pixels=min_pixels, max_pixels=max_pixels)

    # (1, h0, w0, 3) so the frame path handles the resize + normalize; the image is then a
    # one-frame clip repeated to fill the temporal patch, which is what HF does too.
    img = _normalize_frames(rgb_image[None, ...], h, w)[0]  # (3, h, w)
    img_t = np.stack([img] * temporal_patch_size, axis=0)  # (T, 3, h, w)
    grid_t = 1
    grid_h = h // patch_size
    grid_w = w // patch_size

    pixel_values = _patchify(
        img_t, grid_t, grid_h, grid_w, temporal_patch_size, patch_size, spatial_merge_size
    )

    # ── pos_embed bilinear interpolation ───────────────────────────────────
    pos_embeds = _fast_pos_embed_interpolate(
        grid_thw=(grid_t, grid_h, grid_w),
        spatial_merge_size=spatial_merge_size,
        pos_embed_weight=pos_embed_weight,
        num_position_embeddings=num_position_embeddings,
    )

    # ── 1D rotary cos/sin per token ────────────────────────────────────────
    rotary_cos, rotary_sin = _rot_pos_emb(
        grid_thw=(grid_t, grid_h, grid_w),
        spatial_merge_size=spatial_merge_size,
        vision_hidden_size=vision_hidden_size,
        vision_num_heads=vision_num_heads,
        rope_theta=rope_theta,
    )

    return Qwen3VLPreprocOutput(
        pixel_values=pixel_values,
        pos_embeds=pos_embeds.astype(np.float16),
        rotary_cos=rotary_cos.astype(np.float16),
        rotary_sin=rotary_sin.astype(np.float16),
        image_grid_thw=(grid_t, grid_h, grid_w),
    )


def _fast_pos_embed_interpolate(
    grid_thw: Tuple[int, int, int],  # noqa: UP006
    spatial_merge_size: int,
    pos_embed_weight: np.ndarray,
    num_position_embeddings: int,
) -> np.ndarray:
    """Bilinear-interpolate the learned ``num_pos_embed × num_pos_embed`` grid
    onto the image's per-patch grid. Mirrors HF
    ``Qwen3_5VisionModel.fast_pos_embed_interpolate``.
    """
    if pos_embed_weight is None:
        raise ValueError("pos_embed_weight must be provided (loaded from HF visual.pos_embed.weight)")
    grid_t, grid_h, grid_w = grid_thw
    num_grid_per_side = int(num_position_embeddings ** 0.5)  # 48 for 0.8B
    # Per-token row/col coords on the learned grid
    h_idxs = np.linspace(0, num_grid_per_side - 1, grid_h, dtype=np.float32)
    w_idxs = np.linspace(0, num_grid_per_side - 1, grid_w, dtype=np.float32)

    h0 = np.floor(h_idxs).astype(np.int64)
    h1 = np.minimum(h0 + 1, num_grid_per_side - 1)
    w0 = np.floor(w_idxs).astype(np.int64)
    w1 = np.minimum(w0 + 1, num_grid_per_side - 1)
    dh = (h_idxs - h0).reshape(grid_h, 1)
    dw = (w_idxs - w0).reshape(1, grid_w)

    pe = pos_embed_weight.reshape(num_grid_per_side, num_grid_per_side, -1).astype(np.float32)
    # bilinear blend per-(row, col)
    out = (
        pe[h0[:, None], w0[None, :]] * (1 - dh)[:, :, None] * (1 - dw)[:, :, None]
        + pe[h0[:, None], w1[None, :]] * (1 - dh)[:, :, None] * dw[:, :, None]
        + pe[h1[:, None], w0[None, :]] * dh[:, :, None] * (1 - dw)[:, :, None]
        + pe[h1[:, None], w1[None, :]] * dh[:, :, None] * dw[:, :, None]
    )  # (grid_h, grid_w, hidden)
    # Repeat over temporal patches and apply the merger's row-major reorder.
    out = np.tile(out[None, ...], (grid_t, 1, 1, 1))  # (T, H, W, hidden)
    # Apply spatial-merge reordering: groups of spatial_merge_size × spatial_merge_size
    out = out.reshape(
        grid_t,
        grid_h // spatial_merge_size,
        spatial_merge_size,
        grid_w // spatial_merge_size,
        spatial_merge_size,
        -1,
    )
    out = np.transpose(out, (0, 1, 3, 2, 4, 5))
    out = out.reshape(grid_t * grid_h * grid_w, -1)
    return out


def _rot_pos_emb(
    grid_thw: Tuple[int, int, int],  # noqa: UP006
    spatial_merge_size: int,
    vision_hidden_size: int,
    vision_num_heads: int,
    rope_theta: float,
) -> Tuple[np.ndarray, np.ndarray]:  # noqa: UP006
    """Returns ``(cos, sin)`` of shape ``(N, head_dim)``.

    Mirrors HF ``Qwen3_5VisionModel.rot_pos_emb`` + the ``cos = cat([rope, rope], -1)``
    that the attention path applies before ``emb.cos()``. Algorithm:

    1. ``VisionRotaryEmbedding(dim=head_dim/2)`` builds ``inv_freq`` of len ``head_dim/4``.
    2. ``freqs[g, j] = g * inv_freq[j]``  (shape ``(max_grid, head_dim/4)``).
    3. Per-token ``pos_ids = (h_coord, w_coord)`` after spatial-merge reorder.
    4. ``rope = freqs[pos_ids].flatten(1)``  → shape ``(N, head_dim/2)``.
    5. ``emb = cat([rope, rope], -1)``      → shape ``(N, head_dim)``.
    6. ``cos = emb.cos(); sin = emb.sin()``.

    **Stage 5b TODO:** verify bit-exact vs ``visual.rot_pos_emb`` on the cat
    fixture before pinning.
    """
    grid_t, grid_h, grid_w = grid_thw
    head_dim = vision_hidden_size // vision_num_heads  # 64 for 0.8B
    half = head_dim // 2  # 32 — VisionRotaryEmbedding(dim=half)
    inv_freq_len = half // 2  # 16 — len of inv_freq
    inv_freq = 1.0 / (
        rope_theta ** (np.arange(0, half, 2, dtype=np.float32) / float(half))
    )
    assert inv_freq.shape == (inv_freq_len,)

    # Per-position (h, w) coordinates with spatial-merge reorder.
    h_pos = np.arange(grid_h).reshape(grid_h, 1).repeat(grid_w, axis=1)
    w_pos = np.arange(grid_w).reshape(1, grid_w).repeat(grid_h, axis=0)
    h_pos = (
        h_pos.reshape(
            grid_h // spatial_merge_size, spatial_merge_size,
            grid_w // spatial_merge_size, spatial_merge_size,
        )
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )
    w_pos = (
        w_pos.reshape(
            grid_h // spatial_merge_size, spatial_merge_size,
            grid_w // spatial_merge_size, spatial_merge_size,
        )
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )
    # pos_ids: (N_per_t, 2) → (N_per_t, 2, inv_freq_len) after gather.
    pos_ids = np.stack([h_pos, w_pos], axis=-1)  # (N_per_t, 2)
    # Build freqs over [0, max_grid) for arbitrary index.
    max_grid = max(grid_h, grid_w)
    freqs = np.outer(np.arange(max_grid, dtype=np.float32), inv_freq)  # (max_grid, inv_freq_len)
    rope = freqs[pos_ids]  # (N_per_t, 2, inv_freq_len)
    rope = rope.reshape(pos_ids.shape[0], 2 * inv_freq_len)  # (N_per_t, head_dim/2)
    rope = np.tile(rope, (grid_t, 1))  # (N_per_t * grid_t, head_dim/2)
    emb = np.concatenate([rope, rope], axis=-1)  # (N, head_dim)
    cos = np.cos(emb).astype(np.float32)
    sin = np.sin(emb).astype(np.float32)
    return cos, sin
