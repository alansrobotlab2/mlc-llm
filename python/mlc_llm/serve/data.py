"""Classes denoting multi-modality data used in MLC LLM serving"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple  # noqa: UP035

import tvm
import tvm_ffi
from tvm.runtime import Object, Tensor

from . import _ffi_api

# Vision models whose token count depends on the image (dynamic resolution), so the
# preprocessor has to run at request-admission time rather than in the engine.
QWEN3_VL_MODEL_TYPES = ("qwen3_5_vl", "qwen3_5_moe_vl")

_POS_EMBED_CACHE: Dict[str, "object"] = {}  # noqa: UP006


def _load_qwen3_vl_pos_embed(config: Dict):  # noqa: UP006
    """The learned `visual.pos_embed.weight` grid, read once per model directory.

    `preprocess_image` interpolates this (2304, vision_hidden) grid onto the image's
    own patch grid on the host, so the weight is needed outside the compiled model.
    It comes from the model's converted params, not from HuggingFace — that keeps
    serving on exactly the weights the lib was built with.
    """
    import numpy as np

    model_dir = config.get("_model_dir")
    if model_dir is None:
        raise ValueError(
            "Serving a dynamic-resolution vision model needs the model directory on the "
            "config (key `_model_dir`) to load `visual.pos_embed.weight`."
        )
    if model_dir in _POS_EMBED_CACHE:
        return _POS_EMBED_CACHE[model_dir]

    from tvm.contrib import tvmjs

    params, _meta = tvmjs.load_tensor_cache(model_dir, tvm.cpu())
    key = "visual.pos_embed.weight"
    if key not in params:
        raise KeyError(
            f"{key!r} not found in the converted params at {model_dir}. "
            "Was this model converted with a VL model type?"
        )
    weight = np.asarray(params[key].numpy(), dtype=np.float32)
    _POS_EMBED_CACHE[model_dir] = weight
    return weight


@tvm_ffi.register_object("mlc.serve.Data")
class Data(Object):
    """The base class of multi-modality data (text, tokens, embedding, etc)."""

    def __init__(self):
        pass


@tvm_ffi.register_object("mlc.serve.TextData")
class TextData(Data):
    """The class of text data, containing a text string.

    Parameters
    ----------
    text : str
        The text string.
    """

    def __init__(self, text: str):
        self.__init_handle_by_constructor__(_ffi_api.TextData, text)

    @property
    def text(self) -> str:
        """The text data in `str`."""
        return str(_ffi_api.TextDataGetTextString(self))

    def __str__(self) -> str:
        return self.text


@tvm_ffi.register_object("mlc.serve.TokenData")
class TokenData(Data):
    """The class of token data, containing a list of token ids.

    Parameters
    ----------
    token_ids : List[int]
        The list of token ids.
    """

    def __init__(self, token_ids: List[int]):  # noqa: UP006
        self.__init_handle_by_constructor__(_ffi_api.TokenData, *token_ids)

    @property
    def token_ids(self) -> List[int]:  # noqa: UP006
        """Return the token ids of the TokenData."""
        return list(_ffi_api.TokenDataGetTokenIds(self))


# mypy: disable-error-code="attr-defined"
@tvm_ffi.register_object("mlc.serve.ImageData")
class ImageData(Data):
    """The class of image data.

    Two shapes of vision model are supported, distinguished by whether ``aux`` is given:

    * **Fixed-resolution** (llava, phi3_v) — ``image`` is raw NHWC pixels and
      ``embed_size`` is a constant of the architecture. The engine derives resize and
      crop shapes from the model type.
    * **Dynamic-resolution** (Qwen3-VL) — ``image`` is the flattened patch tensor
      ``pixel_values (N, C*T*P*P)`` and ``aux`` is
      ``(pos_embeds, rotary_cos, rotary_sin)``. There is no single resize shape, so
      ``embed_size`` is ``N // spatial_merge_size**2`` and depends on the image.

    Parameters
    ----------
    image : tvm.runtime.Tensor
        Raw pixels, or ``pixel_values`` for a dynamic-resolution model.
    embed_size : int
        Number of LM token slots this image occupies.
    aux : Optional[Tuple[Tensor, Tensor, Tensor]]
        ``(pos_embeds, rotary_cos, rotary_sin)`` for a dynamic-resolution model.
    grid_thw : Optional[Tuple[int, int, int]]
        The ``(t, h, w)`` patch grid the image resolved to. Required alongside ``aux``:
        mRoPE advances its H and W position axes by the grid's own height and width, which
        ``embed_size`` does not determine.
    """

    def __init__(
        self,
        image: Tensor,
        embed_size: int,
        aux: Optional[Tuple[Tensor, Tensor, Tensor]] = None,  # noqa: UP006,UP007
        grid_thw: Optional[Tuple[int, int, int]] = None,  # noqa: UP006,UP007
    ):
        # No Python-side attribute: tvm_ffi's Object uses __slots__, so the old
        # `self.embed_size = embed_size` raised AttributeError on *every*
        # construction — this path simply had no caller that reached it. The value
        # lives on the C++ node and is read back through FFI.
        if aux is None:
            self.__init_handle_by_constructor__(_ffi_api.ImageData, image, embed_size)
        else:
            if grid_thw is None:
                raise ValueError("A dynamic-resolution ImageData must carry grid_thw with aux.")
            self.__init_handle_by_constructor__(
                _ffi_api.ImageDataWithAux,
                image,
                list(aux),
                [int(dim) for dim in grid_thw],
                embed_size,
            )

    @property
    def image(self) -> Tensor:
        """Return the image data."""
        return _ffi_api.ImageDataGetImage(self)

    @property
    def aux(self) -> List[Tensor]:  # noqa: UP006
        """Preprocessed extras, or an empty list for a fixed-resolution model."""
        return list(_ffi_api.ImageDataGetAux(self))

    @property
    def grid_thw(self) -> Optional[Tuple[int, int, int]]:  # noqa: UP006,UP007
        """The ``(t, h, w)`` patch grid, or None for a fixed-resolution model."""
        dims = list(_ffi_api.ImageDataGetGridTHW(self))
        if not dims:
            return None
        return (int(dims[0]), int(dims[1]), int(dims[2]))

    @property
    def embed_size(self) -> int:
        """Number of LM token slots this image occupies."""
        return int(_ffi_api.ImageDataGetEmbedSize(self))

    def __len__(self):
        return self.embed_size

    @staticmethod
    def from_url(url: str, config: Dict) -> "ImageData":  # noqa: UP006
        """Get the image from the given URL, process and return the image tensor as TVM Tensor."""

        import base64
        from io import BytesIO

        import numpy as np
        import requests
        from PIL import Image

        if url.startswith("data:image"):
            # The image is encoded in base64 format
            base64_image = url.split(",")[1]
            image_data = base64.b64decode(base64_image)
            image_tensor = Image.open(BytesIO(image_data)).convert("RGB")
        elif url.startswith("http"):
            response = requests.get(url, timeout=5)
            image_tensor = Image.open(BytesIO(response.content)).convert("RGB")
        else:
            raise ValueError(f"Unsupported image URL format: {url}")

        if config["model_type"] in QWEN3_VL_MODEL_TYPES:
            return ImageData._from_pil_qwen3_vl(image_tensor, config)

        # image_embed_size = ImageData.get_embed_size(config)
        # TODO: fix these hard-coded values for phi3.5-vision and llava
        image_embed_size = 576
        if config["model_type"] == "phi3_v":
            image_embed_size = 1921
        image_tensor = np.expand_dims(image_tensor, axis=0)  # HWC -> NHWC
        image_features = tvm.runtime.tensor(image_tensor)
        image_data = ImageData(image_features, image_embed_size)
        return image_data

    @staticmethod
    def _from_pil_qwen3_vl(image, config: Dict) -> "ImageData":  # noqa: UP006
        """Run the Qwen3-VL preprocessor and carry its four tensors.

        Dynamic resolution means the token count is not a constant of the
        architecture — it is ``num_patches // spatial_merge_size**2`` after
        ``smart_resize``, so it can only be known once the image has been processed.
        That is why this runs here, at request-admission time, rather than in the
        engine: the chat template needs the count to emit the right number of
        ``<|image_pad|>`` tokens, and the C++ side needs it for ``GetLength``.

        The math lives in ``qwen3_5_vl_image.preprocess_image`` and is shared with the
        parity gate, so serving and validation cannot drift apart.
        """
        import numpy as np

        from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import (
            QWEN3_VL_MAX_PIXELS,
            QWEN3_VL_MIN_PIXELS,
            preprocess_image,
        )

        vision_cfg = config["model_config"]["vision_config"]
        pos_embed_weight = _load_qwen3_vl_pos_embed(config)
        pre = preprocess_image(
            np.asarray(image, dtype=np.uint8),
            pos_embed_weight=pos_embed_weight,
            patch_size=int(vision_cfg["patch_size"]),
            temporal_patch_size=int(vision_cfg["temporal_patch_size"]),
            spatial_merge_size=int(vision_cfg["spatial_merge_size"]),
            vision_hidden_size=int(vision_cfg["hidden_size"]),
            vision_num_heads=int(vision_cfg["num_heads"]),
            num_position_embeddings=int(vision_cfg.get("num_position_embeddings", 2304)),
            # `gen_config` stamps these from `preprocessor_config.json`; a config built
            # before that existed falls back to the same values it would have used.
            min_pixels=int(vision_cfg.get("min_pixels", QWEN3_VL_MIN_PIXELS)),
            max_pixels=int(vision_cfg.get("max_pixels", QWEN3_VL_MAX_PIXELS)),
        )
        embed_size = pre.num_image_tokens(int(vision_cfg["spatial_merge_size"]))
        return ImageData(
            tvm.runtime.tensor(pre.pixel_values),
            embed_size,
            aux=(
                tvm.runtime.tensor(pre.pos_embeds),
                tvm.runtime.tensor(pre.rotary_cos),
                tvm.runtime.tensor(pre.rotary_sin),
            ),
            grid_thw=pre.image_grid_thw,
        )

    @staticmethod
    def video_from_url(url, config: Dict) -> "List[Tuple[str, ImageData]]":  # noqa: UP006
        """Expand a video into ``(timestamp_text, ImageData)`` — one pair per temporal patch.

        Qwen3.5 does not have a video *block*: it emits a timestamp and a fresh
        ``<|vision_start|>`` for every temporal patch (a pair of frames), so a clip is N
        vision blocks interleaved with text. Those blocks are ordinary `ImageData` because
        the tower treats them as such — `get_vision_cu_seqlens` opens one attention window
        per patch, and running a clip in one pass is bit-identical to running its patches
        separately (measured 0.0 on the 0.8B tower). Nothing about video reaches C++.

        ``url`` is either a single URL naming a multi-frame file, or a list of per-frame
        image URLs. Preprocessing happens once for the whole clip and is split afterwards:
        the resize budget depends on the total frame count, so a patch preprocessed alone
        would land on a different grid.
        """
        import numpy as np

        from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import (
            QWEN3_VL_VIDEO_MAX_PIXELS,
            QWEN3_VL_VIDEO_MIN_PIXELS,
            format_timestamp,
            preprocess_video,
            sample_frame_indices,
            split_temporal_blocks,
            video_timestamps,
        )

        if config["model_type"] not in QWEN3_VL_MODEL_TYPES:
            raise ValueError(
                f"video input is only supported for {QWEN3_VL_MODEL_TYPES}, "
                f"not {config['model_type']!r}"
            )

        all_frames, source_fps = _load_video_frames(url)
        keep = sample_frame_indices(len(all_frames), source_fps=source_fps)
        frames = np.stack([all_frames[i] for i in keep])

        vision_cfg = config["model_config"]["vision_config"]
        merge = int(vision_cfg["spatial_merge_size"])
        tps = int(vision_cfg["temporal_patch_size"])
        pre = preprocess_video(
            frames,
            pos_embed_weight=_load_qwen3_vl_pos_embed(config),
            patch_size=int(vision_cfg["patch_size"]),
            temporal_patch_size=tps,
            spatial_merge_size=merge,
            vision_hidden_size=int(vision_cfg["hidden_size"]),
            vision_num_heads=int(vision_cfg["num_heads"]),
            num_position_embeddings=int(vision_cfg.get("num_position_embeddings", 2304)),
            # Video's own budget — not the image one. `gen_config` stamps these from
            # `video_preprocessor_config.json`.
            min_pixels=int(vision_cfg.get("video_min_pixels", QWEN3_VL_VIDEO_MIN_PIXELS)),
            max_pixels=int(vision_cfg.get("video_max_pixels", QWEN3_VL_VIDEO_MAX_PIXELS)),
        )

        blocks = split_temporal_blocks(pre)
        stamps = video_timestamps(keep, source_fps if source_fps else 24.0, tps)
        if len(stamps) != len(blocks):  # pragma: no cover - both derive from the same count
            raise AssertionError(
                f"{len(stamps)} timestamps for {len(blocks)} temporal patches"
            )

        out: List[Tuple[str, ImageData]] = []  # noqa: UP006
        for stamp, block in zip(stamps, blocks):
            out.append(
                (
                    format_timestamp(stamp),
                    ImageData(
                        tvm.runtime.tensor(block.pixel_values),
                        block.tokens_per_block(merge),
                        aux=(
                            tvm.runtime.tensor(block.pos_embeds),
                            tvm.runtime.tensor(block.rotary_cos),
                            tvm.runtime.tensor(block.rotary_sin),
                        ),
                        grid_thw=block.image_grid_thw,
                    ),
                )
            )
        return out

    @staticmethod
    def get_embed_size(config: Dict) -> int:  # noqa: UP006
        """Get the image embedding size from the model config file."""
        image_size = config["model_config"]["vision_config"]["image_size"]
        patch_size = config["model_config"]["vision_config"]["patch_size"]
        embed_size = (image_size // patch_size) ** 2
        return embed_size

    @staticmethod
    def get_input_size(config: Dict) -> int:  # noqa: UP006
        """Get the image input size from the model config file."""
        image_size = config["model_config"]["vision_config"]["image_size"]
        return image_size


def _open_url_bytes(url: str) -> bytes:
    """Bytes behind a `data:` or `http(s)` URL — the same two forms images accept."""
    import base64
    from io import BytesIO

    import requests

    if url.startswith("data:"):
        return base64.b64decode(url.split(",", 1)[1])
    if url.startswith("http"):
        return BytesIO(requests.get(url, timeout=10).content).getvalue()
    raise ValueError(f"Unsupported video URL format: {url}")


class _LazyContainerFrames:
    """A decoded container's frames, materialized only where they are indexed.

    ``len()`` is the container's **source** frame count, which is what
    `sample_frame_indices` has to see — it samples at the source fps, and
    `video_timestamps` then labels patches by source index. `__getitem__` decodes only
    the frames sampling actually kept, so a long clip never lands on the heap whole:
    HF's `read_video_pyav` gets the same property by sampling before it decodes, and
    this reaches it without changing `_load_video_frames`'s ``(frames, fps)`` contract.

    Indexing is expected to be ascending — `np.linspace` output is sorted — so decode is
    a single forward pass with a cursor. A backwards index re-seeks rather than failing.
    """

    def __init__(self, container, total: int):
        self._container = container
        self._total = total
        self._decoder = None
        self._cursor = -1
        self._frame = None

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, index: int):
        import numpy as np

        if index < 0:
            index += self._total
        if not 0 <= index < self._total:
            raise IndexError(f"frame {index} of {self._total}")
        if self._decoder is None or index < self._cursor:
            self._container.seek(0)
            self._decoder = self._container.decode(video=0)
            self._cursor = -1
        while self._cursor < index:
            try:
                self._frame = next(self._decoder)
            except StopIteration as exc:
                # `stream.frames` is a header count and can overstate a truncated file.
                raise ValueError(
                    f"video ended at frame {self._cursor + 1} but its header claims "
                    f"{self._total}; the file is truncated. Refusing to caption a "
                    "partial clip."
                ) from exc
            self._cursor += 1
        return np.asarray(self._frame.to_ndarray(format="rgb24"), dtype=np.uint8)


def _decode_container(raw: bytes) -> "Tuple[object, Optional[float]]":  # noqa: UP006,UP037
    """A real container (mp4/mkv/webm/…) through PyAV, as ``(frames, source_fps)``.

    Frame count and fps come from the stream header, so sampling is decided before any
    decoding happens and only the kept frames are ever decoded (`_LazyContainerFrames`).
    Streams whose header carries no frame count — fragmented MP4, some MKV, anything
    live-muxed — report 0, and there is no way to sample without a total, so those are
    counted by decoding through once.
    """
    from io import BytesIO

    try:
        import av
    except ImportError as exc:
        raise ValueError(
            "Could not decode this video. PIL handles animated GIF/WebP/APNG and a list "
            "of per-frame image URLs; a real container (mp4/mkv/webm) needs a decoder — "
            "`pip install av` — and no fallback is attempted so a partial decode cannot "
            "be mistaken for the whole clip."
        ) from exc

    import numpy as np

    try:
        container = av.open(BytesIO(raw))
        stream = container.streams.video[0]
    except Exception as exc:  # noqa: BLE001 - av raises its own error hierarchy
        raise ValueError(
            f"Could not decode this video: {exc}. It is neither an animated image PIL "
            "can read nor a container PyAV can open."
        ) from exc

    # `average_rate` is a Fraction, or None on a stream with no declared rate. None
    # propagates to HF's 24 fallback in `sample_frame_indices`, same as an animated
    # image with no per-frame duration.
    source_fps = float(stream.average_rate) if stream.average_rate else None
    total = int(stream.frames or 0)
    if total > 0:
        return _LazyContainerFrames(container, total), source_fps

    frames = [
        np.asarray(frame.to_ndarray(format="rgb24"), dtype=np.uint8)
        for frame in container.decode(video=0)
    ]
    if not frames:
        raise ValueError("this container decoded to zero frames")
    return frames, source_fps


def _load_video_frames(url) -> "Tuple[object, Optional[float]]":  # noqa: UP006,UP037
    """Decode a video into ``(frames, source_fps)``, frames as ``(H, W, 3)`` uint8 arrays.

    Four input forms:

    * a **list** of image URLs — pre-sampled frames, the form HF also accepts. No fps is
      knowable, so timestamps fall back to HF's 24.
    * a **multi-frame image** (animated GIF / WebP / APNG) — PIL iterates these natively,
      and the per-frame ``duration`` gives a real fps.
    * a single still image — one frame, which is legal and becomes one temporal patch.
    * a **real container** (mp4/mkv/webm/…) via PyAV, if it is installed.

    PIL is tried first, so every form that worked before a decoder was present still
    takes exactly the path it did. Nothing falls back silently: a container that will not
    decode raises, because decoding half a video and captioning it confidently is worse
    than an error.

    The returned ``frames`` is a sequence, not necessarily a list — the container path
    returns a lazy one whose ``len()`` is the source frame count but which only decodes
    what is indexed. Callers may index it and take its length; they may not assume list.
    """
    from io import BytesIO

    import numpy as np
    from PIL import Image, ImageSequence

    if isinstance(url, (list, tuple)):
        frames = []
        for item in url:
            frames.append(
                np.asarray(
                    Image.open(BytesIO(_open_url_bytes(item))).convert("RGB"), dtype=np.uint8
                )
            )
        if not frames:
            raise ValueError("a video needs at least one frame")
        return frames, None

    raw = _open_url_bytes(url)
    try:
        image = Image.open(BytesIO(raw))
    except Exception:  # noqa: BLE001 - PIL raises several unrelated types
        return _decode_container(raw)

    frames = [
        np.asarray(frame.convert("RGB"), dtype=np.uint8)
        for frame in ImageSequence.Iterator(image)
    ]
    # `duration` is per-frame milliseconds on animated formats; absent on a still.
    duration_ms = image.info.get("duration")
    source_fps = 1000.0 / duration_ms if duration_ms else None
    return frames, source_fps


@dataclass
class SingleRequestStreamOutput:
    """The request stream output of a single request.

    Attributes
    ----------
    delta_token_ids : List[int]
        The new generated tokens since the last callback invocation
        for the input request.

    delta_logprob_json_strs : Optional[List[str]]
        The logprobs JSON strings of the new generated tokens
        since last invocation.

    finish_reason : Optional[str]
        The finish reason of the request when it is finished,
        of None if the request has not finished yet.
    """

    delta_token_ids: List[int]  # noqa: UP006
    delta_logprob_json_strs: Optional[List[str]]  # noqa: UP006
    finish_reason: Optional[str]
    request_final_usage_json_str: Optional[str]
    extra_prefix_string: str


@tvm_ffi.register_object("mlc.serve.RequestStreamOutput")
class RequestStreamOutput(Object):
    """The generated delta request output that is streamed back
    through callback stream function.
    It contains four fields (in order):

    request_id : str
        The id of the request that the function is invoked for.

    stream_outputs : List[SingleRequestStreamOutput]
        The output instances, one for a request.

    Note
    ----
    We do not provide constructor, since in practice only C++ side
    instantiates this class.
    """

    def unpack(self) -> Tuple[str, List[SingleRequestStreamOutput]]:  # noqa: UP006
        """Return the fields of the delta output in a tuple.

        Returns
        -------
        request_id : str
            The id of the request that the function is invoked for.

        stream_outputs : List[SingleRequestStreamOutput]
            The output instances, one for a request.
        """
        fields = _ffi_api.RequestStreamOutputUnpack(self)
        request_final_usage_json_str = fields[4]
        request_id = str(fields[0])
        if request_final_usage_json_str is not None:
            return (
                request_id,
                [SingleRequestStreamOutput([], None, None, request_final_usage_json_str, "")],
            )

        stream_outputs = []
        for i, (delta_token_ids, finish_reason, extra_prefix_string) in enumerate(
            zip(fields[1], fields[3], fields[5])
        ):
            delta_logprob_json_strs = (
                [str(logprob_json_str) for logprob_json_str in fields[2][i]]
                if fields[2] is not None
                else None
            )
            stream_outputs.append(
                SingleRequestStreamOutput(
                    delta_token_ids=list(delta_token_ids),
                    delta_logprob_json_strs=delta_logprob_json_strs,
                    finish_reason=str(finish_reason) if finish_reason is not None else None,
                    request_final_usage_json_str=None,
                    extra_prefix_string=str(extra_prefix_string),
                )
            )
        return request_id, stream_outputs
