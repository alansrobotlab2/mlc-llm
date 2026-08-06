"""The `qwen3_5_vl` conversation template's rendered prompt structure.

The thing under test is where the vision markers land relative to the image, because
that placement is load-bearing rather than cosmetic: mRoPE locates images by a
`<|vision_start|>` immediately followed by an image token, so a template that emits
the marker in the wrong place does not raise — it lays the image out as plain text and
decodes into something plausible.

No weights and no GPU: `ImageData.from_url` is stubbed with the fixed-resolution form
of `ImageData`, which needs only a tensor and a slot count. What is being checked is
the surrounding string, not the pixels.
"""

import numpy as np
import pytest
import tvm

from mlc_llm.conversation_template import ConvTemplateRegistry
from mlc_llm.serve import data

CONFIG = {"model_type": "qwen3_5_vl", "model_config": {}}
EMBED_SIZE = 4


@pytest.fixture(name="stub_image")
def _stub_image(monkeypatch):
    """Replace image loading with a 1x1 pixel stub that occupies EMBED_SIZE slots."""
    image = data.ImageData(
        tvm.runtime.tensor(np.zeros((1, 1, 1, 3), dtype=np.uint8)), EMBED_SIZE
    )
    monkeypatch.setattr(data.ImageData, "from_url", staticmethod(lambda url, config: image))
    return image


def _conversation(template_name):
    # The registry hands back its own object, so appending messages to it would leak
    # into every later test. The engine deep-copies per request for the same reason.
    return ConvTemplateRegistry.get_conv_template(template_name).model_copy(deep=True)


def _render(template_name, content, stub_image):
    conversation = _conversation(template_name)
    conversation.messages.append(("user", content))
    conversation.messages.append(("assistant", None))
    return conversation.as_prompt(CONFIG)


IMAGE_PART = {"type": "image_url", "image_url": "https://example.com/cat.jpeg"}
TEXT_PART = {"type": "text", "text": "What animal is this?"}


@pytest.mark.parametrize("template_name", ["qwen3_5_vl", "qwen3_5_vl_nothink"])
def test_image_is_bracketed_by_the_vision_markers(template_name, stub_image):
    prompt = _render(template_name, [IMAGE_PART, TEXT_PART], stub_image)

    # Three segments: everything up to the image, the image, everything after.
    assert len(prompt) == 3, prompt
    assert prompt[1] is stub_image
    assert prompt[0].endswith("<|vision_start|>")
    assert prompt[2].startswith("<|vision_end|>")

    # The pad tokens are deliberately absent — the engine expands the ImageData to
    # `embed_size` slots itself, so emitting them literally would double-count.
    assert "<|image_pad|>" not in prompt[0] + prompt[2]

    # No separator sneaks between the marker and the image on either side.
    assert prompt[0].endswith("<|im_start|>user\n<|vision_start|>")
    assert prompt[2].startswith("<|vision_end|>What animal is this?<|im_end|>\n")


def test_text_before_image_keeps_the_marker_adjacent(stub_image):
    prompt = _render("qwen3_5_vl", [TEXT_PART, IMAGE_PART], stub_image)

    assert len(prompt) == 3, prompt
    assert prompt[1] is stub_image
    assert prompt[0] == "".join(
        [
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n",
            "<|im_start|>user\nWhat animal is this?<|vision_start|>",
        ]
    )
    assert prompt[2] == "<|vision_end|><|im_end|>\n<|im_start|>assistant\n<think>\n"


def test_two_images_each_get_their_own_marker(stub_image):
    prompt = _render("qwen3_5_vl", [IMAGE_PART, IMAGE_PART, TEXT_PART], stub_image)

    images = [i for i, part in enumerate(prompt) if isinstance(part, data.ImageData)]
    assert len(images) == 2, prompt
    for i in images:
        assert prompt[i - 1].endswith("<|vision_start|>")
        assert prompt[i + 1].startswith("<|vision_end|>")


def test_text_only_prompt_is_unchanged_by_the_vl_template():
    conversation = _conversation("qwen3_5_vl")
    text_only = _conversation("qwen3_5")
    for conv in (conversation, text_only):
        conv.messages.append(("user", "Hello."))
        conv.messages.append(("assistant", None))
    assert conversation.as_prompt(CONFIG) == text_only.as_prompt(CONFIG)


def test_llava_image_rendering_is_not_disturbed(stub_image):
    """The prefix/suffix default reproduces the previous unconditional newline."""
    prompt = _render("llava", [IMAGE_PART, TEXT_PART], stub_image)

    assert prompt[1] is stub_image
    assert not prompt[0].endswith("<|vision_start|>")
    assert prompt[2].startswith("\n")
