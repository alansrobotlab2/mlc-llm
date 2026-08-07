"""`--model-type auto` on a VL checkpoint must not silently drop the vision tower.

Qwen3.5/3.6 VL checkpoints declare `"model_type": "qwen3_5"` / `"qwen3_5_moe"` in their
own config.json even though they carry a `vision_config` — upstream has no distinct name
for the multimodal variant. Auto-detection reads that verbatim, resolves to the text-only
model, and the loader then never asks for a single `model.visual.*` tensor. No error, no
missing-weight report: you get a model that reads text and cannot see.

That is how the 35B was first compiled in this tree, dropping 333 tensors, and it went
unnoticed until the vision tower was gated against HF. These tests pin the warning that
makes it visible, and — just as importantly — pin that it stays quiet when the caller has
actually chosen.
"""

from __future__ import annotations

import json

import pytest

from mlc_llm.support import auto_config


def _config(tmp_path, model_type, *, vision: bool, nested: bool = False):
    cfg = {"model_type": model_type, "hidden_size": 8}
    if vision:
        block = {"vision_config": {"hidden_size": 4, "patch_size": 14}}
        cfg.update({"model_config": block} if nested else block)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("declared", "vision_variant"),
    [("qwen3_5", "qwen3_5_vl"), ("qwen3_5_moe", "qwen3_5_moe_vl")],
)
def test_auto_on_a_vl_checkpoint_warns_and_names_the_override(tmp_path, caplog, declared, vision_variant):
    path = _config(tmp_path, declared, vision=True)
    with caplog.at_level("WARNING"):
        model = auto_config.detect_model_type("auto", path)
    # Behaviour is unchanged -- it still resolves to what config.json said. The warning is
    # the whole fix; silently overriding would break anyone who wants text-only.
    assert model.name == declared
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert vision_variant in message
    assert "DROPPED" in message


def test_the_vision_config_may_be_nested_under_model_config(tmp_path, caplog):
    """An already-converted mlc-chat-config.json nests it; a raw HF one does not."""
    path = _config(tmp_path, "qwen3_5", vision=True, nested=True)
    with caplog.at_level("WARNING"):
        auto_config.detect_model_type("auto", path)
    assert len(caplog.records) == 1


def test_a_text_only_checkpoint_is_quiet(tmp_path, caplog):
    path = _config(tmp_path, "qwen3_5", vision=False)
    with caplog.at_level("WARNING"):
        auto_config.detect_model_type("auto", path)
    assert caplog.records == []


@pytest.mark.parametrize("chosen", ["qwen3_5_vl", "qwen3_5_text"])
def test_an_explicit_model_type_is_quiet(tmp_path, caplog, chosen):
    """Both choices are deliberate — keeping the tower and dropping it. Neither is nagged."""
    path = _config(tmp_path, "qwen3_5", vision=True)
    with caplog.at_level("WARNING"):
        model = auto_config.detect_model_type(chosen, path)
    assert model.name == chosen
    assert caplog.records == []


def test_the_variant_map_points_at_real_registered_models():
    """A typo here would make the warning name a `--model-type` that does not exist."""
    from mlc_llm.model.model import MODELS

    for declared, vision_variant in auto_config._VISION_VARIANT.items():  # noqa: SLF001
        assert declared in MODELS, declared
        assert vision_variant in MODELS, vision_variant
        assert f"{declared}_text" in MODELS, f"{declared}_text"
