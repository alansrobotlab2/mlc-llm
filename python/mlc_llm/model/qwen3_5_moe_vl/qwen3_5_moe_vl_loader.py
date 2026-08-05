"""HuggingFace parameter mapping for Qwen3.6-35B-A3B VL.

The text half is **byte-identical** to the text-only 35B mapping, so it is imported
from `qwen3_5_moe_loader` rather than copied — same q/k/v→c_attn fusion, same
in_proj_qkvzab fusion, same pre-stacked MoE experts, same RMSNorm +1.0 offset.

The only addition is the vision tower, and its HF layout is identical to the 0.8B's:

  model.language_model.{layers, embed_tokens, norm}.*  → MLC: model.*
  model.visual.{patch_embed, pos_embed, blocks, merger}.*  → MLC: visual.*

333 `model.visual.*` tensors on this checkpoint (153 on the 0.8B), no deepstack.
"""

from mlc_llm.loader import ExternMapping
from mlc_llm.model.qwen3_5_moe.qwen3_5_moe_loader import (
    map_remaining_1to1,
    map_text_backbone,
)
from mlc_llm.quantization import Quantization

from .qwen3_5_moe_vl_model import Qwen35MoEVLConfig, Qwen35MoEVLForCausalLM


def huggingface(model_config: Qwen35MoEVLConfig, quantization: Quantization) -> ExternMapping:
    model = Qwen35MoEVLForCausalLM(model_config)
    if quantization is not None:
        model.to(quantization.model_dtype)

    _, _named_params, _ = model.export_tvm(
        spec=model.get_default_spec(),
        allow_extern=True,
    )
    named_parameters = dict(_named_params)

    mapping = ExternMapping()
    map_text_backbone(mapping, named_parameters, model_config)
    map_remaining_1to1(mapping, named_parameters, with_visual=True)
    return mapping
