"""
HuggingFace parameter mapping for Qwen4-MoE (Qwen/Qwen4-35B-A3B).

The text backbone sits under `model.language_model.*` (the checkpoint is a VLM); the vision
tower (`model.visual.*`) and MTP head (`mtp.*`) are not mapped. Beyond the Qwen3.6 layout
(reused via `qwen3_5_moe_loader.map_text_backbone`):

- The n-gram table is stored as `split_ngram_parts` row shards
  (`...ple_embedding.ngram_embedding.shard_{i}.weight`) that HF concatenates in numeric order
  (`Concatenate(dim=0)`; the tiny-model round trip in `scripts/qwen4_tiny_reference.py` checks
  HF agrees). MLC keeps it split into `ngram_mlc_shards` params, each a run of HF shards.
- `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes` are derived buffers;
  the model recomputes them (`ngram_layer_multipliers`, `ngram_head_tables`) and
  `scripts/qwen4_check_ngram_buffers.py` checks them against the checkpoint.
- Every `Qwen4MoeTextRMSNorm` computes `norm(x) * (1 + w)`: hc_norm, the PLE norms, q/k norms
  and the indexer norms get +1 folded in. The GDN gated norm does not.
"""

import functools

import numpy as np

from mlc_llm.loader import ExternMapping
from mlc_llm.model.qwen3_5_moe.qwen3_5_moe_loader import HF_LM_PREFIX, map_text_backbone
from mlc_llm.quantization import Quantization

from .qwen4_moe_model import Qwen4MoEConfig, Qwen4MoEForCausalLM

_PLUS_ONE_SUFFIXES = (
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "indexer.q_layernorm.weight",
    "indexer.k_layernorm.weight",
)


def huggingface(model_config: Qwen4MoEConfig, quantization: Quantization) -> ExternMapping:
    model = Qwen4MoEForCausalLM(model_config)
    if quantization is not None:
        model.to(quantization.model_dtype)
    _, _named_params, _ = model.export_tvm(spec=model.get_default_spec(), allow_extern=True)
    named_parameters = dict(_named_params)

    mapping = ExternMapping()
    map_text_backbone(mapping, named_parameters, model_config)

    hf = HF_LM_PREFIX
    parts = model_config.split_ngram_parts
    for i in range(model_config.num_hidden_layers):
        mlc_ple = f"model.layers.{i}.ple"
        # MLC shard k = HF row shards [k*per, (k+1)*per), see `ngram_mlc_shards`.
        k = 0
        while f"{mlc_ple}.ple_embedding.ngram_embedding_shards.{k}.weight" in named_parameters:
            k += 1
        n_mlc = k
        for k in range(n_mlc):
            name = f"{mlc_ple}.ple_embedding.ngram_embedding_shards.{k}.weight"
            param = named_parameters[name]
            per = parts // n_mlc
            mapping.add_mapping(
                name,
                [
                    f"{hf}.layers.{i}.ple.ple_embedding.ngram_embedding.shard_{j}.weight"
                    for j in range(k * per, (k + 1) * per)
                ],
                functools.partial(
                    lambda *shards, dtype: np.concatenate(shards, axis=0).astype(dtype),
                    dtype=param.dtype,
                ),
            )
        name = f"{mlc_ple}.conv1d_weight"
        if name in named_parameters:
            param = named_parameters[name]
            mapping.add_mapping(
                name,
                [f"{hf}.layers.{i}.ple.conv1d.weight"],
                functools.partial(lambda x, dtype: x.astype(dtype), dtype=param.dtype),
            )

    # hyper-connection down + block_inject read the same input: one linear, rows concatenated
    # (see Qwen4GatedResidual)
    for mlc_name, param in named_parameters.items():
        if not mlc_name.endswith("input_mix_down_inject.weight"):
            continue
        base = mlc_name[: -len("input_mix_down_inject.weight")].replace("model.", f"{hf}.", 1)
        mapping.add_mapping(
            mlc_name,
            [base + "input_mix_weight_down.weight", base + "block_inject_weight.weight"],
            functools.partial(
                lambda down, inject, dtype: np.concatenate([down, inject], axis=0).astype(dtype),
                dtype=param.dtype,
            ),
        )

    for mlc_name, param in named_parameters.items():
        if mlc_name in mapping.param_map:
            continue
        hf_name = mlc_name.replace("model.", f"{hf}.", 1) if mlc_name.startswith("model.") else mlc_name
        if mlc_name.endswith(_PLUS_ONE_SUFFIXES):
            fn = functools.partial(
                lambda x, dtype: (x.astype("float32") + 1.0).astype(dtype), dtype=param.dtype
            )
        else:
            fn = functools.partial(lambda x, dtype: x.astype(dtype), dtype=param.dtype)
        mapping.add_mapping(mlc_name, [hf_name], fn)
    return mapping
