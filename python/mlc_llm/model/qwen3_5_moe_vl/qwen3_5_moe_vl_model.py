"""Qwen3.6-35B-A3B VL: MoE GatedDeltaNet backbone + Qwen3-VL vision tower + merger.

Sibling of ``qwen3_5_moe`` in exactly the way ``qwen3_5_vl`` is a sibling of ``qwen35``:
same backbone modules, plus an ``image_embed`` entry point and mRoPE-carrying spec
entries. The vision tower is the *same* ``Qwen3VLVisualModel`` the 0.8B uses — the
35B's ``model.visual.*`` tensor names are identical to the 0.8B's and it has no
deepstack (``deepstack_visual_indexes: []`` on both checkpoints), so only the config
numbers differ (depth 27 vs 12, hidden 1152 vs 768, out_hidden 2048 vs 1024).

Spec extension vs ``Qwen35MoEForCausalLM``:
  * ``image_embed(pixel_values, pos_embeds, rotary_cos, rotary_sin)`` — tower + merger.
  * every prefill-family entry takes ``position_ids`` ``(3, 1, seq_len)``.
  * every decode/verify-family entry takes ``mrope_deltas`` and rebuilds positions
    from ``cache.get_query_positions`` + delta.
  * ``create_paged_kv_cache`` flips ``rope_mode`` to ``NONE`` — the softmax layers
    apply inline mRoPE before the raw ``self_attention`` call, so K is stored
    already-rotated. **Old text-only pages (NORMAL rotation) cannot be reused.**

Unlike the 0.8B VL's v1 scope cut, this keeps the **full** spec: the
``*_with_history`` and ``*_to_last_hidden_states`` entries are present because they
are what the radix prefix cache and the §14–§16.11 prefill work run through on this
model (pp512 355 → 875). Dropping them here would silently fall back
(``cpp/serve/model.cc:283``) and regress VL prefill to the pre-§14 number.

No MTP: ``Qwen35MoEForCausalLM`` has no MTP head at all (the 35B's draft head lives in
``qwen3_5_moe_mtp_draft``), so the 0.8B VL's ``mtp_num_hidden_layers = 0`` scope cut
has nothing to act on here — its KV cache is sized by ``num_attention_layers`` alone.
"""

import dataclasses
from typing import Any, Dict, Optional  # noqa: UP035

import numpy as np
from tvm import relax as R
from tvm import tirx
from tvm.relax.frontend import nn
from tvm.relax.frontend.nn import Tensor, op

from mlc_llm import op as op_ext
from mlc_llm.model.qwen3_5_moe.qwen3_5_moe_model import Qwen35MoEConfig, Qwen35MoEModel
from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_model import Qwen3VLVisualModel
from mlc_llm.model.vision.qwen3_vl_vit import Qwen3VLVisionConfig
from mlc_llm.nn import PagedKVCache, RopeMode
from mlc_llm.nn.rnn_state import RNNState


@dataclasses.dataclass
class Qwen35MoEVLConfig(Qwen35MoEConfig):
    """Qwen3.6-35B-A3B VL config: MoE text backbone + vision tower + token IDs.

    Mirrors ``Qwen35VLConfig`` but on the MoE base. ``mrope_section`` and
    ``mrope_interleaved`` MUST end up set — a VL build without mRoPE is wrong by
    construction, and ``__post_init__`` enforces it.
    """

    vision_config: Optional[Dict[str, Any]] = None  # noqa: UP006,UP007
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054

    def __post_init__(self):
        # Pull vision_config / vision_* token IDs out of kwargs before the parent
        # __post_init__ pops text_config / max_position_embeddings.
        if self.vision_config is None and "vision_config" in self.kwargs:
            self.vision_config = self.kwargs.pop("vision_config")
        for tok in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        ):
            if tok in self.kwargs:
                setattr(self, tok, int(self.kwargs.pop(tok)))

        # Capture mrope params from text_config.rope_parameters BEFORE the parent pops
        # text_config. The parent deliberately leaves mrope_* alone so that text-only
        # builds of the same checkpoint do not accidentally flip rope_mode; VL builds
        # require both. (This is why the text-only 35B lib is unaffected by any of it.)
        text_cfg = self.kwargs.get("text_config", {})
        rope_params = text_cfg.get("rope_parameters", {}) if isinstance(text_cfg, dict) else {}
        if "mrope_section" in rope_params:
            self.mrope_section = list(rope_params["mrope_section"])
        if "mrope_interleaved" in rope_params:
            self.mrope_interleaved = bool(rope_params["mrope_interleaved"])

        super().__post_init__()

        # Cached as an attribute, NOT a dataclass field — keeps `dataclasses.fields`
        # pure for downstream tooling (gen_config, the quantization walk).
        self._vision_cfg = Qwen3VLVisionConfig.from_hf(self.vision_config, self.hidden_size)

        if self.mrope_section is None:
            raise ValueError(
                "Qwen35MoEVLConfig requires `mrope_section` on the text config; a VL build "
                "without mRoPE would store K rotated by the wrong positions."
            )


class Qwen35MoEVLForCausalLM(nn.Module):
    """Qwen3.6-35B-A3B VL head: MoE backbone (mRoPE-on) + visual tower."""

    def __init__(self, config: Qwen35MoEVLConfig):
        self.config = config
        self.model = Qwen35MoEModel(config)
        self.visual = Qwen3VLVisualModel(config._vision_cfg)
        self.tie_word_embeddings = config.tie_word_embeddings
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.dtype = config.dtype
        self.kv_cache_dtype = getattr(config, "kv_cache_dtype", None) or None
        self.hidden_size = config.hidden_size
        self.num_hidden_layers = config.num_hidden_layers
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rms_norm_eps = config.rms_norm_eps
        self.rope_theta = config.rope_theta
        self.vocab_size = config.vocab_size
        self.tensor_parallel_shards = config.tensor_parallel_shards
        self.partial_rotary_factor = config.partial_rotary_factor
        self.num_linear_layers = config.num_linear_layers
        self.num_attention_layers = config.num_attention_layers
        self.linear_num_value_heads = config.linear_num_value_heads
        self.linear_key_head_dim = config.linear_key_head_dim
        self.linear_value_head_dim = config.linear_value_head_dim

        self._vision_cfg = config._vision_cfg
        self._patch_dim = (
            self._vision_cfg.in_channels
            * self._vision_cfg.temporal_patch_size
            * self._vision_cfg.patch_size
            * self._vision_cfg.patch_size
        )

    def to(self, dtype: Optional[str] = None):
        # Cast every submodule, but pin the visual tower to fp16 — see
        # Qwen3VLVisionConfig.from_hf. Mirrors Qwen35VLLMHeadModel.to.
        if dtype is None:
            super().to(dtype=dtype)
            return
        self.model.to(dtype=dtype)
        if not self.tie_word_embeddings:
            self.lm_head.to(dtype=dtype)
        self.visual.to(dtype=self._vision_cfg.dtype)
        self.dtype = dtype

    def embed(self, input_ids: Tensor):
        if self.tensor_parallel_shards > 1:
            input_ids = op.ccl_broadcast_from_worker0(input_ids)
        return self.model.embed_tokens(input_ids)

    def image_embed(
        self,
        pixel_values: Tensor,
        pos_embeds: Tensor,
        rotary_cos: Tensor,
        rotary_sin: Tensor,
    ) -> Tensor:
        """Vision tower + patch merger; returns merged image-token embeddings.

        Shapes at the 35B: ``pixel_values (N, 1536)`` -> ``(N // 4, 2048)``, ready to
        scatter into the text embedding at ``<|image_pad|>`` positions.
        """
        out = self.visual(pixel_values, pos_embeds, rotary_cos, rotary_sin)
        if self.dtype != self._vision_cfg.dtype:
            out = op.astype(out, self.dtype)
        return out

    def _lm_head(self, hidden_states: Tensor) -> Tensor:
        if self.tie_word_embeddings:
            logits = self.model.embed_tokens.lm_head_forward(hidden_states)
        else:
            logits = self.lm_head(hidden_states)
        if logits.dtype != "float32":
            logits = logits.astype("float32")
        return logits

    # ── mRoPE delta plumbing ────────────────────────────────────────────────
    # `mrope_deltas` is passed explicitly into every entry point that needs to derive
    # position_ids. Stashing it on the cache as a Python attribute instead is unsound,
    # and silently so: at export_tvm trace time prefill and decode receive separate
    # PagedKVCache wrappers, so the attribute never propagates and the read falls
    # through to its zero default.

    def _build_decode_position_ids(
        self,
        seq_len: int,
        paged_kv_cache: PagedKVCache,
        batch: int,
        mrope_deltas: Tensor,
    ) -> Tensor:
        """Rank-3 position_ids from ``cache.get_query_positions`` + the per-seq delta.

        For decode and verify each token sits at exactly one linear position, so the
        T/H/W rows collapse to that value plus the image-induced delta.

        ``get_query_positions`` takes the **summed** query length over the batch, not
        the per-sequence length — see its docstring, and `deepseek_v2`'s
        ``shape[0] * shape[1]``. Passing ``seq_len`` alone asks for a `(1,)` tensor
        while ``mrope_deltas`` is `(batch, 1)`, which throws inside the compiled
        function as soon as two sequences decode together, killing the engine's
        background `step()` thread and hanging every request. Batch 1 is the
        degenerate case where the two agree.
        """
        base = paged_kv_cache.get_query_positions(batch * seq_len)
        base = op.reshape(base, (batch, seq_len))
        base = base + mrope_deltas
        base = op.unsqueeze(base, dim=0)
        return op.broadcast_to(base, (3, batch, seq_len))

    # ── Forward cores ───────────────────────────────────────────────────────

    def _forward(
        self,
        input_embed: Tensor,
        position_ids: Tensor,
        paged_kv_cache: PagedKVCache,
        state: RNNState,
        logit_positions: Optional[Tensor] = None,
    ):
        op_ext.configure()
        hidden_states, state = self.model.forward(
            input_embed, paged_kv_cache, state, position_ids
        )
        if logit_positions is not None:
            hidden_states = op.take(hidden_states, logit_positions, axis=1)
        return self._lm_head(hidden_states), paged_kv_cache, state

    def _forward_with_history(
        self,
        input_embed: Tensor,
        position_ids: Tensor,
        paged_kv_cache: PagedKVCache,
        state: RNNState,
        logit_positions: Optional[Tensor] = None,
    ):
        """Prefix-cacheable prefill: per-position GDN state -> RNNState history slots.
        Engine must arm `set_use_history_mode(True)` before BeginForward."""
        op_ext.configure()
        hidden_states, state = self.model.forward_with_history(
            input_embed, paged_kv_cache, state, position_ids
        )
        if logit_positions is not None:
            hidden_states = op.take(hidden_states, logit_positions, axis=1)
        return self._lm_head(hidden_states), paged_kv_cache, state

    def _forward_to_last_hidden(
        self,
        input_embed: Tensor,
        position_ids: Tensor,
        paged_kv_cache: PagedKVCache,
        state: RNNState,
    ):
        op_ext.configure()
        hidden_states, state = self.model.forward(
            input_embed, paged_kv_cache, state, position_ids
        )
        return hidden_states, paged_kv_cache, state

    def _forward_to_last_hidden_with_history(
        self,
        input_embed: Tensor,
        position_ids: Tensor,
        paged_kv_cache: PagedKVCache,
        state: RNNState,
    ):
        op_ext.configure()
        hidden_states, state = self.model.forward_with_history(
            input_embed, paged_kv_cache, state, position_ids
        )
        return hidden_states, paged_kv_cache, state

    def _decode_to_last_hidden(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        state: RNNState,
        with_history: bool,
    ):
        op_ext.configure()
        b, s, _ = input_embeds.shape
        position_ids = self._build_decode_position_ids(s, paged_kv_cache, b, mrope_deltas)
        forward = self.model.forward_with_history if with_history else self.model.forward
        hidden_states, state = forward(input_embeds, paged_kv_cache, state, position_ids)
        return hidden_states, paged_kv_cache, state

    # ── Logits-returning entry points ───────────────────────────────────────

    def get_logits(self, hidden_states: Tensor) -> Tensor:
        op_ext.configure()
        return self._lm_head(hidden_states)

    def batch_prefill(
        self,
        input_embeds: Tensor,
        position_ids: Tensor,
        logit_positions: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        if self.tensor_parallel_shards > 1:
            logit_positions = op.ccl_broadcast_from_worker0(logit_positions)
        return self._forward(
            input_embeds, position_ids, paged_kv_cache, rnn_state, logit_positions
        )

    def batch_prefill_with_history(
        self,
        input_embeds: Tensor,
        position_ids: Tensor,
        logit_positions: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        if self.tensor_parallel_shards > 1:
            logit_positions = op.ccl_broadcast_from_worker0(logit_positions)
        return self._forward_with_history(
            input_embeds, position_ids, paged_kv_cache, rnn_state, logit_positions
        )

    def batch_decode(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        hidden_states, paged_kv_cache, rnn_state = self._decode_to_last_hidden(
            input_embeds, mrope_deltas, paged_kv_cache, rnn_state, with_history=False
        )
        return self._lm_head(hidden_states), paged_kv_cache, rnn_state

    def batch_verify(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self.batch_decode(input_embeds, mrope_deltas, paged_kv_cache, rnn_state)

    # ── Hidden-state-returning (EAGLE-compat) entry points ──────────────────

    def prefill_to_last_hidden_states(
        self,
        input_embed: Tensor,
        position_ids: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._forward_to_last_hidden(
            input_embed, position_ids, paged_kv_cache, rnn_state
        )

    def decode_to_last_hidden_states(
        self,
        input_embed: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._decode_to_last_hidden(
            input_embed, mrope_deltas, paged_kv_cache, rnn_state, with_history=False
        )

    def batch_prefill_to_last_hidden_states(
        self,
        input_embeds: Tensor,
        position_ids: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._forward_to_last_hidden(
            input_embeds, position_ids, paged_kv_cache, rnn_state
        )

    def batch_prefill_to_last_hidden_states_with_history(
        self,
        input_embeds: Tensor,
        position_ids: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._forward_to_last_hidden_with_history(
            input_embeds, position_ids, paged_kv_cache, rnn_state
        )

    def batch_decode_to_last_hidden_states(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._decode_to_last_hidden(
            input_embeds, mrope_deltas, paged_kv_cache, rnn_state, with_history=False
        )

    def batch_verify_to_last_hidden_states(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        # Verify runs the per-position-history GDN forward so a partial accept can roll
        # the recurrent state back to the accepted prefix bit-exactly via PopN.
        return self._decode_to_last_hidden(
            input_embeds, mrope_deltas, paged_kv_cache, rnn_state, with_history=True
        )

    # Specialized verify entries with seq_len pinned to a literal γ+1: pinning
    # num_tokens to a Python int fires the per-token-gemv dispatch inside the MoE block
    # instead of the group_gemm small-batch tax (§16.4). Bodies are identical; the spec
    # below is what differs.
    def batch_verify_g1_to_last_hidden_states(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._decode_to_last_hidden(
            input_embeds, mrope_deltas, paged_kv_cache, rnn_state, with_history=True
        )

    def batch_verify_g2_to_last_hidden_states(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._decode_to_last_hidden(
            input_embeds, mrope_deltas, paged_kv_cache, rnn_state, with_history=True
        )

    def batch_verify_g3_to_last_hidden_states(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._decode_to_last_hidden(
            input_embeds, mrope_deltas, paged_kv_cache, rnn_state, with_history=True
        )

    def batch_verify_g4_to_last_hidden_states(
        self,
        input_embeds: Tensor,
        mrope_deltas: Tensor,
        paged_kv_cache: PagedKVCache,
        rnn_state: RNNState,
    ):
        return self._decode_to_last_hidden(
            input_embeds, mrope_deltas, paged_kv_cache, rnn_state, with_history=True
        )

    # ── Cache / RNN state factories ─────────────────────────────────────────

    def create_rnn_state(
        self,
        max_batch_size: tirx.Var,
        max_history: tirx.Var,
    ) -> RNNState:
        K = self.linear_key_head_dim
        V = self.linear_value_head_dim
        n_vh = self.linear_num_value_heads
        n_kh = self.config.linear_num_key_heads
        qkv_dim = n_kh * K * 2 + n_vh * V
        conv_ks_m1 = self.config.linear_conv_kernel_dim - 1
        init_values = [
            R.const(np.zeros((n_vh, K, V), "float32")),
            R.const(np.zeros((conv_ks_m1, qkv_dim), self.dtype)),
        ]
        return RNNState.create(
            max_batch_size=max_batch_size,
            num_hidden_layers=self.num_linear_layers,
            max_history=max_history,
            init_values=init_values,
        )

    def create_paged_kv_cache(
        self,
        max_batch_size: tirx.Var,
        max_total_seq_len: tirx.Var,
        prefill_chunk_size: tirx.Var,
        page_size: tirx.Var,
        support_sliding_window: tirx.Var,
    ) -> PagedKVCache:
        rotary_dim = int(self.head_dim * self.partial_rotary_factor)
        return PagedKVCache.create_generic(
            attn_kind="mha",
            max_batch_size=max_batch_size,
            max_total_seq_len=max_total_seq_len,
            prefill_chunk_size=prefill_chunk_size,
            page_size=page_size,
            support_sliding_window=support_sliding_window,
            num_hidden_layers=self.num_attention_layers,
            num_attention_heads=self.num_attention_heads // self.tensor_parallel_shards,
            num_key_value_heads=self.num_key_value_heads // self.tensor_parallel_shards,
            qk_head_dim=self.head_dim,
            v_head_dim=self.head_dim,
            # Phase 10 R-1: K is stored already-rotated (inline mRoPE in
            # Qwen35Attention). Pages written by a NORMAL-mode text-only build are
            # silently wrong here; the lib SHA is the version key.
            rope_mode=RopeMode.NONE,
            rope_scale=1,
            rope_theta=self.rope_theta,
            rotary_dim=rotary_dim,
            dtype=self.dtype,
            dtype_kv=getattr(self, "kv_cache_dtype", None) or self.dtype,
        )

    def get_default_spec(self):
        cfg = self._vision_cfg
        packed = {"param_mode": "packed", "effect_mode": "none"}
        hid = self.hidden_size

        # The exporter binds spec keys to method parameters **by name**, so `embed`
        # must match each method's own signature — the non-batch `*_to_last_hidden`
        # entries take `input_embed`, everything else `input_embeds`.
        def _prefill(batch_seq, extra=None, embed="input_embeds"):
            entry = {
                embed: nn.spec.Tensor([1, batch_seq, hid], self.dtype),
                "position_ids": nn.spec.Tensor([3, 1, batch_seq], "int32"),
            }
            if extra:
                entry.update(extra)
            entry.update(
                {
                    "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                    "rnn_state": nn.spec.Object(object_type=RNNState),
                    "$": packed,
                }
            )
            return entry

        def _decode(batch, seq, embed="input_embeds"):
            return {
                embed: nn.spec.Tensor([batch, seq, hid], self.dtype),
                "mrope_deltas": nn.spec.Tensor([batch, 1], "int32"),
                "paged_kv_cache": nn.spec.Object(object_type=PagedKVCache),
                "rnn_state": nn.spec.Object(object_type=RNNState),
                "$": packed,
            }

        logit_pos = {"logit_positions": nn.spec.Tensor(["batch_size"], "int32")}
        mod_spec = {
            "embed": {
                "input_ids": nn.spec.Tensor(["seq_len"], "int32"),
                "$": packed,
            },
            "image_embed": {
                # Tower is fp16 unconditionally; the preprocessor emits fp16 and
                # image_embed casts the merger output to the LM dtype on the way out.
                "pixel_values": nn.spec.Tensor(["num_patches", self._patch_dim], cfg.dtype),
                "pos_embeds": nn.spec.Tensor(["num_patches", cfg.hidden_size], cfg.dtype),
                "rotary_cos": nn.spec.Tensor(["num_patches", cfg.head_dim], cfg.dtype),
                "rotary_sin": nn.spec.Tensor(["num_patches", cfg.head_dim], cfg.dtype),
                "$": packed,
            },
            "batch_prefill": _prefill("seq_len", logit_pos),
            "batch_prefill_with_history": _prefill("seq_len", logit_pos),
            # batch_size pinned to 1 (literal, not SizeVar) so the MoE block's
            # `if num_tokens == 1:` resolves statically and routes through
            # dequantize_gemv — 51× faster than the v2 group_gemm at b=1 on these
            # shapes. See qwen3_5_moe_model.get_default_spec and §16.4.
            "batch_decode": _decode(1, 1),
            "batch_verify": _decode(1, "seq_len"),
            "get_logits": {
                "hidden_states": nn.spec.Tensor(["seq_len", hid], self.dtype),
                "$": packed,
            },
            "prefill_to_last_hidden_states": _prefill("seq_len", embed="input_embed"),
            "decode_to_last_hidden_states": _decode(1, 1, embed="input_embed"),
            "batch_prefill_to_last_hidden_states": _prefill("seq_len"),
            "batch_prefill_to_last_hidden_states_with_history": _prefill("seq_len"),
            "batch_decode_to_last_hidden_states": _decode(1, 1),
            "batch_verify_to_last_hidden_states": _decode(1, "seq_len"),
            # seq_len pinned to literal γ+1 — activates the per-token-gemv fast path.
            "batch_verify_g1_to_last_hidden_states": _decode(1, 2),
            "batch_verify_g2_to_last_hidden_states": _decode(1, 3),
            "batch_verify_g3_to_last_hidden_states": _decode(1, 4),
            "batch_verify_g4_to_last_hidden_states": _decode(1, 5),
            "create_paged_kv_cache": {
                "max_batch_size": int,
                "max_total_seq_len": int,
                "prefill_chunk_size": int,
                "page_size": int,
                "support_sliding_window": int,
                "$": {"param_mode": "none", "effect_mode": "none"},
            },
            "create_rnn_state": {
                "max_batch_size": int,
                "max_history": int,
                "$": {"param_mode": "none", "effect_mode": "none"},
            },
        }
        return nn.spec.ModuleSpec.from_raw(mod_spec, self)
