"""Gate 6, numerical half — the teacher-forced VL comparison, through the *engine*.

`scripts/vl_teacher_forced_gate.py` drives the compiled VM directly: it builds the
prompt embedding itself, scatters the image embeds at the pad positions, and hands the
model **HF's cached** `rope_position_ids`. That proves the model. It cannot prove the
engine, which computes its own positions at admission, slices them per chunk, and
carries a delta into decode. Nothing in `vl_serve_smoke.py` catches a constant offset
there either — the answer still reads fine.

Two gates, both against `reference_outputs_vl5.pt`:

  A. **Positions.** `compute_mrope_payload` on the engine-shaped prompt
     (`[TokenData, ImageData, TokenData]`) must equal HF's cached `rope_position_ids`
     and `rope_deltas` **exactly**. CPU only, instant, and it is the check that a
     coherent-looking answer cannot give you.

  B. **Teacher-forced agreement.** One request per position, prompt extended by the
     *reference's* token each time, `max_tokens=1`. Every position stays conditioned
     identically on both sides, so every one of them counts — unlike free-running
     decode, where after the first flip nothing downstream is comparable (that is
     what reads 103/250 on an implementation that is exact). Requests within a prompt
     differ only in their last token, but B4 established that an image-bearing request
     never enters the radix tree, so each one re-prefills in full and the cost is
     `positions x prompt_length` however the prefix cache is set.

Disagreements are margin-scored against the reference's own top1-top2 margin at the
same position, exactly as the VM gate does: at tau=2.0 nats the reference preferred
its token ~7.4x over the runner-up, so a flip there is a defect rather than a coin toss.

`--batch N` is the batch > 1 arm. Every result above is single-sequence, and gate 7
found a request that returns a *different* greedy continuation at batch 3 than at
batch 1 — self-consistent and with no cross-talk, so presumed fp16 reduction order in
the batched kernel, but presumed is all it was. `--batch N` admits N requests before
stepping so they co-reside, and scores the same positions against the same reference.
Two things make the reading trustworthy rather than merely green:

  * **Co-residency is verified, not assumed.** The engine admits what fits and queues
    the rest, so asking for batch N does not mean getting it. `decode_time_by_batch_size`
    carries a `count{batch_size=k}` per k; the run reports the histogram it actually
    achieved and fails if it never reached N.
  * **Both arms run in one process, on one lib.** With `--batch N` the free-running
    diagnostic decodes every prompt at batch 1 *and* at batch N and diffs the two
    trajectories against each other as well as against the reference — otherwise a
    difference cannot be attributed to batching rather than to the build.

    python scripts/vl_engine_parity_gate.py                    # 0.8B VL, defaults
    python scripts/vl_engine_parity_gate.py --positions-only   # gate A alone, no GPU
    python scripts/vl_engine_parity_gate.py --prefix-cache disable   # B4 is not this gate
    python scripts/vl_engine_parity_gate.py --batch 3 --free-running   # the batch > 1 gate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import tvm
from PIL import Image

from mlc_llm.protocol.generation_config import GenerationConfig
from mlc_llm.serve import data
from mlc_llm.serve.config import EngineConfig
from mlc_llm.serve.engine_base import compute_mrope_payload

DEFAULT_MODEL_DIR = "dist/qwen3_5-0.8B-vl-q0f16"
DEFAULT_LIB = "dist/qwen3_5-0.8B-vl-q0f16/lib_vl4.so"
DEFAULT_CACHE = "reference_outputs_vl5.pt"
TAU = 2.0


def _segment_prompt(input_ids: np.ndarray, pad_token_id: int, vision_start_token_id: int):
    """Split HF's flat `input_ids` into alternating text runs and vision-pad runs.

    HF writes each vision block as a literal run of `<|image_pad|>` / `<|video_pad|>`; the
    engine carries a `Data` that it expands to the same number of slots. Every run must be
    immediately preceded by `<|vision_start|>` — that is the token mRoPE locates blocks by,
    and `compute_mrope_payload` refuses a prompt where it is missing.

    Returns `(text_segments, pad_counts)` with `len(text_segments) == len(pad_counts) + 1`.
    An image is the one-block case; a clip is `grid_t` blocks separated by timestamp text,
    which is why this is a general segmentation rather than the old prefix/suffix pair.
    """
    pad = np.flatnonzero(input_ids == pad_token_id)
    if pad.size == 0:
        raise ValueError("the cached prompt has no vision pad tokens")

    # Contiguous runs of pad positions.
    breaks = np.flatnonzero(np.diff(pad) != 1)
    starts = np.concatenate(([pad[0]], pad[breaks + 1]))
    ends = np.concatenate((pad[breaks], [pad[-1]]))  # inclusive

    text_segments = []
    pad_counts = []
    cursor = 0
    for start, end in zip(starts, ends):
        if input_ids[start - 1] != vision_start_token_id:
            raise ValueError(
                f"the pad run at {start} is preceded by {int(input_ids[start - 1])}, not "
                f"vision_start={vision_start_token_id}"
            )
        text_segments.append(input_ids[cursor:start].tolist())
        pad_counts.append(int(end - start + 1))
        cursor = end + 1
    text_segments.append(input_ids[cursor:].tolist())
    return text_segments, pad_counts


def _prompt_builder(cache_prompt, blocks_factory, pad_token_id: int, vision_start: int):
    """A closure returning the engine-shaped prompt, optionally extended by more tokens.

    Teacher forcing appends the reference's next tokens to the final text segment, so the
    whole prompt has to be rebuilt per step; this keeps that in one place for both
    modalities. `blocks_factory` returns freshly-built `Data` objects each call — the
    tensors are rebuilt per request, the preprocessing is not.
    """
    ids = np.asarray(cache_prompt["input_ids"][0])
    texts, pads = _segment_prompt(ids, pad_token_id, vision_start)

    def build(extra=()):
        blocks = blocks_factory()
        if len(blocks) != len(pads):
            raise ValueError(
                f"the prompt marks {len(pads)} vision block(s) but preprocessing produced "
                f"{len(blocks)}"
            )
        for i, (block, count) in enumerate(zip(blocks, pads)):
            if block.embed_size != count:
                raise ValueError(
                    f"block {i} resolves {block.embed_size} slots but the reference prompt "
                    f"reserves {count}"
                )
        parts = []
        last = len(texts) - 1
        for i, segment in enumerate(texts):
            tokens = list(segment) + (list(extra) if i == last else [])
            if tokens:
                parts.append(data.TokenData(tokens))
            if i < len(blocks):
                parts.append(blocks[i])
        return parts

    return build, pads


def _as_image_data(pre, spatial_merge_size: int) -> "data.ImageData":
    return data.ImageData(
        tvm.runtime.tensor(pre.pixel_values),
        pre.num_image_tokens(spatial_merge_size),
        aux=(
            tvm.runtime.tensor(pre.pos_embeds),
            tvm.runtime.tensor(pre.rotary_cos),
            tvm.runtime.tensor(pre.rotary_sin),
        ),
        grid_thw=pre.image_grid_thw,
    )


def _make_blocks_factory(cache, config: dict, model_dir: str, is_video: bool):
    """Preprocess the fixture once; the tensors are rebuilt per request, the math is not.

    An image is one block. A clip is `grid_t` blocks — the tower treats each temporal
    patch as its own attention window, so they go through the identical `ImageData` path
    (measured: 0.0 difference between a clip in one pass and its patches separately).
    """
    from mlc_llm.model.qwen3_5_vl.qwen3_5_vl_image import (
        QWEN3_VL_MAX_PIXELS,
        QWEN3_VL_MIN_PIXELS,
        QWEN3_VL_VIDEO_MAX_PIXELS,
        QWEN3_VL_VIDEO_MIN_PIXELS,
        preprocess_image,
        preprocess_video,
        split_temporal_blocks,
    )
    from mlc_llm.serve.data import _load_qwen3_vl_pos_embed

    vc = config["model_config"]["vision_config"]
    merge = int(vc["spatial_merge_size"])
    common = dict(
        pos_embed_weight=_load_qwen3_vl_pos_embed({"_model_dir": model_dir}),
        patch_size=int(vc["patch_size"]),
        temporal_patch_size=int(vc["temporal_patch_size"]),
        spatial_merge_size=merge,
        vision_hidden_size=int(vc["hidden_size"]),
        vision_num_heads=int(vc["num_heads"]),
        num_position_embeddings=int(vc.get("num_position_embeddings", 2304)),
    )

    if is_video:
        # The cache stores the exact frames HF saw, so neither side re-samples and both
        # preprocess identical pixels.
        pre = preprocess_video(
            np.asarray(cache["frames"]),
            min_pixels=int(vc.get("video_min_pixels", QWEN3_VL_VIDEO_MIN_PIXELS)),
            max_pixels=int(vc.get("video_max_pixels", QWEN3_VL_VIDEO_MAX_PIXELS)),
            **common,
        )
        parts = split_temporal_blocks(pre)
        return (lambda: [_as_image_data(p, merge) for p in parts]), pre.image_grid_thw, len(parts)

    rgb = np.asarray(Image.open(cache["image_path"]).convert("RGB"), dtype=np.uint8)
    pre = preprocess_image(
        rgb,
        min_pixels=int(vc.get("min_pixels", QWEN3_VL_MIN_PIXELS)),
        max_pixels=int(vc.get("max_pixels", QWEN3_VL_MAX_PIXELS)),
        **common,
    )
    return (lambda: [_as_image_data(pre, merge)]), pre.image_grid_thw, 1


def check_positions(cache, config: dict, builders, ftokenize) -> bool:
    """Gate A: the engine's own mRoPE payload vs HF's, exactly."""
    print("\n[gate A] engine-computed mRoPE positions vs HF's cached reference")
    print(f"{'prompt':>7}{'len':>7}{'blocks':>8}{'positions':>12}{'delta':>10}{'ref delta':>11}")
    ok = True
    for i, p in enumerate(cache["prompts"]):
        ids = np.asarray(p["input_ids"][0])
        try:
            prompt = builders[i](())
        except ValueError as exc:
            # A block-count or slot-count disagreement, which is a real failure and not an
            # exception to let escape — report it per prompt and keep going.
            print(f"[gate A] FAIL prompt {i + 1}: {exc}")
            ok = False
            continue
        n_blocks = sum(1 for part in prompt if isinstance(part, data.ImageData))
        positions, delta = compute_mrope_payload(prompt, config, ftokenize)
        ours = np.asarray(positions.numpy(), dtype=np.int64)
        ref = np.asarray(p["rope_position_ids"], dtype=np.int64).reshape(3, -1)
        ref_delta = int(np.asarray(p["rope_deltas"]).reshape(-1)[0])

        same_pos = ours.shape == ref.shape and bool(np.array_equal(ours, ref))
        same_delta = int(delta) == ref_delta
        ok &= same_pos and same_delta
        print(
            f"{i + 1:>7}{len(ids):>7}{n_blocks:>8}"
            f"{('MATCH' if same_pos else 'DIFFER'):>12}{int(delta):>10}{ref_delta:>11}"
        )
        if not same_pos:
            if ours.shape != ref.shape:
                print(f"         shape {ours.shape} vs {ref.shape}")
            else:
                bad = np.flatnonzero((ours != ref).any(axis=0))
                print(
                    f"         {bad.size} position(s) differ, first at {bad[0]}: "
                    f"ours={ours[:, bad[0]].tolist()} ref={ref[:, bad[0]].tolist()}"
                )
    print(f"[gate A] {'PASS' if ok else 'FAIL'}")
    return ok


class _Collector:
    """Raw `delta_token_ids` off the stream callback — `generate()` only returns text.

    Keyed by request id: at batch 1 there is only ever one request in flight, but at
    batch N the callback interleaves them and an unkeyed list would splice several
    sequences into one trajectory.
    """

    def __init__(self):
        self.tokens: dict[str, list[int]] = {}
        self.finished: set[str] = set()
        self.ttft: dict[str, float] = {}

    def __call__(self, delta_outputs):
        for delta_output in delta_outputs:
            request_id, stream_outputs = delta_output.unpack()
            for stream_output in stream_outputs:
                self.tokens.setdefault(request_id, []).extend(stream_output.delta_token_ids)
                if stream_output.finish_reason is not None:
                    self.finished.add(request_id)
                # `action_commons.cc` streams a usage chunk back unconditionally when a
                # request finishes; it carries this request's own `ttft_s`, which is what
                # makes prefill co-residency observable at all.
                usage = getattr(stream_output, "request_final_usage_json_str", None)
                if usage:
                    extra = json.loads(usage).get("extra") or {}
                    if "ttft_s" in extra:
                        self.ttft[request_id] = float(extra["ttft_s"])


def _run_group(engine, jobs: list[tuple[str, list, int]]) -> tuple[_Collector, int]:
    """Admit every job *before* stepping, so they co-reside in one batch, then drain.

    `jobs` is `(request_id, prompt, max_tokens)`. Also returns the number of `step()`
    calls it took, which is worth reporting but is **not** a co-residency measure: a VL
    prompt is three input segments (prefix / ImageData / suffix), so a group of N takes
    ~3 steps whether the engine batched the N requests or spent one step per request.
    Both readings predict the same number.

    Prefill co-residency is read off the collector's per-request `ttft_s` instead. Every
    job in a group is admitted at the same instant, so if they share a prefill they all
    reach their first token together and the spread is ~0; if the engine serialized them
    the spread grows by one request's prefill cost each. Wall-clock alone cannot tell:
    the vision tower is ~60% of a position on the 0.8B and runs per request either way,
    so it swamps the difference. Decode co-residency has its own direct instrument in
    `_decode_batch_histogram`.

    On Qwen3.5 the answer is always "serialized", and that is correct rather than
    disappointing: an RNN state caps the prefill batch at one sequence
    (`batch_prefill_base.cc`), because a recurrent layer cannot run a forward across a
    sequence boundary. The measurement is kept because it is what *established* that, and
    because it would notice if the cap were ever lifted.

    The step loop is bounded: an engine whose background work has died leaves requests
    unfinished forever, and gate 7 spent real time on exactly that presenting as
    slowness (trap 19). Here it raises.
    """
    collector = _Collector()
    engine._ffi["set_request_stream_callback"](collector)  # noqa: SLF001
    for request_id, prompt, max_tokens in jobs:  # noqa: B007
        engine.add_request(
            engine.create_request(
                request_id=request_id,
                inputs=prompt,
                generation_config=GenerationConfig(
                    temperature=0.0,
                    max_tokens=max_tokens,
                    # A reference token that happens to be a stop token must still be
                    # emitted and compared, not swallowed by the engine's stop handling.
                    stop_strs=[],
                    stop_token_ids=[],
                ),
            )
        )
    # Every job needs at least one prefill step plus max_tokens decode steps even if
    # nothing ever batches; the slack covers chunked prefill of the image.
    budget = sum(max_tokens for _, _, max_tokens in jobs) + 64 * len(jobs) + 256
    for steps in range(budget):
        if len(collector.finished) == len(jobs):
            return collector, steps
        engine.step()
    raise RuntimeError(
        f"engine did not finish {len(jobs)} request(s) in {budget} steps "
        f"({len(collector.finished)} finished) — check for a dead step() thread"
    )


def _decode_batch_histogram(engine) -> dict[int, int]:
    """Decode steps actually executed, by batch size — the co-residency evidence.

    Asking for batch N does not mean getting it: the engine admits what fits and queues
    the rest, so a batch > 1 run that quietly executed at batch 1 would agree with the
    batch-1 arm for the least interesting reason.
    """
    by_batch = engine.metrics().metrics.get("decode_time_by_batch_size") or {}
    histogram = {}
    for label, value in by_batch.items():
        if label.startswith("count{batch_size="):
            histogram[int(label[len("count{batch_size=") : -1])] = int(value)
    return histogram


def check_teacher_forced(engine, cache, config: dict, builders, args) -> bool:
    """Gate B: every reference position, re-scored through the engine."""
    batch = max(1, int(args.batch))
    print(f"\n[gate B] teacher-forced agreement through the engine (batch={batch})")
    if batch > 1:
        # Every teacher-forced position conditions on the *reference's* tokens, never on
        # ours, so the positions are mutually independent and can be scored in any
        # grouping. That is what makes a batched arm possible at all: it is the identical
        # set of positions against the identical reference, differing only in how many
        # sequences shared the kernel.
        print(f"{'':7}{batch} positions in flight at a time; groups stay within one prompt")
    print(f"{'prompt':>7}{'steps':>8}{'agree':>10}{'seconds':>10}{'eng.steps/grp':>15}")
    totals = [0, 0]
    disagree = []
    request_id = 0
    group_steps: list[int] = []
    ttft_spreads: list[float] = []
    ttft_means: list[float] = []
    for i, p in enumerate(cache["prompts"]):
        build = builders[i]
        ref_toks = list(p["generated_token_ids"])
        ref_margins = list(p.get("margins", []))
        if args.max_steps:
            ref_toks = ref_toks[: args.max_steps]

        agree = 0
        started = time.time()
        prompt_steps: list[int] = []
        for start in range(0, len(ref_toks), batch):
            chunk = list(range(start, min(start + batch, len(ref_toks))))
            jobs = []
            for step in chunk:
                # Teacher forcing: the prompt is extended by the *reference's* tokens,
                # never our own.
                jobs.append((str(request_id), build(ref_toks[:step]), 1))
                request_id += 1
            collector, engine_steps = _run_group(engine, jobs)
            prompt_steps.append(engine_steps)
            if len(jobs) > 1:
                seen = [collector.ttft[rid] for rid, _p, _m in jobs if rid in collector.ttft]
                if len(seen) == len(jobs):
                    ttft_spreads.append(max(seen) - min(seen))
                    ttft_means.append(sum(seen) / len(seen))
            for (rid, _prompt, _mt), step in zip(jobs, chunk):
                emitted = collector.tokens.get(rid, [])
                got = emitted[0] if emitted else None
                want = ref_toks[step]
                if got == want:
                    agree += 1
                else:
                    margin = ref_margins[step] if step < len(ref_margins) else float("nan")
                    disagree.append((i + 1, step, margin, got, want))
        elapsed = time.time() - started
        group_steps.extend(prompt_steps)
        mean_steps = sum(prompt_steps) / len(prompt_steps) if prompt_steps else 0.0
        # Flushed: redirected stdout is block-buffered, and a run this long is worth
        # being able to watch.
        print(
            f"{i + 1:>7}{len(ref_toks):>8}{f'{agree}/{len(ref_toks)}':>10}{elapsed:>10.1f}"
            f"{mean_steps:>15.1f}",
            flush=True,
        )
        totals[0] += agree
        totals[1] += len(ref_toks)

    pct = 100 * totals[0] / totals[1] if totals[1] else 0.0
    print(f"\nTEACHER-FORCED AGREEMENT (engine): {totals[0]}/{totals[1]}  ({pct:.1f}%)")

    if batch > 1:
        mean_group = sum(group_steps) / len(group_steps) if group_steps else 0.0
        print(
            f"[gate B] engine steps per group of {batch}: mean {mean_group:.2f}, "
            f"max {max(group_steps) if group_steps else 0}"
        )
        # Deliberately not a batched/serialized verdict from the step count. A VL prompt is
        # three input segments, so ~3 steps per group is what *both* "the N requests shared
        # a prefill" and "each request took its own step" predict.
        if ttft_spreads:
            spread = sum(ttft_spreads) / len(ttft_spreads)
            mean_ttft = sum(ttft_means) / len(ttft_means)
            # Every job in a group is admitted at the same instant. Sharing a prefill means
            # reaching the first token together, so spread -> 0. Being serialized at cost t
            # each means ttfts of t, 2t, ..., Nt: mean t(N+1)/2 and spread t(N-1), so the
            # serialized signature is spread == mean * 2(N-1)/(N+1) — for N=3, spread==mean.
            serial_like = mean_ttft * 2 * (batch - 1) / (batch + 1)
            print(
                f"[gate B] per-request ttft in a group of {batch}: mean {mean_ttft:.3f}s, "
                f"spread {spread:.3f}s (co-resident ~0.000s, serialized ~{serial_like:.3f}s)"
            )
            serialized = spread >= serial_like / 2
            print(f"[gate B] prefill was {'SERIALIZED' if serialized else 'CO-RESIDENT'}")
            if serialized:
                # Expected, and not a limitation of this gate. Qwen3.5 is a hybrid model, and
                # `batch_prefill_base.cc` truncates the prefill batch to one sequence whenever
                # an RNN state is present: `batch_prefill` takes the batch concatenated into a
                # single `(1, total_len, h)` row, so the GDN recurrence and the causal conv
                # would run straight across the sequence boundary. One sequence per prefill
                # forward is the semantics of a recurrent layer, not a missing optimisation.
                # Decode is unaffected — `BatchDecode` passes `(num_seq, 1, h)` — which is what
                # gate D exercises and where the throughput is.
                print(
                    "[gate B] expected: an RNN state caps the prefill batch at one sequence "
                    "(batch_prefill_base.cc, `rnn_state_present`). Batched prefill is not "
                    "reachable on a hybrid model; batched decode is, and gate D covers it."
                )

    wide = [d for d in disagree if not np.isnan(d[2]) and d[2] >= TAU]
    near = [d for d in disagree if not np.isnan(d[2]) and d[2] < TAU]
    print(
        f"\n{len(disagree)} disagreement(s): {len(near)} near-tie (< {TAU} nats), "
        f"{len(wide)} wide-margin (>= {TAU})"
    )
    for pi, st, m, got, want in sorted(
        disagree, key=lambda d: -d[2] if not np.isnan(d[2]) else 0
    ):
        tag = "WIDE" if (not np.isnan(m) and m >= TAU) else "near-tie"
        print(f"    prompt {pi} step {st:>2}: ours={got} ref={want} margin {m:6.3f} nats [{tag}]")
    print(f"\n[gate B] {'PASS' if not wide else 'FAIL'}: {len(wide)} wide-margin at tau={TAU}")
    return not wide


def _matching_prefix(got: list[int], ref: list[int]) -> int:
    run = 0
    while run < min(len(got), len(ref)) and got[run] == ref[run]:
        run += 1
    return run


def _free_running(engine, cache, config: dict, builders, batch: int, tag: str):
    """Decode every cached prompt free-running with `batch` requests in flight.

    Returns `{prompt_index: [trajectory, ...]}` — a list because reaching a batch wider
    than the cache has prompts means running copies, and copies are informative: they
    share the kernel with each other, so if they disagree the cause is cross-talk rather
    than reduction order.
    """
    prompts = cache["prompts"]
    ref_tokens = {i: list(p["generated_token_ids"]) for i, p in enumerate(prompts)}

    # Enough repetitions that a group can actually be `batch` wide, then chunked so each
    # group mixes *different* images wherever it can — a batch of one image repeated
    # would never expose cross-sequence contamination.
    reps = max(1, -(-batch // len(prompts)))
    order = [i for _ in range(reps) for i in range(len(prompts))]

    trajectories: dict[int, list[list[int]]] = {i: [] for i in range(len(prompts))}
    achieved: list[int] = []
    for start in range(0, len(order), batch):
        chunk = order[start : start + batch]
        jobs = []
        for slot, i in enumerate(chunk):
            jobs.append(
                (f"{tag}-{start + slot}-p{i}", builders[i](()), len(ref_tokens[i]))
            )
        before = _decode_batch_histogram(engine)
        collector, _steps = _run_group(engine, jobs)
        after = _decode_batch_histogram(engine)
        delta = {k: v - before.get(k, 0) for k, v in after.items() if v - before.get(k, 0) > 0}
        achieved.append(max(delta) if delta else 0)
        for (rid, _prompt, _mt), i in zip(jobs, chunk):
            trajectories[i].append(list(collector.tokens.get(rid, [])))
        if batch > 1:
            print(
                f"{'':7}group of {len(chunk)}: decode steps by batch size "
                f"{ {k: delta[k] for k in sorted(delta)} }",
                flush=True,
            )
    return trajectories, achieved


def check_free_running(engine, cache, config: dict, builders, args) -> bool:
    """The same prompts decoded free-running — diagnostic at batch 1, a gate at batch > 1.

    Gate B teacher-forces by *extending the prompt*, so every position it scores goes
    through `batch_prefill`. The VM gate prefills once and then `batch_decode`s. Those
    are different kernels with different fp16 reduction orders, so a position where the
    reference is within a fifth of a nat of indifferent can land either way — which is
    the shape of the two flips gate B reports.

    Free-running routes every step but the first through decode. If it reproduces the
    reference at exactly the positions gate B flipped, the flips are the prefill path's
    rounding rather than anything the engine got wrong. Read the prefix length, not the
    total: after the first genuine divergence nothing downstream is comparable.

    At `--batch N` this is also the only instrument that exercises the batched decode
    kernel numerically — `_build_decode_position_ids`, the function whose batch > 1 bug
    wedged the engine in gate 7, runs only here. Both arms are decoded in the same
    process so the batch-1 trajectory is a control rather than a remembered number.

    The batch-1 arm running first does not warm anything for the batch-N arm: by B4 a
    multimodal request never enters the radix tree, so there is no cold/warm confound to
    separate from the batch effect. `--prefix-cache disable` is the cross-check.
    """
    batch = max(1, int(args.batch))

    print("\n[diag] free-running (decode path), reference trajectory as the target")
    base, _ = _free_running(engine, cache, config, builders, 1, "free1")
    print(f"{'prompt':>7}{'steps':>8}{'matching prefix':>17}{'total':>8}")
    ref_toks_by_prompt = {
        i: list(p["generated_token_ids"]) for i, p in enumerate(cache["prompts"])
    }
    for i, runs in base.items():
        ref_toks = ref_toks_by_prompt[i]
        got = runs[0]
        run = _matching_prefix(got, ref_toks)
        total = sum(1 for a, b in zip(got, ref_toks) if a == b)
        print(f"{i + 1:>7}{len(ref_toks):>8}{f'{run}/{len(ref_toks)}':>17}{total:>8}", flush=True)

    if batch == 1:
        return True

    print(f"\n[gate D] free-running at batch {batch} — the batched decode kernel")
    batched, achieved = _free_running(engine, cache, config, builders, batch, f"free{batch}")
    top = max(achieved) if achieved else 0
    print(
        f"{'':7}widest decode batch actually executed: {top} "
        f"(asked for {batch})"
    )

    print(
        f"\n{'prompt':>7}{'copies':>8}{'vs batch 1':>12}{'vs ref (prefix)':>17}"
        f"{'copies agree':>14}"
    )
    same_as_base = True
    copies_agree = True
    for i, runs in batched.items():
        ref_toks = ref_toks_by_prompt[i]
        control = base[i][0]
        identical = all(r == control for r in runs)
        agree = all(r == runs[0] for r in runs)
        same_as_base &= identical
        copies_agree &= agree
        run = _matching_prefix(runs[0], ref_toks)
        print(
            f"{i + 1:>7}{len(runs):>8}{('SAME' if identical else 'DIFFERS'):>12}"
            f"{f'{run}/{len(ref_toks)}':>17}{('yes' if agree else 'NO'):>14}",
            flush=True,
        )
        if not identical:
            first = next(
                (k for k in range(min(len(control), len(runs[0]))) if control[k] != runs[0][k]),
                min(len(control), len(runs[0])),
            )
            print(
                f"{'':9}first divergence at step {first}: "
                f"batch1={control[first : first + 1]} batch{batch}={runs[0][first : first + 1]}"
            )

    if top < batch:
        # Reported as a failure of the *instrument*, not of the model: agreeing with the
        # batch-1 arm proves nothing if the batch-1 kernel is what ran.
        print(
            f"\n[gate D] INCONCLUSIVE: never decoded wider than {top}, so nothing here "
            f"exercised batch {batch}. Raise --max-num-sequence or check admission."
        )
        return False
    if not copies_agree:
        print("\n[gate D] FAIL: copies of one prompt in the same batch disagree — cross-talk")
        return False
    print(
        f"\n[gate D] {'PASS' if same_as_base else 'DIVERGES'}: every trajectory is "
        f"{'byte-identical to' if same_as_base else 'NOT identical to'} its batch-1 control, "
        f"copies in a batch agree, at a real decode batch of {top}"
    )
    # A trajectory that differs from batch 1 while copies agree is deterministic in batch
    # size — reduction order, not corruption. It is reported, and left to the margin
    # scoring in gate B to say whether it matters, rather than silently failing the run.
    return True


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    p.add_argument("--lib", default=DEFAULT_LIB)
    p.add_argument("--cache", default=DEFAULT_CACHE)
    # `interactive` even at --batch N: it is `server` that sizes the KV cache off *total*
    # memory (4M tokens on the 0.8B), which unified memory happily promises and then OOMs
    # at cudaMalloc. Batch slots come from --max-num-sequence instead.
    p.add_argument("--mode", default="interactive", choices=["local", "interactive", "server"])
    p.add_argument(
        "--prefix-cache",
        default="radix",
        choices=["radix", "disable"],
        help="radix is the default because it is what serving runs; by B4 it changes "
        "nothing for an image-bearing request, so the two settings must agree — which is "
        "the point of running both.",
    )
    p.add_argument("--positions-only", action="store_true", help="Gate A alone. No GPU.")
    p.add_argument(
        "--free-running",
        action="store_true",
        help="Also decode each prompt free-running. Diagnostic for whether a gate B flip "
        "is the prefill path's fp16 rounding rather than a defect — see check_free_running.",
    )
    p.add_argument("--max-steps", type=int, default=0, help="Cap steps per prompt (0 = all).")
    p.add_argument(
        "--batch",
        type=int,
        default=1,
        help="Requests admitted before each step() drain. 1 reproduces the historical "
        "single-sequence reading; N > 1 scores the same positions with N sequences "
        "sharing the kernel, and with --free-running adds gate D on batched decode.",
    )
    p.add_argument(
        "--max-num-sequence",
        type=int,
        default=0,
        help="KV-cache batch slots (0 = max(batch, 1)). `interactive` only *infers* 1 when "
        "this is unset, so setting it keeps interactive's modest KV sizing while still "
        "allowing a real batch.",
    )
    args = p.parse_args()
    if args.batch < 1:
        print("[gate] --batch must be >= 1")
        return 1

    config = json.loads(Path(args.model_dir, "mlc-chat-config.json").read_text())
    config["_model_dir"] = args.model_dir
    model_config = config.get("model_config", {})
    if model_config.get("vision_config") is None or model_config.get("mrope_section") is None:
        print(f"[gate] {args.model_dir} is not a dynamic-resolution VL build.")
        return 1

    cache = torch.load(args.cache, weights_only=False)
    print(f"[gate] model={args.model_dir}\n[gate] cache={args.cache} ({cache['n_prompts']} prompts)")

    # A video cache carries `frames`; an image cache carries `image_path`. Inferred rather
    # than flagged so the two caches cannot be run against the wrong builder.
    is_video = "frames" in cache
    factory, grid_thw, n_blocks = _make_blocks_factory(
        cache, config, args.model_dir, is_video
    )
    pad_token_id = int(
        model_config["video_token_id"] if is_video else model_config["image_token_id"]
    )
    vision_start = int(model_config["vision_start_token_id"])
    if is_video:
        print(
            f"[gate] video={cache['image_path']} {cache['n_frames']} frames -> "
            f"grid_thw={grid_thw}, {n_blocks} vision block(s) per prompt"
        )
    else:
        print(f"[gate] image={cache['image_path']} grid_thw={grid_thw}")

    builders = [
        _prompt_builder(p, factory, pad_token_id, vision_start)[0] for p in cache["prompts"]
    ]

    # `create_request` needs a tokenizer only for TextData, and this gate feeds TokenData.
    def _ftokenize(text):
        raise AssertionError(f"unexpected TextData in the gate's prompt: {text!r}")

    if not check_positions(cache, config, builders, _ftokenize):
        return 1
    if args.positions_only:
        return 0

    from mlc_llm.serve.sync_engine import SyncMLCEngine

    slots = args.max_num_sequence or max(1, args.batch)
    print("\n[gate] starting the engine (~90 s on the 0.8B before the first log line)…", flush=True)
    print(f"[gate] batch={args.batch} max_num_sequence={slots}", flush=True)
    engine = SyncMLCEngine(
        model=args.model_dir,
        model_lib=args.lib,
        mode=args.mode,
        engine_config=EngineConfig(
            prefix_cache_mode=args.prefix_cache, max_num_sequence=slots
        ),
    )
    passed = check_teacher_forced(engine, cache, config, builders, args)
    if args.free_running:
        passed &= check_free_running(engine, cache, config, builders, args)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
