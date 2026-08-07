# Vision for Qwen3.6-35B-A3B in MLC-LLM — status and handoff

**Branch:** `qwen3_5` · **Sessions:** 2026-08-03 → 2026-08-06 · **Commits:** `8806349a`..`HEAD` (22)
**Companion docs:** [workplan-cuda-13.md](workplan-cuda-13.md) §24–§24.9 (measurements and traps),
[.claude/plans/phase10-vision-input.md](.claude/plans/phase10-vision-input.md) (original design, R-numbers)

---

## 1. Where this stands in one paragraph

The `Qwen/Qwen3.6-35B-A3B` checkpoint was always multimodal and MLC had been compiling it as
`qwen3_5_moe_text`, silently dropping 333 `model.visual.*` tensors. **It now runs vision.**
`qwen3_5_moe_vl` is built, converted, compiled, and gated: the 27-block vision tower matches HF
within 1.97× of the measured fp16 precision floor, and end to end the model's implementation is
**exact** — proven by an unquantized 0.8B control scoring 184/184 teacher-forced at logit
correlation 0.99995 on the identical code path. All three serving blockers are fixed
(`ImageData`, `Model::ImageEmbed`, and mRoPE through prefill and decode), and **an ordinary
OpenAI-shaped request now works**: `qwen3_5_vl` renders a message with an `image_url` part
byte-exactly against HF's own chat template, and the 0.8B answers it through `MLCEngine`. **The
serving path is now proven exact, not merely coherent** — the engine's own mRoPE array equals
HF's element for element, and free-running decode through the engine reproduces the reference
trajectory 184/184 with no divergence at all. B4's feared prefix-cache hazard turns out not to
exist — images never enter the radix tree at all. Gate 7 then put a real HTTP server in front of
it and found the one thing every single-sequence gate had missed: **concurrent requests wedged
the engine**, because `_build_decode_position_ids` asked the KV cache for one sequence's
positions and got handed a batch. Fixed, and the rebuilt 0.8B now serves 4 concurrent requests
while still scoring exactly what it did before.

A numerical gate has since been run at a *verified* decode batch of 3 on the 0.8B and every
trajectory is byte-identical to its batch-1 control (§5.5.1). The 35B was rebuilt on the fix
and then turned out never to have been fixable this way: its `batch_decode` is pinned to a
literal batch of 1 to keep a 51× MoE gemv specialisation, so it is single-sequence by
construction, not by bug (§5.5.2).

**Video works too, and needed no engine change at all.** Qwen3.5 splits a clip into one `t == 1`
block per **temporal patch** (a frame pair) with a timestamp before each, rather than using
Qwen2.5-VL's `[T, h, w]` + `second_per_grid_ts`; the tower treats each patch as its own attention
window, so a clip is simply N `ImageData` plus text and every existing path already handled it.
Against an HF reference built with a clip it scores **29/29 teacher-forced with free-running
reproducing the trajectory completely** (§5.6).

**Video now accepts real containers too** — mp4/mkv/webm through PyAV, decoding only the frames
sampling keeps rather than the whole clip (§5.6).

**And the 35B tower is 36.5% faster: 976.97 → 620.02 ms.** Flash attention had never run on it,
because `supported()` demanded `head_dim % 16 == 0` and the tower's is 72. The kernel was fine;
the *tile* was the problem, and specifically `TX`, which the original six-way sweep never varied.
A proper sweep found a tile for head_dim 72 that beats the shipping head_dim 64 one (1.88 vs
1.75 TFLOP/s). That also retires the standing claim that static shape specialization is worth
34% on this model — it was worth 34% only against the 406 MB score tensor flash never
materializes, and is worth 4.7% now (§3, §5.7).

**Bottom line: the model is correct, measurable, and servable to an ordinary client over HTTP —
images and video, containers or frame lists, the 0.8B single or concurrent, the 35B
single-sequence by design. There is no known correctness gap left.** Four things that read as
gaps are design constraints, each now named where someone will trip over it: the 35B's batch-1
decode (a 51× MoE gemv specialisation, §5.5.2), batched prefill (an RNN state cannot run a
forward across a sequence boundary, §5.5.1), prefix caching for VL requests (images never enter
the radix tree, §5.2), and `qwen2_5_vl`, which is unreachable code rather than a buggy model
(§1.5). The largest open item is now perf: concurrent VL ttft is additive.

---

## 1.5 Start here in a fresh session

**There is no known correctness gap left.** Images and video both work, both are gated against
HF, and every remaining item is discretionary. If you are picking this up cold, the two things
worth reading before touching anything are the design constraints below and §6's traps.

### Nothing here is blocked. What you might do next, in the order I would

| | | cost |
|---|---|---|
| 1 | **Porting Qwen2.5-VL** — if that model is wanted. Not a revival: `qwen2_5_vl` has no vision tower at all (see the constraints block), so this means writing one, plus preprocessing, a loader, `image_embed` and its C++ wiring. Comparable to the whole Qwen3.5-VL effort in this document | multi-session |
| — | **There is nothing else.** Every other item is closed: the video container decoder (§5.6), the flash tile and with it *all* remaining VL perf (§5.7), `qwen2_5_vl_model.py:416` (below), the diag collection error, and the `video_min_pixels`/`video_max_pixels` config stamp — both shipped configs now carry them, verified as a byte-level no-op against the built-in fallbacks | — |

**Do not go looking for a latency win.** §5.7 closes concurrent VL ttft with measurements: 94% of
wall clock at concurrency 8 is already GPU time, prefill scales exactly linearly, offloading
prompt processing off the event loop measured **identical**, and batching the tower across
images is algebraically zero. Two of those were built and thrown away. The tower was the only
lever and it has been pulled.

### Four things that look like gaps and are design constraints

Each is named at the place someone would trip over it, because each cost time to rediscover:

* **The 35B cannot decode at batch > 1** — `batch_decode` is compiled with batch pinned to a
  literal `1` so the MoE block's `if num_tokens == 1:` folds into `dequantize_gemv`, a deliberate
  51× win at b=1. Serve it at `max_num_sequence=1` **permanently**; lifting it is a perf trade,
  not a repair. §5.5.2. A previous handoff claimed a rebuild would fix this and it cost a
  14-minute recompile to disprove — **grep the spec for `_decode(1, 1)` before rebuilding.**
* **Batched prefill cannot happen at all** — an RNN state caps the prefill batch at one sequence,
  because `batch_prefill` concatenates the batch into one `(1, total_len, h)` row and the GDN
  recurrence would run across the sequence boundary. Qwen3.5 is hybrid at both sizes. §5.5.1.
* **VL requests never prefix-cache** — an image-bearing request never enters the radix tree, so
  it is safe by construction and reuses nothing. Text prompts on a VL build do cache. §5.2.
* **`qwen2_5_vl` is not a VL model — it has no vision tower.** Its `get_default_spec` is
  `embed / prefill / decode / batch_prefill / batch_decode / batch_verify`: **no `image_embed`**.
  `Qwen25VLVisionTokenConfig` and `Qwen25VLVisionGridConfig` are config dataclasses, and the only
  things read out of `vision_config` are `spatial_merge_size`, `temporal_patch_size` and
  `tokens_per_second` — all of it for mRoPE position arithmetic. `python/mlc_llm/model/vision/`
  holds `clip_vision.py` and `qwen3_vl_vit.py` and nothing else; there is no Qwen2.5-VL ViT in
  the tree. So it is a **text-only LM carrying Qwen2.5-VL's position convention**, and it cannot
  see an image.

  Three further things sit on top of that, each of which would independently stop it: it has no
  entry in `model.py`'s `MODELS` (`git log -S` says it never has), so no CLI path can target it;
  the module has no loader for the checkpoint's 824 tensors; and it is pure-attention, so
  `require_mrope_positions_` is true for it while the *non-hybrid* prefill and decode branches in
  `cpp/serve/model.cc` `ICHECK`-abort on exactly that predicate (`6b52b73f` added those guards
  and says so).

  Its position plumbing was fixed anyway (`a17d734c`, three bugs including a decode delta that
  was a folded constant zero) because the trap was worth defusing — but **it changed nothing
  observable, and it cannot.** ⚠ A previous handoff priced reviving this as "a registration, two
  threaded C++ branches, a checkpoint, a conversion and a compile". **That was wrong.** Making
  Qwen2.5-VL work means writing its vision tower from scratch — window attention with
  `fullatt_block_indexes`, its own merger and rotary, architecturally different from the Qwen3-VL
  tower already here — plus Qwen2.5's `smart_resize` preprocessing, a loader, `image_embed` and
  its C++ wiring, and a reference gate. That is the whole of what §2–§5 of this document
  describes, for a second model family.

### What the latest session added

The whole of §1.5's old work queue, and the perf item turned out to be one constant.

| | |
|---|---|
| **35B tower −36.5%** | 976.97 → 620.02 ms. Flash attention now runs at head_dim 72; `TX` was the lever the original six-way sweep never varied (§5.7). Rebuilt as `lib_vl_flash72.so` and A/B'd: teacher-forced agreement unchanged at 238/250 (§3) |
| **claim retired** | static shape specialization is *not* worth 34% on the 35B. That was the 406 MB score tensor flash never materializes; on top of flash it is 4.7%, back in line with §20.8 (§3) |
| **mp4 decodes** | via PyAV, decoding only the frames sampling keeps rather than the whole clip — a long clip never lands on the heap (§5.6) |
| **finding** | `qwen2_5_vl` is unreachable code, not a latently buggy model: no `MODELS` entry, and the C++ non-hybrid paths `ICHECK`-abort for it. Its three position bugs are fixed anyway; fixing them changed nothing observable |
| tile discipline | head_dim 64 keeps its *slower* proven tile on purpose — the faster one costs the 0.8B control's free-running exactness for 7 ms (§5.7) |

### What the session before it added

Positions, preprocessing, prompt assembly, the `video_url` surface, an end-to-end run, and
token-level parity for **video**; a batch > 1 numerical gate for images; the 35B rebuild; and two
live bugs found along the way.

| | |
|---|---|
| video parity | **29/29 teacher-forced**, free-running reproduces the reference completely, on 2-block prompts (§5.6) |
| batch > 1, images | 182/184 teacher-forced and **5/5 trajectories byte-identical** to batch 1, at a *verified* decode batch of 3 (§5.5.1) |
| 35B | rebuilt as `lib_vl_batchfix.so`; found batch-1 by design (§5.5.2) |
| **bug found** | torchvision **v1 vs v2** `resize` are different resamplers and HF binds v2. Image `pixel_values` vs HF went `8.09e-3` → **`2.43e-4`**; the gate's 1e-2 tolerance had been absorbing it. Trap 23 |
| **bug found** | the engine gate's docs claimed the radix cache carried teacher-forced requests; B4 had disproved that and never updated it |
| **claim withdrawn** | §5.4's "deterministic in batch size" flip did not reproduce — 30/30 concurrent answers matched their batch-1 baselines. Intermittent and **unexplained**; the observations stand, the conclusion does not |

Two smaller things worth knowing before re-running anything: the video reference cache is built
with **4 frames on purpose** (8 is a `(4, 42, 44)` grid and OOM-kills the HF reference silently),
and `vl_serve_http_gate.py` **fails on a cold server** for reasons unrelated to what it tests
(trap 21) — run it twice and read the second result.

### Which artifacts are current

| | use | note |
|---|---|---|
| `dist/qwen3_5-0.8B-vl-q0f16/lib_vl5.so` | **the 0.8B VL** | rebuilt on the §5.7 tile table. Byte-for-byte the same kernel as `lib_vl4.so` — head_dim 64 deliberately kept its proven tile — and re-gated to prove it: 184/184 teacher-forced, 184/184 free-running, gate D at a verified decode batch of 3 |
| `dist/qwen3_5-0.8B-vl-q0f16/lib_vl4.so` | the previous 0.8B VL | equivalent; kept for A/B. `lib_vl3.so` is the pre-concurrency-fix lib |
| `dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl_flash72.so` | **the 35B VL** | **flash attention at head_dim 72** (§5.7) — the tower goes 976.97 → 620.02 ms. Also carries the `_build_decode_position_ids` fix. Still **batch-1 only** (§5.5.2) |
| `dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl_batchfix.so` | the previous 35B VL | pre-flash; the A/B baseline for the 36.5% |
| `dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so` | the 35B VL before that | pre-concurrency-fix. All three behave identically at batch 1, which is the only batch this model has |
| `dist/qwen3_5-0.8B-q0f16/lib.so` | text-only 0.8B | the concurrency control that isolated §5.5 |
| both `mlc-chat-config.json` | regenerated on `qwen3_5_vl` | + `min_pixels`/`max_pixels`; diff vs the old ones is exactly that, so the libs are unaffected. ⚠ **neither carries `video_min_pixels`/`video_max_pixels` yet** — `gen_config` now stamps them, but these configs predate that, so the video path falls back to the correct built-in constants. Re-run `gen_config` to have them in the file |
| `reference_outputs_vl5.pt` | the **image** reference | 5 prompts, one vision block each |
| `reference_outputs_vl_video.pt` | the **video** reference | 3 prompts, **2 vision blocks each** — the only reference with multi-block prompts. 4-frame panning clip, 14 MB |
| `reference_outputs_vl5_35b.pt` | the 35B image reference | built from the fp8 release |

---

## 2. What works today

| | state |
|---|---|
| `qwen3_5_moe_vl` model + loader + registration | ✅ 876 params, 1026 HF tensors, **0 missing**, **333/333 visual** |
| `q4f16_1` with an fp16 tower | ✅ 241 quantized text params, all 333 visual params fp16 (0.83 GiB) |
| Converted weights | ✅ `dist/qwen3_6-35B-A3B-vl-q4f16_1/` — 19.019 GB, 4.544 bits/param, 217 shards |
| Compiled lib | ✅ `lib_vl_flash72.so`, `MLC_MOE_GEMM_V2=1`, 22.0 GB with a 4K KV cache. Flash at head_dim 72 (§5.7); earlier builds `lib_vl_batchfix.so` / `lib_vl.so` are the same size |
| Vision tower correctness | ✅ 1.97× / 1.73× of the measured fp16 floor (0.8B control 2.18× / 2.34×) |
| End-to-end correctness | ✅ implementation exact — see §4 |
| mRoPE position ids | ✅ `get_mrope_position_ids` matches HF **exactly**, regression-tested |
| `ImageData` for dynamic resolution | ✅ carries `pixel_values` + `{pos_embeds, rotary_cos, rotary_sin}` + `grid_thw`, derived token count |
| `Model::ImageEmbed` | ✅ branches; llava/phi3v leg untouched |
| mRoPE through prefill and decode | ✅ **B3 done** — computed at admission, sliced per chunk, forwarded into the model |
| Text-only 35B unaffected | ✅ exported IR **byte-identical** across 69,250 lines pre/post change |
| **Serving through the engine** | ✅ **exact** — the engine's own mRoPE positions match HF element for element, and free-running decode reproduces the reference **184/184** (§5.4) |
| VL chat template | ✅ **B5 done** — `qwen3_5_vl` / `qwen3_5_vl_nothink`, **byte-exact vs HF's `chat_template.jinja`** |
| Image pixel budget in the config | ✅ **B5** — `min_pixels` / `max_pixels` from `preprocessor_config.json`; a 4K image was losing 8.7× of its grid (§6.14) |
| Prefix-cache safety across differing mRoPE deltas | ✅ **B4 — the premise does not hold**: multimodal requests never enter the radix tree (§5.2). Safe by construction; the construction is now named |
| Prefix caching *for* VL requests | ❌ by design — a VL turn reuses nothing and re-prefills the image (2.1 s on the 35B). Text prompts on a VL build **do** cache now (§5.5) |
| **Concurrent serving, 0.8B** | ✅ `_build_decode_position_ids` wedged the engine at batch > 1 (§5.5); fixed, rebuilt, and now **numerically gated at a verified decode batch of 3** (§5.5.1) |
| **Concurrent serving, 35B** | ❌ **impossible by design, not broken** — `batch_decode` is pinned to a literal batch of 1 for a 51× MoE gemv win (§5.5.2). Serve at `max_num_sequence=1` |
| Numerical parity at batch > 1 | ✅ 0.8B: 182/184 teacher-forced and 5/5 trajectories byte-identical to batch 1 (§5.5.1). Batched **prefill** is capped at one sequence by the RNN state and cannot be exercised at all — by design, not omission |
| `mlc_llm serve` over HTTP | ✅ one image, two images in one message, and concurrent different images (§5.4 gate 7); the 35B verified on the rebuilt lib at `max_num_sequence=1` |
| Video — mRoPE positions | ✅ **exact vs HF**, 13 layouts + 6 inertness cases, no GPU (§5.6). Contract: one `[1, h, w]` row per **temporal patch** (frame pair); Qwen3.5 splits per patch rather than using Qwen2.5's `[T, h, w]` |
| Video — preprocessing | ✅ **`preprocess_video`, exact vs HF's `Qwen3VLVideoProcessor`** — 23 cases, no GPU (§5.6). Own volume-based resize rule and own pixel budget (25165824 / 4096) |
| Video — prompt assembly | ✅ **done** — a clip is N `ImageData` plus timestamp text; the tower is per-patch independent (measured 0.0), so **no C++ / `VideoData` was needed** (§5.6) |
| Video — `video_url` request surface | ✅ **done** for GIF/WebP/APNG and frame lists; `gen_config` stamps the video budget (§5.6). A real container raises with the install line |
| Video — end to end | ✅ **a clip runs through the tower and the LM** — `vl_video_gate.py`, 4 checks incl. bit-exact static-clip equivalence (§5.6) |
| Video — token-level parity vs HF | ✅ **29/29 teacher-forced and free-running complete**, on 2-block prompts (§5.6) |
| Video — container decoder | ❌ a dependency decision (`pip install av`); GIF/WebP/APNG and frame lists work without it |

### Reproduce the build

```bash
source .envrc.local                      # nothing is on PATH without this
SNAP=$(python3 -c "import glob;print(glob.glob('$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/*')[0])")
python -m mlc_llm convert_weight "$SNAP" --quantization q4f16_1 \
  --model-type qwen3_5_moe_vl --device cuda:0 -o dist/qwen3_6-35B-A3B-vl-q4f16_1
python -m mlc_llm gen_config "$SNAP" --quantization q4f16_1 --model-type qwen3_5_moe_vl \
  --conv-template qwen3_5_vl --output dist/qwen3_6-35B-A3B-vl-q4f16_1
MLC_MOE_GEMM_V2=1 python -m mlc_llm compile \
  dist/qwen3_6-35B-A3B-vl-q4f16_1/mlc-chat-config.json \
  --device cuda --opt "flashinfer=1;cublas_gemm=1;cudagraph=1" \
  -o dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so     # ~18 min — REQUIRED, see §5.5
```

⚠ Both `dist/` and `reference_outputs*.pt` are **gitignored**. A fresh clone has neither the
19 GB of weights nor the reference cache; both must be regenerated.

### Run the gates

**The 60-second sweep first** — everything that needs no GPU and no weights. If this is green the
tree is healthy; if it is not, nothing below will make sense.

```bash
source .envrc.local     # nothing is on PATH without it
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/multimodal tests/python/op/test_mrope.py \
  tests/python/conversation_template/test_qwen3_5_vl_template.py -q     # 98 passed
python scripts/vl_engine_parity_gate.py --positions-only                          # gate A, images
python scripts/vl_engine_parity_gate.py --cache reference_outputs_vl_video.pt --positions-only
python scripts/vl_video_gate.py --prompt-only                                     # video, CPU half
```

Everything else, by what it proves:

```bash
# vision tower vs HF, ~4 GB, no model compile         (0.8B is the known-good control)
python scripts/vit_tower_parity.py --config 35B
python scripts/vit_tower_parity.py --config 0.8B

# end-to-end, teacher-forced + margin-scored          (THE gate for the 35B)
python scripts/vl_teacher_forced_gate.py                       # 35B, defaults
python scripts/vl_teacher_forced_gate.py --model-dir dist/qwen3_5-0.8B-vl-q0f16 \
  --lib dist/qwen3_5-0.8B-vl-q0f16/lib_vl5.so --cache reference_outputs_vl5.pt

# a running server: images over HTTP, multi-image, concurrency   (gate 7, §5.4)
python -m mlc_llm serve dist/qwen3_5-0.8B-vl-q0f16 \
  --model-lib dist/qwen3_5-0.8B-vl-q0f16/lib_vl5.so --mode local --port 8003 &
python scripts/serve_concurrency_probe.py --url http://127.0.0.1:8003   # the isolating control
python scripts/vl_serve_http_gate.py      --url http://127.0.0.1:8003 --max-side 0
#   ⚠ run this TWICE and read the second result — on a cold server step 1's baseline pays
#   image-path warmup and steps 3/4 diff against it for reasons unrelated to concurrency
#   (trap 21). The 35B must be served at max_num_sequence=1 with --concurrency 1 (§5.5.2).

# what the radix cache does with an image                      (B4, §5.2 — needs the 35B)
python scripts/vl_prefix_cache_probe.py --model-dir dist/qwen3_6-35B-A3B-vl-q4f16_1 \
  --lib dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl_flash72.so

# the ENGINE's own positions + teacher-forced agreement       (THE gate for serving, §5.4)
python scripts/vl_engine_parity_gate.py --positions-only      # gate A alone, no GPU, instant
python scripts/vl_engine_parity_gate.py --free-running        # ~3 min on the 0.8B
python scripts/vl_engine_parity_gate.py --prefix-cache disable   # must agree with radix

# batch > 1: same positions, N sequences sharing the kernel   (gate D, §5.5.1)
python scripts/vl_engine_parity_gate.py --batch 3 --free-running   # ~6 min on the 0.8B
#   reports the decode batch it ACTUALLY reached and says INCONCLUSIVE, not PASS, if < N.
#   Do NOT point this at the 35B: its batch_decode is pinned to batch 1 (§5.5.2).

# serving end to end through the engine, as an ordinary chat completion  (B3 + B5)
python scripts/vl_serve_smoke.py --prompt-only   # the template check alone — no GPU, ~5 s
python scripts/vl_serve_smoke.py --repeat 2      # repeat 2 makes the second run hit the radix cache
python scripts/vl_serve_smoke.py --nothink --max-tokens 60   # one-line answer instead of reasoning
python scripts/vl_serve_smoke.py --text-only     # same lib must still serve plain text

# the chat template vs HF's own chat_template.jinja   (THE gate for B5; no GPU, no tower)
python tests/multimodal/test_vl_chat_template_vs_hf.py

# preprocessor vs HF, including the resize budget on a 4K image (no GPU)
python tests/multimodal/test_preproc_parity.py

# mRoPE positions vs HF, and the vision-start marker guard (no GPU, no model)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/multimodal/test_mrope_position_ids_vs_hf.py \
  tests/multimodal/test_mrope_payload_marker_check.py \
  tests/python/conversation_template/test_qwen3_5_vl_template.py -q

# VIDEO token-level parity vs HF, on 2-block prompts          (§5.6)
python validate.py --reference-vl-video --model Qwen/Qwen3.5-0.8B --device cuda:0   # ~4 min
python scripts/vl_engine_parity_gate.py --cache reference_outputs_vl_video.pt --free-running
#   ⚠ --vl-video-frames 8 is NOT affordable here: (4,42,44) = 7392 patches OOM-kills the HF
#   reference silently, with no traceback. 4 frames = 2 blocks, which is all multi-block needs.

# a VIDEO through the tower and the LM                        (§5.6; ~3 min on the 0.8B)
#   add --container mp4 to run the same four checks through PyAV instead of PIL
python scripts/vl_video_gate.py --prompt-only   # checks 1-2 alone: no GPU, seconds
python scripts/vl_video_gate.py --nothink       # all four

# VIDEO: positions, preprocessing, and whole-prompt assembly, all vs HF
#        (§5.6; no GPU, no weights, no video file — synthetic frames, ~27 s for all three)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/multimodal/test_mrope_video_vs_hf.py \
  tests/multimodal/test_video_preproc_parity.py tests/multimodal/test_video_prompt_assembly.py \
  tests/multimodal/test_video_url_surface.py -q

# tests/multimodal/test_vit_parity_diag.py used to error at COLLECTION and take the whole
# directory with it — fixed in 3fd48f19; no --ignore needed. It is a printing diagnostic, and
# `reference_outputs_vl.pt` is a real cache from `validate.py --reference-vl` (NOT a stale name
# for `_vl5`, which is the separate 5-prompt cache); run that first if you want its output.

# the flash tile: verify the SHIPPED kernel vs NumPy, then time it   (§5.7)
python scripts/vit_flash_tir.py                             # head_dim 64, the 0.8B
python scripts/vit_flash_tir.py --head-dim 72 --heads 16    # head_dim 72, the 35B
python scripts/vit_flash_tir.py --head-dim 72 --heads 16 --sweep   # where _TILES came from

# tower cost, no compile
python scripts/vit_tower_bench.py --config 35B
```

Rebuilding the 35B reference cache (~15 min, needs ~40 GB free — see §6):
```bash
python validate.py --reference-vl5 --model Qwen/Qwen3.6-35B-A3B-FP8 \
  --device cuda:0 --vl5-cache reference_outputs_vl5_35b.pt
```

---

## 3. Performance — the tower dominates ttft

At the cat fixture's 2520 patches. Fidelity bar met: the 0.8B leg of `vit_tower_bench.py` reads
178.94 ms against §23's measured 172.7 (**1.04×**), and materializes exactly 153/333 weight
tensors on the two checkpoints.

| leg | 0.8B | 35B-A3B |
|---|---:|---:|
| symbolic + flash (**as both ship now**) | **178.8 ms** | **620.0 ms** ← *was impossible* |
| symbolic, no flash | 222.12 | 976.97 ← *as the 35B compiled before* |
| static shapes + flash | 173.70 | 591.05 |

**Flash attention now runs on the 35B tower, and that is where the time went: −357 ms, −36.5%.**
It could not run before, and the reason was a guard, not the kernel —
[`vit_flash_attn.supported()`](python/mlc_llm/op/vit_flash_attn.py) demanded
`head_dim % 16 == 0` and the 35B tower's is 1152/16 = **72**. No flag, no warning. §24.3 read
that correctly as "item 0r's −13.5% does not transfer" and then priced *porting* the tile at
~190 ms; what it did not do was vary `TX`, and `TX` is the whole lever. See §5.7.

That also **retires §24.4's inversion.** Static shape specialization measured 34.1% on the 35B
(979 → 646) against 2.9% on the 0.8B, which read as "§20.8's ⚠ do not start inverts on the
bigger model". It does not. The 34% was the `(16, 2520, 2520)` fp32 score tensor — 406 MB — that
symbolic `seq_len` made dlight tile blind, and flash never materializes it at all. On top of
flash, static shapes are worth **4.7%** (620.0 → 591.05), back in line with §20.8's original
finding, and they cost the dynamic resolution the tower exists for. Flash alone (620.0) already
beats static-shapes-without-flash (645.5) while staying symbolic.

Expect 35B VL ttft ≈ **620 ms embed + prefill**, down from 979.

The 35B was rebuilt on this kernel as `lib_vl_flash72.so` (22007.94 MB with a 4K KV cache, i.e.
identical to the previous builds, as an otherwise-unchanged build should be) and A/B'd against
the pre-flash lib **in the same session**, because this gate moves run to run:

| 35B teacher-forced | agreement | near-tie | wide-margin |
|---|---:|---:|---:|
| `lib_vl_batchfix.so`, pre-flash | 238/250 | 8 | 4 |
| `lib_vl_flash72.so`, flash | 238/250 | 9 | 3 |

Identical agreement, with one token crossing the τ=2.0 line in flash's favour — movement at the
noise level of a 4-bit model, not a change in behaviour. Note that §4's recorded **237/250 with
5 wide-margin does not reproduce today even on the pre-flash lib**, so treat that row as one
sample rather than a fixed number. The gate still reads FAIL, exactly as it did before: the
35B's flips are 4-bit rare-word recall (`8ce281ab`), and the unquantized 0.8B control is what
proves the implementation.

---

## 4. Correctness — what is proven, and how

`scripts/vl_teacher_forced_gate.py`, margin-scored at τ=2.0:

| | teacher-forced | near-tie | **wide-margin** | logit corr |
|---|---:|---:|---:|---:|
| 0.8B VL `q0f16` (control) | **184/184** | 0 | **0** ✅ | 0.99995 |
| 35B-A3B VL `q4f16_1` | 237/250 | 8 | **5** ❌ | 0.887–0.955 |

**The control is the argument.** The 0.8B runs the *identical* VL code path — same `image_embed`,
same mRoPE `position_ids`, same `_build_decode_position_ids` delta arithmetic, same loader — and
scores 100%. A structural fault cannot be present in one and absent in the other. At prefill,
where both sides are conditioned identically, the 35B's top-1 matches on **5/5** prompts with the
reference at rank 0 and its own margins 5.25–11.0 nats.

**All 5 wide-margin flips are the same word.** Every one lands inside the Latin binomial
*otocolobus manul*, spelled token by token (`(ot` → `ocol` → ` man`), at steps 33–44 while the 8
near-ties spread from step 10. Both models identify the animal correctly as a Pallas's cat. That
is 4-bit degradation of rare multi-token recall, not a defect — a quantization judgement, now
measured rather than assumed.

> ⚠ **Do not use `validate.py --greedy-parity-vl5` as the 35B's gate.** It decodes free-running,
> so after the first flip every position is incomparable — and the 35B's template opens a
> `<think>` block, so one reroute invalidates the whole reasoning chain. It reads **103/250 on an
> implementation that is exact**. It remains the right instrument for the 0.8B (short answers,
> 184/184).

If `q4f16_1`'s rare-word recall matters for the deployment, the untested lever is a
higher-precision quant for the VL build (`q4f16_g16e` was the 0.8B's calibration tier). Not
attempted.

---

## 5. What remains — ranked

**Do them in this order.** The section numbers are historical (B-numbers from phase10); the
ranking is not.

| # | | why here |
|---|---|---|
| 1 | **A video container decoder** ⬅ **START HERE**, if mp4 input is wanted | `pip install av` into `_load_video_frames`'s single extension point. Purely a dependency decision; GIF/WebP/APNG and frame lists already work. **There is no known correctness gap left** — see the struck rows |
| 2 | §5.7 perf | off the correctness path. §5.5.1's finding is the lever: concurrent VL ttft is additive, because prefill is one sequence per step and the tower does not overlap across requests |
| — | ~~Batched *prefill*, numerically~~ | ✅ closed as **impossible by construction** — an RNN state caps the prefill batch at one sequence (§5.5.1). Not measured because it cannot happen, not because nobody looked |
| — | ~~Recompile the 35B VL~~ | ✅ done — `lib_vl_batchfix.so`. It does **not** enable concurrency; the 35B is batch-1 by design (§5.5.2) |
| — | ~~A numerical gate at batch > 1~~ | ✅ done — §5.5.1. §5.4's batch-dependent answer did not reproduce and remains unexplained rather than attributed |

### 5.1 B3: mRoPE through the engine — ✅ **DONE**

All four steps landed. The 0.8B VL now answers a real image through `SyncMLCEngine`
("A cat is in this picture."), and the same lib serves a text-only prompt unchanged.

| step | where |
|---|---|
| 1. `create_request` FFI arity | `RequestFromPackedArgs` in [request.cc](cpp/serve/request.cc); both engines take the two trailing args packed, because tvm-ffi's typed unpacking is strict on arity and `SyncMLCEngine.create_request` is a public API that must keep working with three |
| 2. Compute at admission | `compute_mrope_payload` in [engine_base.py](python/mlc_llm/serve/engine_base.py), called from both `engine.py` sites and `sync_engine.py` |
| 3. Slice per chunk | `BuildMRoPEPositions` / `BuildMRoPEDeltas` in [action_commons.cc](cpp/serve/engine_actions/action_commons.cc) |
| 4. Forward into the model | `Model::BatchPrefill(..., position_ids)` and `BatchDecode(..., mrope_deltas)`, gated on `RequiresMRoPEPositions()` |

Two things the plan did not anticipate:

- **`ImageData` had to gain `grid_thw`.** `embed_size` does not determine the mRoPE layout —
  an image occupies an `h/merge × w/merge` block whose height and width advance the H and W
  axes independently, so `h·w = num_patches` is not enough. After preprocessing this is the
  only place the grid survives, and a tvm-ffi `Object` cannot hold a Python attribute
  (`__slots__`, §7).
- **`num_prefilled_tokens` is not a chunk's offset into the prompt.** A prefix-cache hit pops
  the matched prefix without it ever passing through that counter, so
  `RequestModelState` gained `num_prefix_cached_tokens` and the offset is the sum. Nothing
  else in the engine needed absolute prompt positions, which is why the gap had gone
  unnoticed.

⚠ Only the hybrid `batch_prefill` / `batch_decode` paths carry the positions. Speculative
decoding, disaggregation and the single-sequence entries `TVM_FFI_ICHECK`-fail on a model
that requires them rather than silently calling with the wrong arity — none of those paths
has a VL lib to drive.

⚠ The MoE VL lib has **no** single-sequence `prefill`/`decode` — the hybrid path is batch-only and
the engine always routes through `batch_prefill` for it
([model.cc:375](cpp/serve/model.cc#L375)). `validate.py` already falls back via `_has_fn`.

### 5.2 B4: prefix-cache correctness — ✅ **the premise does not hold**

phase10 **R-1/R-2** expected: under radix, two sequences sharing a literal token prefix do not
share positions if a preceding image gave them different mRoPE deltas, so radix nodes must be
keyed on the delta as well as the tokens. The image span is written as a run of identical
`<|image_pad|>` ids, so the worse version of the same bug was also available — two *different*
pictures at the same resolution keying as the same prefix, and the second request being served
the first one's pages.

**Neither can happen. Multimodal requests never enter the radix tree at all.**
[`GetConcatPrefillInputData`](cpp/serve/engine_actions/batch_prefill_base.cc#L540) returns `{}`
for any input that is not `TokenData`, and `MatchPrefixCache` treats an empty vector as "do not
insert, do not match". No insert means `HasSequence` stays false, which in turn gates every
write path (`ExtendSequence`, `RecycleSequence`), so an image-bearing request is never a cache
node and never matches one.

Measured on the **35B VL** with `scripts/vl_prefix_cache_probe.py`. The instrument is
`RequestMetrics::prefill_tokens`, which counts only `TokenData` and is counted *after* the
matched prefix is popped — so reuse shows up as that number dropping between two identical
requests, and nothing else does:

| probe | prefill_tokens | |
|---|---|---|
| the same **text** ×3 | 31 → **1** → 1 | the cache works on this lib (control) |
| the same **image** ×3 | 33 → **33** → 33 | zero reuse, ever |
| image A vs image B, identical token prefix | 33 / 33 | *"a fluffy, snow-dusted Pallas's cat…"* vs *"a colorful, blurry checkerboard pattern"* — no contamination |
| text again, after the images | → 1 | image traffic does not disturb the text cache |

⚠ **Safe by construction, but the construction is incidental.** Nothing named this as a
correctness property until now; it reads as a limitation. The obvious performance optimization —
"cache the image span too" — reopens exactly R-1/R-2 unless the radix key carries image identity
*and* the mRoPE delta. That reasoning now sits in a comment at the `return {}` itself, which is
the line someone would change.

**The cost of the safety**: a VL request reuses nothing, so a multi-turn conversation about one
image re-prefills the whole image span every turn — 2.1 s on the 35B at 630 slots, against 0.03 s
for a cached text prompt. That is the thing to fix, carefully, if VL throughput matters.

What B3 already settled, so you do not re-derive it: a cache hit's *offset arithmetic* is
correct — `RequestModelState::num_prefix_cached_tokens` records the popped prefix, and a chunk's
mRoPE offset is that plus `num_prefilled_tokens`. That code is still live and still correct; it
is reached by a *text-only* request on a VL build, which does cache normally.

The R-1/R-2 half about mixing builds is a separate, still-open concern: `rope_mode = NONE` means
K is stored **pre-rotated**, so a text-only (NORMAL) lib and a VL config must never be paired.
They cannot be silently: `require_mrope_positions_` comes from the *config*
([model.cc:1444](cpp/serve/model.cc#L1444)) while the entry-point arity comes from the *lib*, and
tvm-ffi's unpacking is strict (§6.12), so either pairing throws rather than producing wrong
pages. That is a loud failure, not a checked one — a version tag would still be better.

**At the time this was measured, the 0.8B VL could not answer the question, and neither could
gate 6** — ✅ **since fixed, see the end of this section.** `qwen3_5_vl_model.py`'s
own docstring lists it as a v1 scope cut: *"No `forward_with_history` / prefix-cache spec
entries."* `Model::IsCachePrefillSupported()` needs `batch_prefill_with_history` **and**
`batch_prefill_to_last_hidden_states_with_history` in the lib, and `lib_vl3.so` exports neither —
so `cache_prefill` is false, no history slots are written, `GetRNNStateAvailableHistory` returns
0, and `engine.cc`'s rollback callback vetoes **every** reuse. Measured, not inferred:
`vl_prefix_cache_probe.py` on the 0.8B VL sees a repeated *text* prompt reuse nothing either.

```
                          batch_prefill_with_history   ..to_last_hidden_states_with_history
qwen3_5-0.8B-q0f16/lib.so            ✓                              ✓        cache works
qwen3_5-0.8B-vl/lib_vl3.so           ✗                              ✗        cache INERT
qwen3_5-0.8B-vl/lib_vl4.so           ✓                              ✓        cache works  (rebuilt)
qwen3_6-35B-A3B-vl/lib_vl.so         ✓                              ✓        cache works
```

So B4 was measured on the **35B VL**, the only lib that had a working cache at the time.

✅ **`qwen3_5_vl` has since been given those spec entries back** and rebuilt as `lib_vl4.so`
(§5.5) — the docstring gated them on Stage 5b, which passed. A repeated text prompt on the 0.8B
VL now reuses 30 of 31 tokens where it reused 0, and a repeated *image* request still reuses
nothing, so B4's conclusion is now confirmed independently on both models.

### 5.3 B5: chat template and config surface — ✅ **DONE**

An ordinary OpenAI-shaped request with an `image_url` part now serves. `qwen3_5_vl` and
`qwen3_5_vl_nothink` are registered, and `dist/qwen3_5-0.8B-vl-q0f16` and
`dist/qwen3_6-35B-A3B-vl-q4f16_1` have both been regenerated onto them — the config diff is
exactly the template plus the pixel budget, so the existing `lib_vl*.so` are untouched.

| step | where |
|---|---|
| Bracket the image | `image_prefix` / `image_suffix` on [conversation_protocol.py](python/mlc_llm/protocol/conversation_protocol.py); the defaults reproduce llava's old unconditional trailing newline |
| The two templates | [conversation_template/qwen3_5_vl.py](python/mlc_llm/conversation_template/qwen3_5_vl.py) |
| Pixel budget into the config | `_gen_vision_preproc_config` in [gen_config.py](python/mlc_llm/interface/gen_config.py) → `model_config.vision_config.{min,max}_pixels` |
| Budget honoured at admission | `preprocess_image(..., min_pixels, max_pixels)`, read from the shipped config by both [data.py](python/mlc_llm/serve/data.py) and `validate.py` |

**No literal `<|image_pad|>` is emitted.** The engine expands the `ImageData` to `embed_size`
slots on both the embedding and the mRoPE side, so writing the run would double-count it — and
the count is a property of the image's resolved grid, not of the architecture, so it could not
have been a template string anyway. `<|vision_start|>` *is* emitted, and is load-bearing: mRoPE
locates images by it.

`image_token_id`, `patch_size` and `spatial_merge_size` were already in `model_config`; only the
pixel budget was missing, and its absence was not cosmetic — see §6.14.

**The gate is `tests/multimodal/test_vl_chat_template_vs_hf.py`**, which renders through the MLC
template, substitutes the pad run back in for the `ImageData`, and compares against HF's
`apply_chat_template` + processor expansion. Both variants match **byte for byte**, which also
retires the open question above: if the template and the tower disagreed on how many slots an
image occupies, the two strings would differ by exactly that many pad tokens. `qwen3_5_vl` matches
`enable_thinking=True` and `qwen3_5_vl_nothink` matches `enable_thinking=False`.

`scripts/vl_serve_smoke.py` was rewritten rather than deleted: it now renders through the template
and diffs the result token-for-token against the hand-assembled layout B3 was proven on
(`--prompt-only` does this in ~5 s with no GPU), then sends the same message as an ordinary
`engine.chat.completions.create`. On the cat fixture with `--nothink`: *"A snowshoe hare is in this
picture."* — wrong animal, but a 0.8B, and the image is plainly reaching it; with `--text-only` the
same lib on the same query correctly answers that it cannot see a picture, which is the control.

### 5.4 Gates 6 and 7 — the proof that serving works

6. **0.8B VL through the engine.** ✅ **DONE, and the serving path is exact — not merely
   coherent.** `scripts/vl_engine_parity_gate.py` closes the numerical half that
   `vl_teacher_forced_gate.py` could not: that script drives the VM directly and hands the model
   **HF's cached** `rope_position_ids`, so it proves the model, never the engine.

   | | result |
   |---|---|
   | **A. positions** — `compute_mrope_payload` on the engine-shaped prompt vs HF's cached reference | **exact on all 5 prompts**: every element of the 3×N array, and `delta = −600` |
   | **B. teacher-forced** — one request per position, prompt extended by the reference's token | **182/184**, 2 near-ties (0.188 / 0.125 nats), **0 wide-margin** at τ=2.0 |
   | B under `--prefix-cache disable` | **identical** — same 182/184, same two positions, same tokens |
   | **C. free-running** — the decode path, reference trajectory as target | **184/184, every prompt matched to the end** |

   **Gate A is the one that could not be faked.** A constant offset in the positions would still
   have produced a sensible sentence; instead the engine's own computed array equals HF's element
   for element, which is the specific thing `vl_serve_smoke.py` cannot see.

   **The two gate-B flips are the gate's own instrument, not the engine.** Teacher forcing by
   *extending the prompt* routes every scored position through `batch_prefill`; the engine, when
   it actually serves, `batch_decode`s. Those are different kernels with different fp16 reduction
   orders, and both flips sit within 0.19 nats of indifferent — where the reference preferred its
   token by ~1.2×. Gate C settles it: free-running, which decodes, reproduces the reference at
   **both** of those positions and at every other one.

   ⚠ **Correction.** The `radix` and `disable` runs agreeing was first read here as ruling out
   the prefix cache and the RNN-state reconstruction. It does not. The 0.8B VL lib has **no
   cache-prefill spec entries at all** — a documented v1 scope cut (§5.2) — so on that build the
   two modes are the same code path and the agreement is a consistency check on the gate, nothing
   more. Gate 6's positive claims (A and C) are unaffected; only the caching inference was wrong.

   ⚠ **Gate C is a strong result here for the reason §6.4 is normally right.** Free-running is
   the wrong instrument when an implementation *does* diverge, because after the first flip
   nothing downstream is comparable. When it matches to the very end it is teacher-forced and
   free-running at once, and is therefore the strongest reading available. Do not carry §6.4
   over to the 35B and dismiss a 184/184; carry it over to dismiss a 103/250.
7. **`mlc_llm serve` over HTTP.** ✅ **DONE, and it found a hard bug — see §5.5.**
   `scripts/vl_serve_http_gate.py` drives a running server; `scripts/serve_concurrency_probe.py`
   is the one-question control that isolates concurrency from everything else.

   | | 35B VL (`lib_vl.so`) | 0.8B VL (`lib_vl4.so`, rebuilt) |
   |---|---|---|
   | one image | ✅ *"a Pallas's cat… snowy enclosure with birch trees"* | ✅ |
   | three different images, sequentially | ✅ distinct answers | ✅ distinct answers |
   | **two images in one message** | ✅ describes both, separately | ✅ |
   | text-only on the same lib | ✅ | ✅ |
   | **concurrent requests** | ❌ **wedges** — and still does on the rebuilt lib, for a *different* reason: batch-1 by design (§5.5.2) | ✅ 4/4, engine healthy afterwards |
   | concurrent, different images | — | ✅ no cross-talk (2 of 3 byte-identical to sequential when first seen; 30/30 on re-measurement, §5.5.1) |

   ⚠ **The 35B's compiled lib still has the concurrency bug.** The source fix is in, but the
   35B was not recompiled (18 min plus a memory window this box did not have alongside the
   rest). It has been since — and that turned out not to be what stood between the 35B and
   concurrent serving; it is batch-1 by design (§5.5.2). Serve it at `max_num_sequence=1`.

   ⚠ **This item's original conclusion has been withdrawn.** It read: one of three images
   returns a different greedy continuation in a batch of 3 than alone; not cross-talk, since the
   other two matched and the three copies of the odd one agreed with each other; therefore
   "deterministic in the batch size, the signature of fp16 reduction order." The first two
   clauses are observations and stand. **The conclusion does not.** It was never reproduced:
   gate D at a verified decode batch of 3 is byte-identical 5/5, 30 subsequent HTTP bursts all
   matched their sequential baselines, and the flip has been seen only on the *first* gate run
   against a freshly started server — which is a state that trap 21 shows can differ for reasons
   having nothing to do with batching. It is intermittent and **unexplained**; calling it
   deterministic was the error. See §5.5.1.

   The historical wording of this item follows, for the multi-image and cross-talk rationale:
   POST an OpenAI request with an `image_url` part, confirm a
   coherent description; then multi-image; then concurrent requests with *different* images —
   which B4 (§5.2) says is safe because images bypass the radix tree entirely — the server is
   where that stops being an inference about one process and becomes a measurement. B5 unblocks
   this: the REST
   server runs on the Python `AsyncMLCEngine`, which goes through `Conversation.as_prompt`, so it
   takes the same path `vl_serve_smoke.py` just exercised. (The C++ `JSONFFIEngine` does **not** —
   its `image_url` branch is llava-shaped, deriving `embed_size` from a fixed `image_size`, and it
   ignores `image_prefix`/`image_suffix`. It cannot serve a dynamic-resolution model at all, and
   was left alone.)

### 5.5 The concurrency wedge — found by gate 7, fixed, and what it cost

**Symptom.** Two concurrent requests to a VL build never return. uvicorn keeps answering
`/v1/models`, so it looks like a slow model rather than a dead one; the process then ignores
SIGTERM and needs `kill -9`.

**Isolation.** Concurrent *text* requests wedge a VL build too, so it is not about images. The
text-only 0.8B (`dist/qwen3_5-0.8B-q0f16/lib.so`) answers 3 concurrent requests in 0.3 s and
stays healthy — so it is not the branch, the engine, or the hybrid path. It is the VL builds.

**Cause.** In `_build_decode_position_ids`:

```python
base = paged_kv_cache.get_query_positions(seq_len)   # per-sequence length
```

`get_query_positions` takes the **summed** query length over the batch — its own docstring says
so, and `deepseek_v2` passes `shape[0] * shape[1]`. At batch 1 the two agree, which is why every
gate up to here passed: all of them were single-sequence. At batch > 1 the compiled function gets
a `(1,)` tensor where `mrope_deltas` is `(batch, 1)` and throws:

```
ValueError: Invalid lv424.shape[0] ... expected 1
```

**Why it hung instead of erroring.** The engine runs `step()` on a background thread. The
exception killed that thread; nothing surfaced it, and every request queued behind a loop that
would never run again. The traceback is in the server log — which is where to look first next
time a request never returns.

**Fix.** `get_query_positions(batch * seq_len)` and `reshape` to `(batch, seq_len)` instead of
broadcasting one sequence's positions across the batch — the broadcast was also semantically
wrong, not just mis-shaped. Applied to `qwen3_5_vl` and `qwen3_5_moe_vl`.

⚠ **`qwen2_5_vl_model.py:416` has the identical pattern** and is presumably the same latent bug.
Left alone deliberately: there is no built artifact here to test it against, and an unverifiable
one-line change to another model is worse than a flagged one.

⚠ **This fix was necessary for the 0.8B and is inert on the 35B.** It is downstream of
`batch_decode`, which the 35B pins to a literal batch of 1 — so on that model the function
cannot be reached at batch > 1 in the first place. See §5.5.2; do not read the table below as a
35B result.

**Verification** — `lib_vl4.so`, rebuilt from the fix, re-run against every existing gate:

| | `lib_vl3.so` (before) | `lib_vl4.so` (after) |
|---|---|---|
| gate A, positions vs HF | exact | **exact** |
| gate B, teacher-forced | 182/184, 0 wide-margin | **182/184, same two near-ties** |
| gate C, free-running | 184/184 | **184/184** |
| 4 concurrent requests | wedge | **4/4, healthy afterwards** |
| repeated text prompt reuse | 0 tokens | **30 of 31** |
| repeated image request reuse | 0 tokens | **0 tokens** (B4 intact) |

The same rebuild restored the prefix-cache spec entries (§5.2), which is why text now caches.
Both changes are in one lib, so the parity numbers above also confirm neither disturbed
correctness.

### 5.5.1 The numerical gate at batch > 1 — ✅ **DONE, and §5.4's flip did not reproduce**

`vl_engine_parity_gate.py --batch N` admits N requests before draining, so they co-reside.
Two design choices are what make the reading worth anything:

**Co-residency is measured, never assumed.** The engine admits what fits and queues the rest,
so a "batch 3" run that quietly executed at batch 1 would agree with the batch-1 arm for the
least interesting possible reason. Gate D diffs `count{batch_size=k}` out of
`decode_time_by_batch_size` across each group and reports **INCONCLUSIVE** rather than PASS if
it never reached N. Gate B, whose `max_tokens=1` requests finish at prefill and so never appear
in that histogram, reads each request's own `ttft_s` out of the usage chunk instead.

**Both arms run in one process on one lib**, so the batch-1 trajectory is a live control rather
than a remembered number.

Measured on the 0.8B (`lib_vl4.so`, `--batch 3 --free-running`):

| | batch 1 | batch 3 |
|---|---|---|
| gate A, positions vs HF | exact | exact |
| gate B, teacher-forced | 182/184, 0 wide-margin | **182/184, the same two near-ties** (prompt 4 steps 6 and 13, margins 0.188 and 0.125 nats) |
| gate B, wall clock per prompt | 8.9 / 15.2 / 15.2 / 15.2 / 1.5 s | 8.8 / 15.1 / 15.2 / 15.1 / 1.5 s |
| gate D, free-running trajectories | reference | **byte-identical to batch 1, 5/5 prompts** |
| decode steps actually executed | — | **27 at batch 3**, 20 at batch 2 |

So the batched decode kernel — and `_build_decode_position_ids`, the function §5.5 fixed —
runs, provably, and changes nothing.

**§5.4's flip did not reproduce, and its stated cause is not supported.** §5.5 recorded one of
three images returning a different greedy continuation at batch 3 and called it "deterministic
in batch size, the signature of fp16 reduction order." Attempts to reproduce it:

  * gate D at a verified decode batch of 3 — byte-identical, 5/5.
  * 10 HTTP bursts of 3 different images against sequential baselines — **30/30 matched**.
  * the same image 4× sequentially, cold and warm, at two shapes — stable, 8/8.

It did occur once, on the first HTTP gate run against a freshly started server, and then never
again in 30 tries. So it is intermittent and tied to first-touch state, not a function of batch
size. **It is not explained.** The honest status is "observed twice, never reproduced on
demand" — not "fp16 reduction order," which was a hypothesis that the measurements above do not
support.

**Batched prefill is not covered, and cannot be — it is capped by design.** Gate B's batched arm
measures per-request ttft in a group of 3 at mean 0.591 s, spread 0.573 s, and the
fully-serialized signature for N=3 is spread == mean. The engine prefills **one request per
engine step**, and the reason is in
[batch_prefill_base.cc:243](cpp/serve/engine_actions/batch_prefill_base.cc#L243):

```cpp
bool rnn_state_present = kv_state_kind_ == kRNNState || kv_state_kind_ == kHybrid;
if (rnn_state_present && num_prefill_inputs > 1) { prefill_inputs.resize(1); ... }
```

`batch_prefill` takes the batch concatenated into a single `(1, total_len, h)` row, so the GDN
recurrence and the causal conv would run straight across the sequence boundary. **One sequence
per prefill forward is the semantics of a recurrent layer, not a missing optimisation**, and
Qwen3.5 is hybrid on both sizes — the 35B registers `kv_state_kind: 'hybrid'` and the 0.8B
allocates 7155 MB of RNN state. So this is the *third* thing in this document that turned out to
be a design constraint rather than a gap, alongside the 35B's batch-1 decode (§5.5.2) and B4's
prefix cache (§5.2).

Two consequences worth carrying: concurrent VL **ttft is additive** — §3 already had the tower at
~60% of a position, and it does not overlap across requests either — and batched *decode* is
where all the throughput is, which is exactly what gate D exercises. The ttft measurement is kept
because it is what established the cap, and because it would notice if the cap were ever lifted.
Neither the step count (3 per group is what both readings predict) nor wall clock (the tower
swamps it) can show this, which is why ttft is the instrument.

### 5.5.2 The 35B is batch-1 by design — the rebuild could not have fixed concurrency

§1.5's first item was written on the premise that the 35B wedged for §5.5's reason and needed
only a recompile. It does not, and the rebuild does not help.

`lib_vl_batchfix.so` compiled cleanly (14 min, 22007.94 MB with a 4K KV cache — identical to
`lib_vl.so`). Served at `max_num_sequence=2`, `serve_concurrency_probe.py` still reports
**0/3 and a wedged engine**. But the server log (trap 19, again the only place it appears) shows
a *different* failure:

```
RuntimeError: Check failed: input_shape[i] == reg (2 vs. 1)
  ErrorContext(fn=batch_decode, loc=param[0], param=input_embeds,
               annotation=R.Tensor((1, 1, 2048), dtype="float16"))
```

`batch_decode`'s `input_embeds` is compiled at a literal batch of **1**. That is deliberate
([qwen3_5_moe_vl_model.py:571](python/mlc_llm/model/qwen3_5_moe_vl/qwen3_5_moe_vl_model.py#L571)):
pinning it as a literal rather than a `SizeVar` is what lets the MoE block's `if num_tokens == 1:`
resolve statically and route through `dequantize_gemv`, 51× faster than the v2 `group_gemm` at
b=1 on these shapes. The 0.8B's `qwen3_5_vl` uses `"batch_size"` as a SizeVar
([qwen3_5_vl_model.py:525](python/mlc_llm/model/qwen3_5_vl/qwen3_5_vl_model.py#L525)), which is
exactly why gate D can reach a real batch of 3 there and not here.

**Consequence.** The 35B is single-sequence by construction. `_build_decode_position_ids` is
downstream of a function that cannot be called at batch > 1 at all, so §5.5's fix — while
correct, and shipped in this lib — is unreachable on this model. Making the 35B serve
concurrently means giving up the b=1 gemv specialisation, which is a perf decision, not a repair.

**What the rebuilt lib was verified to do**, at `max_num_sequence=1`, warm:
`vl_serve_http_gate.py --concurrency 1` **PASSES** — one image at a time with three distinct
answers (image A still "a Pallas's cat"), two images in one message, a text-only control, and
run-to-run determinism confirmed separately at 4/4 identical.

⚠ **That gate FAILS on a cold server for a reason unrelated to anything it tests** — see trap 21.

### 5.6 C: video — the mRoPE half is **done**, and this section used to point the wrong way

**The correction first, because the old wording sends you to the wrong file.** This section
used to say `get_mrope_position_ids` "already has the temporal branch (`video_grid_thw`,
`second_per_grid_ts`), so the hard math is present and untested," and that generalising
`preprocess_image` from `grid_t = 1` to real `T > 1` was the work. The temporal branch present
implements **Qwen2.5-VL**, and **Qwen3.5 does not use that convention for video at all.**

| | Qwen2.5-VL | **Qwen3.5** |
|---|---|---|
| a clip is | one vision block carrying `[T, h, w]` | **one block per frame**, each `t == 1` |
| frames separated by | nothing | **a timestamp and a fresh `<vision_start>`** |
| T row | scaled by `second_per_grid_ts * tokens_per_second` | **just the block's start position** |
| `second_per_grid_ts` | load-bearing | **absent from HF's signature entirely** |

HF's `Qwen3_5Model.get_rope_index` splits the grid itself — `repeat_interleave(video_grid_thw,
video_grid_thw[:, 0])` then `[:, 0] = 1` — and segments text from vision by
`mm_token_type_ids` (0/1/2) rather than by scanning for `<vision_start>`. Its docstring says so
outright: *"Since Qwen3.5 use timestamps to separate videos … the video_grid_thw should also be
split too."*

**So there is no temporal maths to write, and the existing branch is dead code for this family.**
Under the one contract that matters — **one `[1, h, w]` row per frame, timestamps interleaved** —
`get_mrope_position_ids` **already reproduces HF element for element**, delta included. Locked in
`tests/multimodal/test_mrope_video_vs_hf.py` (21 cases, no GPU, no weights, ~9 s), which binds
HF's real method to a stub — it touches only `config.vision_config.spatial_merge_size` and
`get_vision_position_ids`, so no model need be instantiated:

  * 13 layouts match exactly: 1/2/3/5 frames, tall/wide/square frames (the advance is
    `max(h, w) // merge`, so `h == w` alone would hide an axis swap), video↔image interleavings,
    two clips, adjacent clips, and clips with no surrounding text.
  * `second_per_grid_ts` and `tokens_per_second` are **inert** — 6/6 match at values from 0.0 to
    13.7 and `tokens_per_second` up to 25. Asserted, not asserted-in-a-comment.
  * Handing in HF's own `[[T, h, w]]` now raises a message naming both conventions instead of
    `IndexError: index 1 is out of bounds` — the first mistake anyone wiring video will make,
    since `[[T, h, w]]` is exactly what HF's video processor emits.

**The unit is the temporal patch, not the frame.** `grid_t = ceil(num_frames / temporal_patch_size)`
(2 frames per patch), and `Qwen3VLProcessor.replace_video_token` loops `video_grid_thw[0]` — so a
4-frame clip opens **2** blocks, each carrying `(grid_h · grid_w) / merge²` tokens, each preceded
by a timestamp averaged over the pair. Building one block per raw frame is wrong by exactly
`temporal_patch_size`, which is why this is stated twice.

#### Preprocessing — ✅ **done** (`preprocess_video`)

`smart_resize_video` + `preprocess_video` in
[qwen3_5_vl_image.py](python/mlc_llm/model/qwen3_5_vl/qwen3_5_vl_image.py), gated by
`tests/multimodal/test_video_preproc_parity.py` (23 cases, no GPU, ~9 s) against HF's real
`Qwen3VLVideoProcessor` loaded from the snapshot and driven with synthetic frames
(`do_sample_frames=False`, so no decoder is needed). `pixel_values` and `video_grid_thw` match
across 7 shapes; `smart_resize_video` matches HF's integer output exactly.

Video's resize is a different **rule**, not the image rule with different constants:

* the budget is spent on the **volume** `t_bar · h_bar · w_bar` with
  `t_bar = ceil(F / temporal_factor)`, so frame count shrinks each frame — a still that survives
  at full size alone will not inside a clip. Asserted directly, since it is the property that
  distinguishes the two rules;
* the over-budget branch floors and the under-budget branch ceils, where the image rule truncates
  and adds one;
* a side below `factor` **raises** instead of being clamped up to it;
* the budget lives in `video_preprocessor_config.json` — `longest_edge` **25165824**,
  `shortest_edge` **4096** — against the image path's 16777216 / 65536. That closes remaining
  item 2; it is now a named constant pair rather than the Qwen2-VL default (trap 14's failure mode).

`_fast_pos_embed_interpolate` and `_rot_pos_emb` already tiled over `grid_t`, so video needed
nothing new from them — asserted rather than assumed, since a later change making either depend
on the temporal index would silently give each frame pair different position information.

⚠ This work also found a **live bug in the image path** — see trap 23. The image `pixel_values`
diff against HF went from 8.09e-3 to **2.43e-4** as a result, and the gate's tolerance was 1e-2,
so it had been passing over it.

#### Prompt assembly — ✅ **done**, and it needs no new engine plumbing

**A clip is just N images plus text.** `get_vision_cu_seqlens` builds one attention window per
temporal patch — `repeat_interleave(gh*gw, grid_t).cumsum()` — so the tower never attends across
patches. Measured on the 0.8B tower at `grid_t = 3`: a clip in one pass versus its patches run
one at a time differs by **exactly 0.0**. So each temporal patch can go through `ImageData` /
`Model::ImageEmbed` exactly as an image does, and `compute_mrope_payload` already emits one grid
row per `ImageData` and already checks the `<vision_start>` marker. **No `VideoData` type, no C++
change, no new FFI.** That is why this item shrank from "the prompt layer" to three helpers.

`split_temporal_blocks` turns one clip into `grid_t` blocks of `(1, gh, gw)`; `video_timestamps`
and `format_timestamp` reproduce HF's labels — averaged within each patch from the *source* frame
indices, odd tail repeating the last index, spelled `f"<{t:.1f} seconds>"`. Split **after**
`preprocess_video`, never by preprocessing patches individually: the resize budget is a function
of the total frame count, so a patch preprocessed alone lands on a different grid.

`tests/multimodal/test_video_prompt_assembly.py` (17 cases) is the join — frames → preprocess →
split → token stream → HF's `get_rope_index` on the prompt actually built. Its limits were
established by mutating the assembly, not assumed:

| mutation | caught by positions? |
|---|---|
| missing `<|vision_start|>` | ✅ yes |
| one block per raw **frame** | ❌ no — doubling blocks *and* grid rows is self-consistent, so both implementations agree about the same wrong video. Caught instead by the pad count being checked against the pixels |
| no timestamp between blocks | ❌ no, **and correctly so** — `<vision_end>`/`<vision_start>` are already type-0, so the runs still separate. The timestamp carries content, not position; it is checked as text against HF's formula |

#### The `video_url` surface — ✅ **done for the inputs that need no decoder**

`{"type": "video_url", "video_url": ...}` in a chat message now renders the real layout.
`Conversation.as_prompt` expands it to one `(timestamp, <vision_start>, ImageData, <vision_end>)`
group per temporal patch; `ImageData.video_from_url` does the preprocessing, splitting and
labelling; `sample_frame_indices` mirrors HF's `sample_frames` (fps 2, bounded by
`min_frames=4` / `max_frames=768`, `linspace(...).round()`). `gen_config` now also stamps
`video_min_pixels` / `video_max_pixels` from `video_preprocessor_config.json`, under distinct
keys so a video request cannot pick up the image budget.

A rendered 6-frame clip at 10 fps:

```
<|im_start|>user
<0.1 seconds><|vision_start|>[6 slots]<|vision_end|><0.4 seconds><|vision_start|>[6 slots]<|vision_end|>What happens?
```

Sampling keeps 4 of the 6 frames (the `min_frames` floor), giving 2 temporal patches, and the
labels are `linspace(0,5,4).round() = [0,2,3,5]` at 10 fps averaged per pair — HF's arithmetic
exactly. `tests/multimodal/test_video_url_surface.py` (9 cases) covers the expansion, the
bracketing, positions vs HF on the *rendered* prompt, and an image and a clip in one message.

**Accepted inputs**, none of which needs a decoder:

| form | fps | note |
|---|---|---|
| animated GIF / WebP / APNG | from PIL's per-frame `duration` | PIL iterates these natively |
| a **list** of per-frame image URLs | unknown → HF's 24 fallback | the form that always works |
| a single still image | n/a | legal; becomes one temporal patch |
| **a real container** (mp4/mkv/webm/…) | from the stream header's `average_rate` | via PyAV, `pip install av`. Absent, the old install-line error still fires |

**The container decoder is now wired in** (`3fd48f19`), and the part worth knowing is that it
does not decode the whole clip. HF's own `read_video_pyav` reads the frame count and rate off
the stream header, samples indices from *that*, and decodes only the sampled ones — a 10-minute
1080p30 clip is 112 GB of frames if you materialize it. `_LazyContainerFrames` gets the same
property without changing `_load_video_frames`'s `(frames, source_fps)` contract: `len()` is the
**source** frame count, which is what `sample_frame_indices` must see and what `video_timestamps`
labels by, while `__getitem__` decodes on a forward cursor. The existing call site
(`[all_frames[i] for i in keep]`) therefore decodes exactly `keep`, unedited. Streams whose
header carries no count — fragmented MP4, some MKV, anything live-muxed — report 0 and are
counted by decoding through once.

PIL is still tried first, so every form above takes precisely the path it did before. `av` is an
optional lazy import, no more declared in `requirements.txt` than Pillow or torchvision. Nothing
falls back silently, which was the original reason to refuse mp4: a header that overstates a
truncated file raises naming the frame it died on rather than returning a short clip.

`vl_video_gate.py --container mp4` re-runs all four checks with the clip muxed as h264 at the
same rate, so gif vs mp4 differs only in which decoder reads the bytes. Structurally identical —
967 tokens, 924 slots, 2 blocks, positions MATCH, check 1 still exact at `0.000e+00` — and on GPU
it PASSes, reading both subject and motion (*"a tabby cat … walking or trotting on snow"*).

#### End to end — ✅ **a video runs through the tower and the LM**

`scripts/vl_video_gate.py`, four checks, cheapest first. **Run on the 35B as well as the 0.8B**
— every video result before that was measured on the 0.8B only, which left the model this
document is actually about uncovered for video:

| 35B, `lib_vl_flash72.so`, 4-frame clip | |
|---|---|
| gif container | **PASS**, all four checks. *"a small, fluffy wild cat, specifically a Pallas's cat … walking or pacing"* — subject and motion both read |
| mp4 container (PyAV) | **PASS**, all four. Check 1 still exact at `0.000e+00`, check 2 identical at 924 slots / 2 blocks |

The 0.8B numbers below are unchanged:

| | |
|---|---|
| 1. static-clip equivalence (CPU, exact) | a 2-frame clip of one frame twice gives **bit-identical** `pixel_values`, `pos_embeds` and rotary to `preprocess_image` on that image — `max diff 0.0`. Not a tautology: the two paths have different resize rules and different budgets and only coincide because the fixture is in the no-rescale branch of both, so the grids are compared first and the check *skips loudly* rather than passing if they diverge |
| 2. positions on the rendered prompt (CPU) | the `video_url` message through the real template, flattened to 967 tokens over 2 blocks / 924 slots, matches HF's `get_rope_index` exactly, delta included |
| 3. a moving clip through the engine | an 8-frame pan across the fixture — *"A young lynx (or similar wild cat) with grey and brown fur … walking through snow"*. It reads both the subject and the motion |
| 4. static clip vs the plain image | both describe the same scene. **Read, not asserted** — the embeds are identical by check 1, but the video prompt carries timestamp text the image prompt does not, so the trajectories may legitimately part |

```bash
python scripts/vl_video_gate.py --prompt-only   # checks 1-2, no GPU, seconds
python scripts/vl_video_gate.py --nothink       # all four, ~3 min on the 0.8B
```

#### Token-level parity — ✅ **29/29, and free-running reproduces the reference exactly**

`validate.py --reference-vl-video` builds `reference_outputs_vl_video.pt`: a 4-frame panning
clip over the cat fixture, 3 queries, HF fp16. It is the **only reference with multi-block
prompts** — every prompt is 2 vision blocks separated by timestamp text, ~960 tokens — so it
exercises per-block position advance and the timestamp layout, which the image cache structurally
cannot. HF's own answers are sane (*"A cat walks through the snow."*).

`vl_engine_parity_gate.py --cache reference_outputs_vl_video.pt` then runs the same three gates:

| | video (2 blocks/prompt) | image (1 block) |
|---|---|---|
| gate A, positions vs HF | **MATCH, 3/3**, delta −880 | MATCH, 5/5 |
| gate B, teacher-forced | **29/29 (100%)**, 0 disagreements | 182/184, 2 near-ties |
| free-running | **10/10, 11/11, 8/8 — complete** | 184/184 |

By trap 4 a free-running run that matches the reference *to the end* is teacher-forced and
free-running at once, so video reads exact on both.

The gate now handles either modality off one code path: `_segment_prompt` splits a flat
`input_ids` into alternating text runs and vision-pad runs (an image is the one-block case), and
`_prompt_builder` reassembles them with the blocks. The modality is **inferred from the cache**
(a video cache carries `frames`) rather than flagged, so the two caches cannot be run against the
wrong builder. The image numbers above are unchanged by that refactor, which is how it was
checked.

**Nothing remains for video.** The container decoder that used to be listed here is done and
gated (above).

Budget: a 2520-patch image already costs ~979 ms of tower, and frames do not batch across
requests (§5.5.1), so an 8-frame clip is ~8 s of prefill on the 35B before any text is generated.

### 5.7 Perf — ✅ **the 35B tower is −36.5%, and `TX` was the lever**

Both of the levers this section used to list are now resolved, and the answer was one constant.

`vit_flash_attn` had a single global tile, `BM64/BN32/TX16/TY16`, won by the six-way sweep in
`vit_flash_probe.cu`. That sweep **never varied `TX`**, and every downstream conclusion inherited
the assumption. Sweeping it properly (`vit_flash_tir.py --sweep`, which now enumerates every tile
the kernel can be *instantiated* at, verifies each against NumPy, and times it):

| head_dim | tile | TFLOP/s | ms/layer @2520 |
|---|---|---:|---:|
| 64 | `BM64 BN32 TX16 TY16` — **ships** | 1.75 | 11.13 |
| 64 | `BM64 BN32 TX8 TY16` — measured, *not* shipped | **1.86** | 10.51 |
| 72 | `BM64 BN16 TX8 TY16` — **ships**, newly possible | **1.88** | 15.58 |

Halving `TX` doubles the per-thread output tile and trades a 256-thread block for a 128-thread
one holding twice the work in registers. At head_dim 72 the winner has `RO == 9` — **not** a
multiple of 4 — which is exactly what the old guard's `(head_dim // TX) % 4 == 0` clause
forbade. That clause was there for float4 reads of `Vs`, but nothing in the kernel asks for
float4; it is whatever nvcc makes of the unrolled contiguous reads. One heuristic, never
measured, cost the 35B the entire kernel.

`supported()` is now membership in a measured table rather than arithmetic, so a head_dim falls
back because *nobody has swept it*, which is fixable, rather than because of a divisibility test
that quietly excluded a model. `_tile_constraints()` holds the kernel's real structural
requirements — the old guard checked four and the kernel needs seven.

**head_dim 64 deliberately does not ship its fastest tile.** `TX8` is worth −4.1% on the 0.8B
tower (178.8 → 171.5, reproduced twice each) and keeps teacher-forced at 184/184 with 0
disagreements — but free-running prompt 4 goes 50/50 → 13/50, diverging at step 13 on a
**0.125-nat near-tie**. Changing `PARTS` from 4 to 2 reorders the softmax partial sums in the
last fp32 bits, which is enough to settle a coin flip. Neither answer is wrong and gate B passes
either way, but the 0.8B is the *control* (§4) and "free-running reproduces the reference with no
divergence at all" is the claim that licenses believing the 35B. 7 ms on a non-target model does
not buy that back. The reasoning is recorded in the source next to the table so it is not
rediscovered as an oversight.

#### Concurrent VL ttft — ✅ **closed: the GPU is saturated, there is nothing to overlap**

This was §1.5's item 1 and the last open perf idea. It is not actionable, and the measurements
say so three separate ways. All on the 0.8B at 560×560 (1600 patches), `max_tokens=8` so ttft
dominates, server warmed first (trap 21).

**1. 94% of wall clock is already GPU time inside the engine.** Diffing the engine's own
`engine_prefill_time_sum` / `engine_decode_time_sum` counters across a controlled run:

| N | wall | engine prefill + decode | non-GPU |
|---:|---:|---:|---:|
| 1 | 0.258 s | 0.217 s (84%) | 0.041 s |
| 4 | 0.682 s | 0.627 s (92%) | 0.055 s |
| 8 | 1.334 s | 1.254 s (94%) | 0.080 s |

Prefill scales exactly linearly (0.134 → 0.533 → 1.068 s). Additivity is arithmetic — N images
is N towers' worth of irreducible work — not a scheduling defect. Amortized cost per request
converges to ~163 ms, of which the tower alone is 84 ms.

**2. Taking prompt processing off the event loop changes nothing.** `as_prompt` runs the whole
image preprocessor inline (33.5 ms per image) inside `async def _handle_chat_completion`, which
*looks* like a textbook event-loop block. It was moved to a thread pool and A/B'd:

| | unpatched | offloaded |
|---|---:|---:|
| stream's max inter-token gap while 8 images are admitted | 412.7 ms | 411.7 ms |
| wall(8) | 1.301 s | 1.334 s |

Identical. The 412 ms stall is GPU contention, not the event loop — the C++ engine steps on its
own background thread, so blocking the loop never stalls it, and the CPU work was already
overlapping. **The patch was written, measured, and thrown away**; it added a thread pool and an
env var for nothing.

**3. Batching the tower across images is worth algebraically zero.** The tower has no
`cu_seqlens` (see `qwen3_vl_vit.py:175`), so N images are N full-attention calls. Fitting the
35B tower's measured cost gives `T(s) = 6.53e-5·s² + 0.0812·s` — a per-window quadratic term
and a per-patch linear one. Grouping k windows of s patches into one call:

    k separate : k·(a·s² + b·s)  =  k·a·s² + b·(k·s)
    1 batched  : k·a·s²          +  b·(k·s)      ← identical

Neither term cares how the patches are grouped. Implementing windowed attention in the tower
*and* the flash kernel would buy launch overhead and nothing else.

**So the only lever on VL latency was ever making the tower itself cheaper**, which is what the
tile sweep above did (−36.5%). That work is done, and this item is closed.

---

## 6. Traps this session cost time on — read before re-running anything

1. **`torch.device("meta")` + `to_empty()` silently destroys non-persistent buffers.**
   `inv_freq` on `Qwen3_5MoeVisionRotaryEmbedding` is registered `persistent=False`, so it is not
   in the state_dict and `load_state_dict` never restores it — and reports **nothing missing**,
   because as far as it is concerned nothing is. The reference tower rotated by uninitialized
   memory and produced a large, plausible-looking error that was entirely the harness. Cost one
   thrown-away gate and a wrong diagnosis in §24.6. Construct normally.
2. **A fixed tolerance can sit below the precision floor.** Our tower is fp16, the reference fp32,
   and the tower's own fp32→fp16 movement is already `rel_mean` 0.0060 — a 1e-2 `rel_max` bar
   could never pass however correct the code was. Measure the floor, then compare against it.
3. **`rel_max` is not a stable statistic.** One order statistic out of 645k; it moved 1.29 → 0.93
   purely by running the reference on CUDA instead of CPU. Gate on mean and p99.9.
4. **Free-running decode is the wrong instrument for a chain-of-thought model.** 103/250 vs
   237/250 on the same, exact implementation. ⚠ **But only when it diverges.** A free-running
   run that matches the reference *to the end* is teacher-forced and free-running at once, and is
   the strongest reading available — that is exactly what gate 6's 184/184 is (§5.4). Use this
   trap to dismiss a partial score, never a complete one.
5. **`ninja -C build mlc_llm` is not enough.** `libmlc_llm_module.so` is what gets loaded; a new
   FFI symbol will not appear until the default target is built. Run bare `ninja -C build`.
6. **`ls` is aliased here and emits a leading space** — `$(ls -d …/snapshots/*/)` yields an
   invalid path and argparse fails with an empty error. Use `python3 -c "import glob; …"`.
7. **`pkill -f <pattern>` matches this shell's own command line** and kills the wrapper (exit 144).
   Resolve the PID first, then `kill` it.
8. **pytest picks up ROS plugins from `/opt/ros`** and dies on `No module named 'lark'`. Use
   `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
9. **Compiling the 35B requires `MLC_MOE_GEMM_V2=1`** and nothing warns you (§8).
10. **The fp8 reference leg needs ~40 GB.** It failed at ~20 GB free while the ROS stack
    (`alfie_bringup`, one 24.5 GB python process) was up, and succeeded at 42 GB peak once that
    exited. Check `free -g` before starting; it is a scheduling constraint, not an engineering one.
11. **`ModelImpl::LoadModelConfigJSON` receives the whole `mlc-chat-config.json`, not the
    nested `model_config`.** Both levels carry `vocab_size`, so a lookup for a key that only
    exists in the nested object returns nothing and reads as "absent" rather than failing.
    That silently left `require_mrope_positions_` false and the VL lib rejected the call with
    "batch_prefill expects 6 arguments … but 5 were provided". The same dict is what
    `model_config_dicts[i]` holds on the Python side, so `compute_mrope_payload` indexes
    `["model_config"]` too — keep the two predicates reading the same level.
12. **tvm-ffi's typed unpacking is strict on arity, so a C++ method cannot have optional
    trailing args.** Default arguments compile fine and are then never reachable through the
    FFI: `unpack_call` compares `nargs != num_args` and throws. Use
    `TVM_MODULE_VTABLE_ENTRY_PACKED` and read `args.size()` yourself — that is what lets
    `create_request` accept both the old 3-arg and the new 5-arg shape.
13. **Engine startup on the 0.8B VL is ~90 s before the first log line appears.** Two runs were
    abandoned as hangs that were merely loading. Run these to a file in the background and poll
    rather than waiting on a foreground timeout.
14. **The image resize budget lives in `preprocessor_config.json`, which `gen_config` never read.**
    `smart_resize` faithfully mirrors HF's *Qwen2-VL* defaults (min 3136 / max 1003520); Qwen3-VL
    ships 65536 / **16777216**, a 16.7× higher ceiling. A 3840×2160 image was therefore resized to
    a (46, 82) grid — **943 LM tokens where HF produces 8160**, an 8.7× loss of visual detail with
    nothing raising. It never surfaced because the cat fixture is 645120 px, which sits between
    *both* floors and *both* ceilings, so every gate agreed whichever budget was in force.
    `test_preproc_parity.py` now checks a 4K image too.
15. **`ConvTemplateRegistry.get_conv_template` returns the registry's own object, not a copy.**
    Appending messages to it leaks into every later caller. The engine already
    `model_copy(deep=True)`s per request; test code and scripts must do the same, and the existing
    `tests/python/conversation_template/` suite has 11 pre-existing failures that look like this.
16. **Teacher forcing by extending the prompt is not the same kernel as decoding.** Re-issuing a
    request with one more reference token routes every scored position through `batch_prefill`;
    serving `batch_decode`s. The fp16 reduction orders differ, so a position where the reference
    is within ~0.2 nats of indifferent can land either way — that is the whole of gate 6's
    182/184 vs 184/184 gap, and `--free-running` is what tells the two apart. Score a *decode*
    path with a decode-shaped instrument before concluding anything from a 2-token deficit.
17. **`prompt_tokens - prefill_tokens` is not the prefix-cached length on a multimodal request.**
    `prefill_tokens` counts only `TokenData` inputs (`action_commons.cc` skips anything else), so
    a 663-token VL prompt reads 33 on a *cold* run — that is the text, not a cache hit. Reuse
    only shows as `prefill_tokens` **dropping between two identical requests**. Two further
    traps in the same probe: a request that generated many tokens leaves a recycled sequence too
    long to satisfy `matched_offset > 0.9 * recycled_length`, so use `max_tokens=1`; and always
    run a text positive control, because on a lib with no cache-prefill entry points *nothing*
    is reused and every image result reads as a false negative.
18. **`mode="server"` OOMs at `cudaMalloc` on this box.** It sizes the KV cache off total memory
    (4013859 tokens on the 0.8B) and unified memory lets it ask for more than it can get. A gate
    that issues one request at a time gains nothing from batch capacity — use `interactive`.
19. **The engine runs `step()` on a background thread, and an exception there is silent.**
    It killed the loop and every request hung forever while uvicorn kept answering
    `/v1/models` — indistinguishable from a slow model, and the process then ignored SIGTERM
    and needed `kill -9`. **The traceback is in the server log**; read it before concluding
    anything about latency. This is how §5.5's concurrency bug presented, and it is why both
    new serving scripts bound every request rather than waiting.
20. **The 35B's memory estimate under-reports by ~16 GB.** `config.cc` printed 28.1 GB and the
    process was OOM-killed at **44.3 GB RSS**, on a 61 GB box. The gap grows with
    `max_num_sequence` (batch 3 died, batch 2 lived), not with image size — a 448px image OOMed
    exactly as a 960px one did. Size the run off measured RSS, not the estimate, and check
    `free -g` for other tenants first.
21. **`vl_serve_http_gate.py` FAILs on a cold server for reasons it is not testing.** Its steps 3
    and 4 assert full-string equality against the `sequential` baseline captured in step 1 — and
    step 1's first image request is the one that pays image-path warmup (52.8 s on the 35B, 4.2 s
    on the 0.8B, against 1.3 s and 0.65 s once warm). On the 35B that cold answer differs from
    every later one, so step 4 fails **at `--concurrency 1`, with a single request and no
    batching involved at all** — which is the tell that the failure is not about concurrency.
    Re-run against the warm server and it passes. Read the timings in step 1 before believing a
    step 3/4 diff: if one image took an order of magnitude longer than its neighbours, that is
    the baseline that is suspect, not the concurrent answer. (Also why §5.5's "deterministic in
    batch size" flip should not have been called deterministic — see §5.5.1.)
22. **A step count cannot tell batched requests from serialized ones on a VL prompt.** A VL
    prompt is three input segments, so a group of N `max_tokens=1` requests takes ~3 engine
    steps whether the engine shared one prefill or spent a step per request — both readings
    predict the same number, and wall clock cannot separate them either because the per-request
    vision tower is ~60% of the cost and never batches. Per-request `ttft_s` from the usage chunk
    is the instrument that works: admitted together, co-resident requests finish prefill together
    (spread → 0) and serialized ones stagger (spread → mean × 2(N-1)/(N+1)).
23. **torchvision `transforms.v2` and `transforms.functional` are different resamplers, and
    HF binds v2.** Both expose `resize` with the same signature and the same
    `BICUBIC` / `antialias=True` arguments; on uint8 they disagree by up to **20 levels out of
    255**. `image_processing_utils_fast` and `video_processing_utils` both do
    `from torchvision.transforms.v2 import functional as tvF`, so calling v1 is not "the same
    call" — it is a different algorithm. Our preprocessing used v1. It went unnoticed because
    the *image* gate's tolerance was 1e-2 while the cat fixture's worst disagreement was about
    one quantisation level (2/255 = 7.8e-3): passing, but on the wrong side of the band for the
    wrong reason. Video is where it surfaced — 1.6e-1, sixteen times the bar. Switching to v2
    made both exact (image `pixel_values` 8.09e-3 → **2.43e-4**), and the image tolerance is now
    1e-3 so a regression cannot hide there again. **When matching an HF processor, check which
    torchvision namespace it imported before assuming your call is equivalent.**
24. **The B3 scaffolding's assistant prefix was one newline short of HF's.** Its hand-written
    `<think>\n\n</think>\n` omits the trailing separator that HF's jinja emits, so the shipped
    template is *more* faithful than the string it replaced — and the 0.8B's greedy answer changes
    ("A cat" → "A snowshoe hare") on that one token. Compare prompts against
    `apply_chat_template`, not against earlier hand-assembly.

---

## 7. Files touched

**New:**
`python/mlc_llm/model/qwen3_5_moe_vl/{__init__,qwen3_5_moe_vl_model,qwen3_5_moe_vl_loader}.py` ·
`python/mlc_llm/conversation_template/qwen3_5_vl.py` ·
`scripts/{vit_tower_bench,vit_tower_parity,vl_teacher_forced_gate,vl_serve_smoke,
vl_engine_parity_gate,vl_prefix_cache_probe,vl_serve_http_gate,serve_concurrency_probe}.py` ·
`tests/multimodal/{test_mrope_position_ids_vs_hf,test_mrope_payload_marker_check,
test_vl_chat_template_vs_hf}.py` ·
`tests/python/conversation_template/test_qwen3_5_vl_template.py`

**Changed (this session):**
`scripts/vl_engine_parity_gate.py` — `--batch N` / `--max-num-sequence`; per-request keyed
collector with `ttft_s`; `_run_group`, `_decode_batch_histogram`, gate D. Also corrected two
stale claims in its own docs that B4 had invalidated (it asserted the radix cache carried all
but the first teacher-forced request; images never enter the radix tree, so each re-prefills) ·
`python/mlc_llm/op/mrope.py` (documents the Qwen2.5-vs-Qwen3.5 video conventions; running out of
grid rows now names them instead of raising `IndexError`) ·
`python/mlc_llm/model/qwen3_5_vl/qwen3_5_vl_image.py` (`smart_resize_video`, `preprocess_video`,
the video pixel budget; `_normalize_frames` / `_patchify` factored out of `preprocess_image` so
one copy of the patch layout serves both — **and switched to torchvision v2, trap 23**) ·
`tests/multimodal/test_preproc_parity.py` (pixel tolerance 1e-2 → 1e-3, which the v2 fix earns) ·
**new** `tests/multimodal/test_mrope_video_vs_hf.py` (video positions vs HF's own method) ·
**new** `tests/multimodal/test_video_preproc_parity.py` (video preprocessing vs HF's processor) ·
**new** `tests/multimodal/test_video_prompt_assembly.py` (whole video prompt vs HF's positions;
`split_temporal_blocks`, `video_timestamps`, `format_timestamp`) ·
`python/mlc_llm/serve/data.py` (`ImageData.video_from_url`, `_load_video_frames`) ·
`python/mlc_llm/protocol/conversation_protocol.py` (`video_url` content part; `_get_url_from_item`
takes a key and accepts a frame list) ·
`python/mlc_llm/interface/gen_config.py` (stamps `video_min_pixels` / `video_max_pixels`) ·
**new** `tests/multimodal/test_video_url_surface.py` (a client-shaped video request end to end) ·
**new** `scripts/vl_video_gate.py` (a video through the tower and the LM) ·
`validate.py` (`--reference-vl-video`, `_panning_frames`, `run_reference_vl_video`) ·
`scripts/vl_engine_parity_gate.py` (`_segment_prompt` / `_prompt_builder` generalise the
one-image split to N blocks; modality inferred from the cache).

**Changed (earlier):**
`python/mlc_llm/model/qwen3_5_moe/{qwen3_5_moe_model,qwen3_5_moe_loader}.py` (position_ids thread;
`map_text_backbone` / `map_remaining_1to1` extracted for reuse) ·
`python/mlc_llm/model/vision/qwen3_vl_vit.py` (`Qwen3VLVisionConfig.from_hf`, `no_quantization`) ·
`python/mlc_llm/model/qwen3_5_vl/qwen3_5_vl_model.py` (uses `from_hf`) ·
`python/mlc_llm/model/model.py` (registration) ·
`python/mlc_llm/serve/data.py` (`ImageData` aux form + `grid_thw`, `from_url` dispatch, pos-embed
loader) ·
`python/mlc_llm/serve/engine_base.py` (`_model_dir` stamp; `compute_mrope_payload`) ·
`python/mlc_llm/serve/{engine.py,sync_engine.py}` (mRoPE payload at `create_request`) ·
`cpp/serve/{data.h,data.cc,model.h,model.cc,request.h,request.cc,request_state.h}` ·
`cpp/serve/{engine.cc,threaded_engine.cc}` (packed `create_request`) ·
`cpp/serve/engine_actions/{action_commons.h,action_commons.cc,batch_prefill_base.h,
batch_prefill_base.cc,new_request_prefill.cc,batch_decode.cc}` ·
`python/mlc_llm/protocol/conversation_protocol.py` (`image_prefix` / `image_suffix`) ·
`python/mlc_llm/conversation_template/__init__.py` (registration) ·
`python/mlc_llm/interface/gen_config.py` (`_gen_vision_preproc_config`; template allow-list) ·
`python/mlc_llm/model/qwen3_5_vl/qwen3_5_vl_image.py` (`min_pixels` / `max_pixels`) ·
`tests/multimodal/test_preproc_parity.py` (4K resize-budget case) ·
`validate.py` (fp8 in `_load_hf_vl`, `_vl_preproc_kwargs`, `--vl5-cache`, `_has_fn` batch fallback)

**Incidental fix:** `ImageData.__init__` set `self.embed_size` before establishing the handle and
tvm_ffi's `Object` uses `__slots__` — so *every* Python-side `ImageData` construction raised
`AttributeError`, on the llava path too. It simply had no caller that reached it.

---

## 8. Commits

| | |
|---|---|
| `8806349a` | §24 + A1–A3 — tower priced; MoE-VL model, loader, quantization exclusion |
| `1470bdda` | A4 — converted + compiled; gate blocked on memory; invalid harness withdrawn |
| `78af882f` | B1+B2 — `ImageData` aux form; `ImageEmbed` branches |
| `3595b366` | B3 foundation — `get_mrope_position_ids` matches HF exactly, regression-tested |
| `86fbc165` | §24.7 — tower gate lands; §24.6's diagnosis corrected |
| `20f7899f` | §24.8 — 35B runs end to end; 237/250 teacher-forced, 5/5 at prefill |
| `8ce281ab` | §24.9 — implementation exact; 5 flips are 4-bit rare-word recall |
| `76092008` | B3 part 1 — `Request` carries the mRoPE payload |
| `4271cf28` | B3 part 2 — payload computed at admission, crosses the `create_request` FFI |
| `6b52b73f` | B3 parts 3+4 — sliced per chunk, forwarded into the model; **the 0.8B VL serves an image** |
| `878b5eb6` | docs — gameplan brought up to date; serving smoke test landed |
| `83c9a75c` | B5 — VL chat template, byte-exact vs HF; pixel budget surfaced; **an ordinary client request serves** |
| `584d4351` | gate 6 — **the engine's serving path is exact**: positions element-for-element, free-running 184/184 |
| `eb8afb17` | B4 — images never enter the radix tree, so the delta-keying bug cannot occur; gate 6's caching claim corrected |
| `9548560c` | gate 7 — HTTP serving works; **found and fixed a concurrency wedge**; 0.8B VL rebuilt as `lib_vl4.so` |
| `aa45555e` | docs — handoff: §1.5 start-here, §5.5 the wedge, current-artifact table, traps 19–21 |
| `1b634c57` | gate D — **batch > 1 is numerically gated** on the 0.8B; the 35B rebuilt and found **batch-1 by design**; §5.4's batch-dependent flip withdrawn as unreproduced; traps 21–22 |
| `169bce50` | video mRoPE is **already exact** — §5.6 was pointing at the wrong convention (Qwen2.5 vs Qwen3.5 video) |
| `a3c0a180` | video **preprocessing** matches HF — and caught the torchvision v1/v2 resampler bug on the shipped image path (trap 23) |
| `d62dadc7` | video **prompt assembly** — and a clip needs no engine change: the tower is per-patch independent (measured 0.0) |
| `f2422c0b` | a **`video_url` request** renders the real layout; no container decoder required |
| `3a2761f4` | a video **runs end to end**, through the tower and the LM |
| `03b4ed66` | video **token parity: 29/29**, free-running reproduces the reference exactly |
| `47f10dcb` | batched prefill closes as **impossible by construction** (RNN state caps it at one sequence) |
| `34b6ecf3` | docs — handoff rewritten for a cold start |
| `3fd48f19` | **mp4 decodes**, and decodes only the frames sampling keeps; `test_vit_parity_diag.py`'s collection error fixed |
| `a17d734c` | `qwen2_5_vl` position plumbing — three bugs, one of them a decode delta folded to constant zero; **and the model turns out to be unreachable** |
| *HEAD* | **flash attention at head_dim 72: the 35B tower −36.5%**, 976.97 → 620.02 ms. `TX` was the lever the original sweep never varied |
