# Serving images and video with MLC-LLM

How to build, serve, and send multimodal requests to a Qwen3.5 / Qwen3.6 VL model, plus the
behaviours that will otherwise surprise you.

Everything here is verified against the two models built in this tree — `Qwen3.5-0.8B` (dense,
unquantized) and `Qwen3.6-35B-A3B` (MoE, `q4f16_1`). Internal design notes and the gate results
live in [qwen35_vision.md](qwen35_vision.md).

---

## 1. Supported models

| model type | use for | vision |
|---|---|---|
| `qwen3_5_vl` | dense Qwen3.5 VL checkpoints | ✅ images + video |
| `qwen3_5_moe_vl` | MoE Qwen3.5/3.6 VL checkpoints | ✅ images + video |
| `qwen3_5`, `qwen3_5_text` | dense, text-only | ❌ tower dropped |
| `qwen3_5_moe`, `qwen3_5_moe_text` | MoE, text-only | ❌ tower dropped |

## 2. Build — the one step people get wrong

> ⚠️ **A VL checkpoint's `config.json` declares a *text-only* model type.**
> Qwen3.5/3.6 VL checkpoints say `"model_type": "qwen3_5"` or `"qwen3_5_moe"` while carrying a
> `vision_config`, because upstream has no separate name for the multimodal variant. With
> `--model-type auto`, MLC believes it, and **every `model.visual.*` tensor is silently
> dropped** — no error, no missing-weight report. You get a model that reads text and cannot
> see. This is how the 35B was first built in this tree, losing 333 tensors.
>
> **Always pass `--model-type` explicitly.** Since `ae382187`, `auto` prints a warning naming
> the override; do not rely on noticing it.

```bash
SNAP=$(python3 -c "import glob;print(glob.glob('$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.6-35B-A3B/snapshots/*')[0])")

python -m mlc_llm convert_weight "$SNAP" --quantization q4f16_1 \
  --model-type qwen3_5_moe_vl --device cuda:0 -o dist/qwen3_6-35B-A3B-vl-q4f16_1

python -m mlc_llm gen_config "$SNAP" --quantization q4f16_1 \
  --model-type qwen3_5_moe_vl --conv-template qwen3_5_vl \
  -o dist/qwen3_6-35B-A3B-vl-q4f16_1

MLC_MOE_GEMM_V2=1 python -m mlc_llm compile \
  dist/qwen3_6-35B-A3B-vl-q4f16_1/mlc-chat-config.json \
  --device cuda --opt "flashinfer=1;cublas_gemm=1;cudagraph=1" \
  -o dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so
```

For a dense model use `--model-type qwen3_5_vl`. Use `--conv-template qwen3_5_vl_nothink` if you
want short answers instead of the model's `<think>` reasoning preamble.

**Check the build kept its vision:** the config should have a `vision_config`, and the weight
count should include the tower.

```bash
python -c "import json;c=json.load(open('dist/qwen3_6-35B-A3B-vl-q4f16_1/mlc-chat-config.json'));print('vision_config' in c['model_config'])"
```

## 3. Start the server

```bash
python -m mlc_llm serve dist/qwen3_6-35B-A3B-vl-q4f16_1 \
  --model-lib dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so \
  --mode local --port 8000 \
  --overrides "max_num_sequence=1"      # required for the 35B — see §7
```

The 0.8B needs no override and serves concurrent requests normally.

The `"model"` field in a request is whatever the server reports — ask it rather than guessing:

```bash
curl -s http://127.0.0.1:8000/v1/models | python -c "import json,sys;print(json.load(sys.stdin)['data'][0]['id'])"
```

## 4. Images

An OpenAI-shaped chat completion with an `image_url` content part. Both a bare string and the
`{"url": ...}` object work; `data:` and `http(s)` URLs are accepted.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "dist/qwen3_6-35B-A3B-vl-q4f16_1",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}},
    {"type": "text", "text": "Describe this image in one sentence."}
  ]}],
  "max_tokens": 128, "temperature": 0
}'
```

**Several images in one message** — just add more parts. Each gets its own vision block and its
own position advance:

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
  {"type": "text", "text": "What changed between these two?"}
]}
```

Text parts may come before or after the images; the order you write is the order the model sees.

## 5. Video

Same shape, with `video_url`. **Four input forms**, three of which need no video decoder:

| form | `video_url` value | frame rate |
|---|---|---|
| Animated GIF / WebP / APNG | a `data:` or `http(s)` URL | from the per-frame `duration` |
| **List of per-frame image URLs** | a JSON **array** of image URLs | unknown → falls back to 24 |
| A single still image | an image URL | n/a — becomes one temporal patch |
| Real container (mp4/mkv/webm/…) | a `data:` or `http(s)` URL | from the stream header |

```bash
# a container
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "dist/qwen3_6-35B-A3B-vl-q4f16_1",
  "messages": [{"role": "user", "content": [
    {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
    {"type": "text", "text": "What happens in this video?"}
  ]}],
  "max_tokens": 128, "temperature": 0
}'
```

```json
// a list of frames — the form that always works, no decoder involved
{"type": "video_url", "video_url": [
  "data:image/png;base64,...",
  "data:image/png;base64,...",
  "data:image/png;base64,..."
]}
```

### mp4 and other containers need PyAV

```bash
pip install av
```

Without it, a container raises a `ValueError` naming that install line. **Nothing falls back
silently** — a half-decoded clip captioned confidently is worse than an error. Only the frames
sampling actually keeps are decoded, so a long clip does not land on the heap whole.

### How a clip becomes tokens

Worth understanding, because it explains both the cost and the frame count you get back:

1. **Sampling.** Frames are sampled at a target **2 fps**, bounded to at least **4** and at most
   **768** frames (`numpy.linspace(...).round()`). A 3-second 30 fps clip → 6 frames; a 1-second
   clip → 4 (the floor).
2. **Temporal patches.** Frames are paired — **2 frames per patch**. An odd tail repeats the
   last frame. 6 sampled frames → 3 patches.
3. **Layout.** Each patch becomes its own vision block preceded by a timestamp, exactly as the
   model was trained:

   ```
   <0.1 seconds><|vision_start|>[…]<|vision_end|><0.4 seconds><|vision_start|>[…]<|vision_end|>What happens?
   ```

So a clip costs roughly *(frames ÷ 2)* vision blocks, and **an image and a clip can appear in the
same message**.

## 6. Python API

```python
from mlc_llm import MLCEngine

engine = MLCEngine(
    model="dist/qwen3_6-35B-A3B-vl-q4f16_1",
    model_lib="dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so",
    mode="interactive",
)
response = engine.chat.completions.create(
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
        {"type": "text", "text": "Describe this image."},
    ]}],
    max_tokens=128, temperature=0.0, stream=False,
)
print(response.choices[0].message.content)
engine.terminate()
```

`AsyncMLCEngine` takes the same arguments and is what the HTTP server uses. Content parts are
identical in both.

## 7. Behaviours to plan around

These are **design constraints, not bugs**, and each has cost someone time:

| | |
|---|---|
| **The 35B decodes at batch 1 only** | `batch_decode` is compiled with the batch pinned to a literal `1` so the MoE block folds into a `dequantize_gemv` — a deliberate 51× win at b=1. Serve it with `max_num_sequence=1`. The 0.8B is unaffected. |
| **VL requests never prefix-cache** | An image-bearing request never enters the radix tree, so repeating the same image reuses nothing. Text-only prompts on a VL model *do* cache. This is safe by construction, not a missed optimisation. |
| **Prefill is one sequence per step** | An RNN state (Qwen3.5 is hybrid at both sizes) cannot run a forward across a sequence boundary, so prompts are never batched together. Decode *is* batched. |
| **Concurrent ttft is additive** | N images is N towers' worth of work and the GPU is already saturated — at concurrency 8, 94% of wall clock is GPU time. More concurrency raises throughput, not per-request latency. |

### Cost

The vision tower dominates time-to-first-token. At 2520 patches (a 42×60 grid):

| | tower + merger |
|---|---:|
| Qwen3.5-0.8B | ~171 ms |
| Qwen3.6-35B-A3B | ~620 ms |

Video multiplies this by the number of temporal patches, and frames do not batch across
requests. An 8-frame clip on the 35B is roughly 4 blocks of prefill before any text is generated
— budget for it.

## 8. Tuning the pixel budget

Images and video have **separate** budgets, in `mlc-chat-config.json` under
`model_config.vision_config`. Lowering `max_pixels` is the most direct latency lever, since
patch count drives the tower quadratically.

| key | default | applies to |
|---|---:|---|
| `min_pixels` | 65536 | images |
| `max_pixels` | 16777216 | images |
| `video_min_pixels` | 4096 | video |
| `video_max_pixels` | 25165824 | video |

`gen_config` stamps all four from the checkpoint's preprocessor configs. If they are absent
(configs generated before that), the same values apply as built-in defaults — re-run `gen_config`
to make them explicit and editable.

## 9. Troubleshooting

| symptom | cause |
|---|---|
| Model answers but clearly never saw the image | Built with a text-only `--model-type`. Rebuild with `qwen3_5_vl` / `qwen3_5_moe_vl` (§2). |
| `ValueError: ... pip install av` | A container was sent without PyAV installed. Install it, or send a frame list. |
| `Could not decode this video` | Not an animated image and not a container PyAV can open — often a truncated or mislabelled file. |
| Requests hang once more than one is in flight (35B) | Serve with `max_num_sequence=1` (§7). |
| Video returns more/fewer blocks than expected | Sampling: 2 fps, floor of 4 frames, 2 frames per block (§5). |
| Repeating the same image is no faster | Expected — VL requests never prefix-cache (§7). |

## 10. Verifying an install

No GPU or weights needed:

```bash
python -m pytest tests/multimodal tests/python/op/test_mrope.py \
  tests/python/conversation_template/test_qwen3_5_vl_template.py -q
```

With the model built:

```bash
python scripts/vl_serve_smoke.py --model-dir <dir> --lib <lib>   # an image end to end
python scripts/vl_video_gate.py  --model-dir <dir> --lib <lib>   # a video end to end
python scripts/vl_video_gate.py  --model-dir <dir> --lib <lib> --container mp4
```
