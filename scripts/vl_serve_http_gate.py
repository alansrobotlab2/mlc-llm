"""Gate 7 — a running `mlc_llm serve` answering real OpenAI requests with images.

Everything before this drove the engine in-process. This drives the REST server, which
is the surface an actual client sees: `Conversation.as_prompt` renders the `image_url`
part, `compute_mrope_payload` runs at admission, and — unlike every earlier gate —
more than one request can be in flight at once.

Four probes:

  1. **one image** — a coherent description, and the plain-text control still works.
  2. **two images in one message** — `compute_mrope_payload` advances each image's H/W
     axes independently, and raises if the `<|vision_start|>`-marked count disagrees
     with the number admitted. This is the first thing to exercise that.
  3. **concurrent, different images** — the real gate. Each answer must equal the
     answer the *same* image got when it ran alone. Comparing against a recorded
     sequential answer rather than eyeballing for plausibility is what makes cross-talk
     detectable: an image that inherited another's pages still reads fine.
  4. **concurrent, identical images** — the same prompt N times at once. Fans out over
     one shared prefix, which is where a fork/reuse race would show.

Greedy throughout (`temperature=0`), so the sequential and concurrent answers are
comparable by string equality.

Start the server first:

    python -m mlc_llm serve dist/qwen3_6-35B-A3B-vl-q4f16_1 \
      --model-lib dist/qwen3_6-35B-A3B-vl-q4f16_1/lib_vl.so --mode local

then:

    python scripts/vl_serve_http_gate.py
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import time
from pathlib import Path

import requests
from PIL import Image

DEFAULT_URL = "http://127.0.0.1:8000"
IMAGE_A = "tests/multimodal/cat.jpeg"
IMAGE_B = "tests/multimodal/fixture_448.png"
QUERY = "Describe this picture in one short sentence."


def _data_uri(path_or_image, tmpdir: Path, name: str, max_side: int) -> str:
    """Encode as a data URI, downscaling so the vision tower stays affordable.

    The 35B tower has no flash path (head_dim 72, §24.3) and materializes an fp32
    score tensor quadratic in the patch count — 2520 patches OOM-killed the server at
    44 GB RSS. This gate is about the *serving* path (mRoPE through HTTP, concurrency,
    cross-talk); tower cost is priced separately and full-resolution images are already
    proven end to end in-process by `vl_prefix_cache_probe.py`.
    """
    image = (
        path_or_image
        if isinstance(path_or_image, Image.Image)
        else Image.open(path_or_image).convert("RGB")
    )
    if max_side and max(image.size) > max_side:
        scale = max_side / max(image.size)
        image = image.resize(
            (max(32, int(image.width * scale)), max(32, int(image.height * scale))),
            Image.BICUBIC,
        )
    path = tmpdir / f"vl_gate7_{name}.png"
    image.save(path)
    return f"data:image/png;base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _post(url: str, model: str, content, max_tokens: int, timeout: int = 180):
    """Never block forever: a stalled engine must be reported, not waited on.

    The engine can stop progressing while uvicorn keeps answering `/v1/models`, so a
    missing response looks identical to a slow one. Bounding it is what turns "the gate
    hung" into "request N timed out after T seconds".
    """
    try:
        response = requests.post(
            f"{url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": False,
            },
            timeout=timeout,
        )
    except requests.exceptions.Timeout:
        return f"<TIMEOUT after {timeout}s>"
    except requests.exceptions.RequestException as exc:
        return f"<CONNECTION ERROR: {type(exc).__name__}>"
    if response.status_code != 200:
        return f"<HTTP {response.status_code}: {response.text[:300]}>"
    return response.json()["choices"][0]["message"]["content"].strip()


def _bad(answer: str) -> bool:
    return answer.startswith(("<TIMEOUT", "<CONNECTION", "<HTTP"))


def _image_content(uri: str, query: str):
    return [{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": query}]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=DEFAULT_URL)
    p.add_argument("--model", default=None, help="Defaults to whatever /v1/models reports.")
    p.add_argument("--image-a", default=IMAGE_A)
    p.add_argument("--image-b", default=IMAGE_B)
    p.add_argument("--query", default=QUERY)
    p.add_argument("--max-tokens", type=int, default=48)
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--tmpdir", default="/tmp")
    p.add_argument(
        "--timeout", type=int, default=180, help="Per-request seconds before calling it a stall."
    )
    p.add_argument(
        "--max-side",
        type=int,
        default=448,
        help="Downscale images to this longest side. 0 keeps full resolution, which the "
        "35B tower may not have the memory for — see _data_uri.",
    )
    args = p.parse_args()

    models = requests.get(f"{args.url}/v1/models", timeout=30).json()
    model = args.model or models["data"][0]["id"]
    print(f"[gate7] server={args.url} model={model}")

    tmpdir = Path(args.tmpdir)
    # A third image so concurrency is more than a pair. Rotating A gives different
    # pixels with plausible content, which is a fairer test than a synthetic swatch.
    image_c = Image.open(args.image_a).convert("RGB").rotate(180)
    uris = {
        "A": _data_uri(args.image_a, tmpdir, "a", args.max_side),
        "B": _data_uri(args.image_b, tmpdir, "b", args.max_side),
        "C": _data_uri(image_c, tmpdir, "c", args.max_side),
    }
    print(f"[gate7] images downscaled to a {args.max_side}px longest side")

    ok = True

    print(f"\n0. {args.concurrency} concurrent TEXT requests — is concurrency itself sound?")
    print("   (runs first so an image-specific stall can be told apart from a general one)")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(_post, args.url, model, "Name one primary colour.", 16, args.timeout)
            for _ in range(args.concurrency)
        ]
        text_concurrent = [f.result() for f in futures]
    for i, answer in enumerate(text_concurrent):
        print(f"  [{i}] {answer[:80]!r}")
    text_concurrency_ok = not any(_bad(a) for a in text_concurrent)
    print(f"  concurrent text works: {'YES' if text_concurrency_ok else 'NO'}")
    ok &= text_concurrency_ok

    print("\n1. one image at a time, plus a text-only control")
    sequential = {}
    for name, uri in uris.items():
        started = time.time()
        answer = _post(args.url, model, _image_content(uri, args.query), args.max_tokens, args.timeout)
        sequential[name] = answer
        print(f"  image {name}  ({time.time() - started:5.1f}s)  {answer[:100]!r}")
        ok &= not _bad(answer)
    text_answer = _post(args.url, model, "Name one primary colour.", args.max_tokens, args.timeout)
    print(f"  text-only         {text_answer[:100]!r}")
    ok &= not _bad(text_answer)

    distinct = len({sequential[n] for n in uris}) == len(uris)
    print(f"  the three images give distinct answers: {'YES' if distinct else 'NO'}")
    ok &= distinct

    print("\n2. two images in one message")
    two = [
        {"type": "image_url", "image_url": {"url": uris["A"]}},
        {"type": "image_url", "image_url": {"url": uris["B"]}},
        {"type": "text", "text": "Describe each of the two pictures in one short sentence each."},
    ]
    answer = _post(args.url, model, two, args.max_tokens * 2, args.timeout)
    print(f"  {answer[:240]!r}")
    ok &= not _bad(answer)

    print(f"\n3. {args.concurrency} concurrent requests, different images")
    names = [list(uris)[i % len(uris)] for i in range(args.concurrency)]
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(names)) as pool:
        futures = [
            pool.submit(
                _post, args.url, model, _image_content(uris[n], args.query), args.max_tokens, args.timeout
            )
            for n in names
        ]
        concurrent_answers = [f.result() for f in futures]
    print(f"  {len(names)} requests in {time.time() - started:.1f}s")
    for name, answer in zip(names, concurrent_answers):
        match = answer == sequential[name]
        print(f"  image {name}  {'MATCHES sequential' if match else 'DIFFERS'}  {answer[:80]!r}")
        if not match:
            print(f"      sequential was: {sequential[name][:80]!r}")
        ok &= match

    print(f"\n4. {args.concurrency} concurrent requests, all image A")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(
                _post, args.url, model, _image_content(uris["A"], args.query), args.max_tokens, args.timeout
            )
            for _ in range(args.concurrency)
        ]
        same_answers = [f.result() for f in futures]
    agree = all(a == sequential["A"] for a in same_answers)
    print(f"  all {args.concurrency} match the sequential answer: {'YES' if agree else 'NO'}")
    if not agree:
        for i, a in enumerate(same_answers):
            print(f"    [{i}] {a[:90]!r}")
    ok &= agree

    print(f"\n[gate7] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
