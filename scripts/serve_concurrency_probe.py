"""Does a running `mlc_llm serve` answer N concurrent requests at all?

A one-question control, deliberately smaller than `vl_serve_http_gate.py`: send the
same short *text* prompt N times at once and report how many come back. Gate 7 found
that concurrent requests stall the engine indefinitely on both the 35B VL and the 0.8B
VL — this is what tells you whether that is a property of the VL builds or of the
branch, by pointing it at a text-only build.

Sequential first, so "the server works at all" and "the server works concurrently" are
never confused. A stalled engine keeps answering `/v1/models` while never completing a
completion, so every request is bounded and a timeout is reported as a timeout.

    python scripts/serve_concurrency_probe.py --url http://127.0.0.1:8002
"""

from __future__ import annotations

import argparse
import concurrent.futures
import time

import requests

PROMPT = "Name one primary colour."


def _post(url: str, model: str, timeout: int, max_tokens: int):
    started = time.time()
    try:
        response = requests.post(
            f"{url}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": PROMPT}],
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "stream": False,
            },
            timeout=timeout,
        )
    except requests.exceptions.Timeout:
        return f"<TIMEOUT after {timeout}s>", time.time() - started
    except requests.exceptions.RequestException as exc:
        return f"<{type(exc).__name__}>", time.time() - started
    if response.status_code != 200:
        return f"<HTTP {response.status_code}>", time.time() - started
    text = response.json()["choices"][0]["message"]["content"]
    return text.strip().replace("\n", " ")[:60], time.time() - started


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default=None)
    p.add_argument("--concurrency", type=int, default=3)
    p.add_argument("--timeout", type=int, default=90)
    p.add_argument("--max-tokens", type=int, default=16)
    args = p.parse_args()

    model = args.model or requests.get(f"{args.url}/v1/models", timeout=30).json()["data"][0]["id"]
    print(f"[conc] {args.url}  model={model}")

    print("\nsequential (does it work at all?)")
    answer, elapsed = _post(args.url, model, args.timeout, args.max_tokens)
    print(f"  [0] {elapsed:6.1f}s  {answer!r}")
    sequential_ok = not answer.startswith("<")
    if not sequential_ok:
        print("[conc] the server does not answer a single request; nothing else means anything")
        return 1

    print(f"\n{args.concurrency} concurrent")
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [
            pool.submit(_post, args.url, model, args.timeout, args.max_tokens)
            for _ in range(args.concurrency)
        ]
        results = [f.result() for f in futures]
    for i, (answer, elapsed) in enumerate(results):
        print(f"  [{i}] {elapsed:6.1f}s  {answer!r}")
    completed = sum(1 for a, _ in results if not a.startswith("<"))
    print(f"\n[conc] {completed}/{args.concurrency} completed in {time.time() - started:.1f}s")

    print("\nsequential again (did the concurrent burst wedge the engine?)")
    answer, elapsed = _post(args.url, model, args.timeout, args.max_tokens)
    print(f"  [0] {elapsed:6.1f}s  {answer!r}")
    recovered = not answer.startswith("<")
    print(f"[conc] engine still serves after the burst: {'YES' if recovered else 'NO — WEDGED'}")

    ok = completed == args.concurrency and recovered
    print(f"\n[conc] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
