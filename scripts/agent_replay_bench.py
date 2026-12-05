#!/usr/bin/env python3
"""Replay the voice agent's request pattern against one in-process engine.

Why this exists. Every prefill number in workplan-cuda-13.md is pp512/pp2048 from a cold
or salted prompt. The deployment (alfiebot_ws/src/alfie_agent) does something else: it
pins a ~1.9k-token base system prompt, then every generation sends
`[episode system prompt] + history + [user turn]` and the engine decides how much of that
it can skip. What matters there is `prefill_tokens` per generation — how much of the
prompt the prefix cache failed to cover — not the prefill rate. This script measures that.

One process = one engine = one configuration (a second MLCEngine in a process dies in
cudaMalloc). Run it once per leg and diff the JSON.

The episode it replays mirrors agent_node/harness:

  pin        [base system prompt, "hi"], max_tokens=1, debug_config.pinned_system_prompt
  episode    system prompt = base + "# Memory" profile + "# Recent context" preamble
  turn k     [episode prompt] + history + [user k], where the *model's* copy of user k
             carries a "(Speaking: x)" note and sometimes a prefetched <context> block
  tool turn  gen 0, then [..., assistant raw, user <tool_response>] -> gen 1
  history    "agent"    stores the bare user text and the cleaned reply (what ships)
             "faithful" stores exactly what the model saw and generated

Two episodes run back to back with different memory preambles, so the second episode's
first turn meets whatever the first episode left in the prefix cache.

    python scripts/agent_replay_bench.py --recycling 0 --history agent --out a.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

AGENT_SRC = "/home/alfie/alfiebot_ws/src/alfie_agent"

PROFILE = """\
- Alan built Alfie over the winter and prefers short, direct answers with no preamble.
- The workshop is the room with the long bench under the north window; the charging dock
  sits to the left of the bench, next to the filament shelf.
- Alan drinks black coffee in the morning and green tea after lunch, never after four.
- The cat is called Biscuit. She is allowed on the couch but not on the workbench, and she
  dislikes the sound the gripper makes when it closes quickly.
- Tuesdays and Thursdays are recording days for teleoperation data, usually after dinner.
- Alan asked to be reminded to stretch if he has been at the desk for more than two hours.
- The kitchen light switch is unreliable; the lamp on the counter is the better choice.
- Visitors should be greeted by name if the voice is recognised and otherwise politely."""

RECENT = [
    """\
Earlier today (most recent last):
- 09:12 Alan asked about the weather and decided to postpone the bike ride to the weekend.
- 09:40 Alan asked Alfie to look for the blue screwdriver; it was found on the filament shelf.
- 11:05 Talked about the gripper calibration; the left finger was closing two millimetres
  short and Alan adjusted the offset in the firmware configuration.
- 13:30 Alan mentioned his sister Maria is visiting on Saturday and wants to see the arm demo.
- 14:10 Alfie summarised a note about the new motor drivers from the vault.""",
    """\
Earlier today (most recent last):
- 16:02 Alan asked how long the battery had been charging; it had been on the dock an hour.
- 16:25 Looked up a recipe for lentil soup and read the ingredient list aloud.
- 17:10 Alan asked Alfie to remember that the spare fuses are in the red toolbox drawer.
- 18:45 A visitor's voice was not recognised; Alfie greeted them without using a name.
- 19:20 Recorded six teleoperation episodes of the cup stacking task before dinner.""",
]

CONTEXT = (
    "<context>\n[vault] workshop/bench-notes.md: The long bench has three power strips. "
    "The left strip feeds the soldering station and the fume extractor, the middle strip "
    "feeds the two monitors, and the right strip is reserved for the robot dock and must "
    "never be switched off while a recording session is running.\n"
    "[fact] The spare fuses are in the red toolbox drawer.\n</context>"
)

# (user text, has prefetched context, kind) — kind is "" | "tool" | "cancel".
# A "cancel" turn is a barge-in: the stream is dropped after a few tokens and, as in
# agent_node._run_turn, a cancelled turn leaves nothing in the history. 228 of 773 heard
# utterances in the robot's logs ended that way, so it is not a corner case.
TURNS = [
    ("Hey Alfie, what did we talk about this morning?", False, ""),
    ("Which power strip is the dock plugged into?", True, ""),
    ("Can you check what the weather is doing this afternoon?", False, "tool"),
    ("Okay. And remind me where the spare fuses are.", True, ""),
    ("Tell me everything you know about the history of the steam engine.", False, "cancel"),
    ("Thanks. Tell me a short joke about robots.", False, ""),
    ("One more. Make it about cats this time.", False, ""),
]

TOOL_RESPONSE = (
    "<tool_response>\n"
    + json.dumps(
        {
            "tool": "weather",
            "result": {
                "location": "home",
                "now": "partly cloudy, 14 C, wind 12 km/h from the west",
                "afternoon": "clouding over, light rain likely after 4 pm, high of 16 C",
                "evening": "rain easing by 8 pm, low of 9 C",
            },
        }
    )
    + "\n</tool_response>"
)


SCRIPTED_TOOL_CALL = '<tool_call>{"name": "weather", "arguments": {}}\n</tool_call>'


def build_prompts():
    sys.path.insert(0, AGENT_SRC)
    from alfie_agent import prompt_builder, tools  # pylint: disable=import-outside-toplevel

    soul = prompt_builder.load_soul("~/obsidian")
    specs = tools.list_tools()
    base = prompt_builder.build_system_prompt(soul, specs)
    episodes = [
        prompt_builder.build_system_prompt(soul, specs, recent_memory=r, profile=PROFILE)
        for r in RECENT
    ]
    return base, episodes


def strip_markup(text):
    sys.path.insert(0, AGENT_SRC)
    from alfie_agent import harness  # pylint: disable=import-outside-toplevel

    return harness.strip_markup(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="dist/qwen3_6-35B-A3B-q4f16_1_fused")
    ap.add_argument("--model-lib", default="dist/qwen3_6-35B-A3B-q4f16_1_fused/lib.so")
    ap.add_argument("--prefix-cache-mode", default="radix")
    ap.add_argument("--recycling", type=int, default=0)
    ap.add_argument("--max-history", type=int, default=16)
    ap.add_argument("--max-num-sequence", type=int, default=2)
    ap.add_argument("--history", choices=["agent", "faithful"], default="agent")
    ap.add_argument("--pin", choices=["base", "episode", "none"], default="base")
    ap.add_argument(
        "--warm-episode",
        action="store_true",
        help="at episode start send [episode prompt, 'hi'] with max_tokens=1, unpinned — what "
        "the agent can do at wake-word time, before the user has finished speaking",
    )
    ap.add_argument(
        "--scripted",
        action="store_true",
        help="exactness-gate mode: the history carries canned replies instead of the model's "
        "own, so two legs see identical prompts and a divergence cannot cascade. Pair with a "
        "small --max-tokens (<= max_history - 4) so every turn also exercises a PopN rollback "
        "over the tokens the model generated and the script replaced.",
    )
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.5,
                    help="alfiebot's mlc_llm_serve_node default is 0.5")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from mlc_llm import AsyncMLCEngine  # pylint: disable=import-outside-toplevel
    from mlc_llm.serve import EngineConfig  # pylint: disable=import-outside-toplevel

    base, episodes = build_prompts()
    cfg = dict(
        prefix_cache_mode=args.prefix_cache_mode,
        max_num_sequence=args.max_num_sequence,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    if args.prefix_cache_mode == "radix":
        cfg.update(
            max_history_size=args.max_history,
            prefix_cache_max_num_recycling_seqs=args.recycling,
        )
    t0 = time.perf_counter()
    # Async, like the HTTP server: its abort path is the one a barge-in takes in production
    # (the sync engine shares one output queue across requests and a late abort delta lands
    # in the next request's stream).
    engine = AsyncMLCEngine(
        model=args.model_dir,
        model_lib=args.model_lib,
        device="cuda",
        mode="interactive",
        engine_config=EngineConfig(**cfg),
    )
    print(f"[replay] engine up in {time.perf_counter() - t0:.1f}s cfg={cfg}", flush=True)

    records = []

    loop = asyncio.new_event_loop()

    def generate(tag, messages, max_tokens, debug_config=None, cancel_after=None):
        return loop.run_until_complete(
            agenerate(tag, messages, max_tokens, debug_config, cancel_after)
        )

    async def agenerate(tag, messages, max_tokens, debug_config, cancel_after):
        extra = {"debug_config": debug_config} if debug_config else {}
        t_start = time.perf_counter()
        t_first = None
        parts = []
        usage = None
        stream = await engine.chat.completions.create(
            messages=messages,
            stream=True,
            temperature=0.0,
            max_tokens=max_tokens,
            stream_options={"include_usage": True},
            extra_body=extra,
        )
        async for chunk in stream:
            if cancel_after is not None and len(parts) >= cancel_after:
                await stream.aclose()  # GeneratorExit -> the engine aborts the request
                break
            if chunk.usage is not None:
                usage = chunk.usage
            for choice in chunk.choices:
                piece = choice.delta.content
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    parts.append(piece)
        t_end = time.perf_counter()
        text = "".join(parts)
        ex = (usage.extra or {}) if usage else {}
        rec = dict(
            tag=tag,
            prompt_tokens=usage.prompt_tokens if usage else -1,
            completion_tokens=usage.completion_tokens if usage else len(parts),
            prefill_tokens=ex.get("prefill_tokens", -1),
            ttft_engine_ms=1e3 * ex["ttft_s"] if "ttft_s" in ex else None,
            ttft_client_ms=1e3 * ((t_first or t_end) - t_start),
            wall_ms=1e3 * (t_end - t_start),
            decode_tps=ex.get("decode_tokens_per_s"),
            prefill_tps=ex.get("prefill_tokens_per_s"),
            text=text,
        )
        records.append(rec)
        print(
            f"[replay] {tag:14s} prompt {rec['prompt_tokens']:5d}  prefilled "
            f"{rec['prefill_tokens']:5d}  ttft {rec['ttft_client_ms']:7.1f} ms  "
            f"wall {rec['wall_ms']:7.1f} ms  out {rec['completion_tokens']:3d}  "
            f"| {text[:60]!r}",
            flush=True,
        )
        return text

    # Warm the kernels on an unrelated prompt so the first measured row is not JIT/alloc.
    generate("warmup", [{"role": "user", "content": "Count from one to five."}], 8)

    if args.pin == "base":
        generate(
            "pin",
            [{"role": "system", "content": base}, {"role": "user", "content": "hi"}],
            1,
            {"pinned_system_prompt": True},
        )

    for ep in range(args.episodes):
        system_prompt = episodes[ep % len(episodes)]
        if args.pin == "episode":
            generate(
                f"e{ep}.pin",
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": "hi"}],
                1,
                {"pinned_system_prompt": True},
            )
        if args.warm_episode:
            generate(
                f"e{ep}.warm",
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": "hi"}],
                1,
            )
        history = []
        for k, (text, has_ctx, kind) in enumerate(TURNS):
            is_tool = kind == "tool"
            model_text = f"(Speaking: Alan)\n{text}"
            if has_ctx:
                model_text = f"{CONTEXT}\n\n{model_text}"
            messages = (
                [{"role": "system", "content": system_prompt}]
                + history
                + [{"role": "user", "content": model_text}]
            )
            if kind == "cancel":
                generate(f"e{ep}.t{k}.cancel", messages, args.max_tokens, cancel_after=6)
                continue
            raw = generate(f"e{ep}.t{k}.gen0", messages, args.max_tokens)
            if args.scripted:
                raw = SCRIPTED_TOOL_CALL if is_tool else f"Scripted reply number {k}."
            if is_tool:
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": TOOL_RESPONSE})
                raw = generate(f"e{ep}.t{k}.gen1", messages, args.max_tokens)
                if args.scripted:
                    raw = f"Scripted reply number {k}."
            if args.history == "agent":
                history.append({"role": "user", "content": text})
                history.append({"role": "assistant", "content": strip_markup(raw).strip()})
            else:
                # Exactly the messages the model saw, tool exchange included.
                history = messages[1:] + [{"role": "assistant", "content": raw}]
        # Idle compaction, as agent_node does at episode end: an unrelated system prompt
        # that shares nothing with the pin and takes the recycling slot.
        generate(
            f"e{ep}.summarize",
            [{"role": "system", "content": "You compress a short spoken conversation into "
              "durable memory. Reply with ONLY a JSON object with keys summary and facts."}]
            + [m for m in history if m["role"] in ("user", "assistant")][-6:]
            + [{"role": "user", "content": "Summarize the conversation above as the JSON object described."}],
            64,
        )

    engine.terminate()
    meas = [r for r in records if ".gen" in r["tag"]]
    summary = dict(
        label=args.label,
        config=vars(args),
        generations=len(meas),
        prompt_tokens=sum(r["prompt_tokens"] for r in meas),
        prefill_tokens=sum(r["prefill_tokens"] for r in meas),
        ttft_ms_mean=sum(r["ttft_client_ms"] for r in meas) / len(meas),
        ttft_ms_max=max(r["ttft_client_ms"] for r in meas),
        wall_ms_sum=sum(r["wall_ms"] for r in meas),
        completion_tokens=sum(r["completion_tokens"] for r in meas),
    )
    print("[replay] SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "config"}))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(summary=summary, records=records), f, indent=1)


if __name__ == "__main__":
    main()
