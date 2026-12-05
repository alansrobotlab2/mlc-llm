"""Exact bf16 HF reference for Qwen4-35B-A3B on a 64 GB Orin, by streaming layers from disk.

The bf16 checkpoint is 114 GB (35B core + 20B n-gram table) and does not fit in RAM, so
nothing here ever holds more than one decoder layer: each pass walks the 40 layers once,
loading a layer's weights, running *every* prompt through it, and freeing it. The n-gram
table is never loaded — the PLE layer's embedding is replaced by a stub that reads only the
rows a pass needs, straight out of the safetensors shards.

A layer-streamed model cannot afford autoregressive generation (one 70 GB pass per token), so
the greedy reference is built by fixed point instead:

  1. MLC proposes a continuation (`--mlc-model-dir`, any quantization — it only proposes).
  2. One teacher-forced HF pass over prompt + continuation gives HF's argmax at every position.
  3. At the first position where they differ, keep HF's token, let MLC extend from there,
     and repeat. Converges in (#disagreements + 1) passes.

Every token in the output is HF bf16's argmax given the exact preceding reference tokens, so
it *is* HF greedy — MLC only saves the passes. Output is `scripts/high_margin_gate.py`'s
capture format, so its `--check` gates any lib against it.

  python scripts/qwen4_35b_reference.py --mlc-model-dir dist/qwen4-35B-A3B-q4f16_1 \
      --out tuning/high_margin_ref_qwen4_35b_bf16.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / ".qwen4_ref_site"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from safetensors import safe_open  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.masking_utils import (  # noqa: E402
    create_compression_mask,
    create_recurrent_attention_mask,
)
from transformers.models.qwen4_moe import modeling_qwen4_moe as M  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: E402

P = "model.language_model."


class Checkpoint:
    def __init__(self, path: Path):
        self.path = path
        self.weight_map = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self._handles = {}

    def _f(self, fname):
        if fname not in self._handles:
            self._handles[fname] = safe_open(str(self.path / fname), "pt", device="cpu")
        return self._handles[fname]

    def get(self, name):
        return self._f(self.weight_map[name]).get_tensor(name)

    def rows(self, name, lo, hi):
        return self._f(self.weight_map[name]).get_slice(name)[lo:hi]

    def prefix(self, prefix):
        return [k for k in self.weight_map if k.startswith(prefix)]


class RowGatherEmbedding(torch.nn.Module):
    """Stands in for the 20B-param n-gram nn.Embedding: reads only the requested rows."""

    def __init__(self, ckpt: Checkpoint, layer: int, parts: int, rows_total: int, dim: int, device):
        super().__init__()
        self.ckpt, self.layer, self.parts = ckpt, layer, parts
        self.shard_rows = rows_total // parts
        self.dim = dim
        self.weight = torch.nn.Parameter(torch.empty(1, device=device), requires_grad=False)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu()
        uniq, inv = torch.unique(flat, return_inverse=True)
        got = []
        for r in uniq.tolist():
            k, local = divmod(r, self.shard_rows)
            name = f"{P}layers.{self.layer}.ple.ple_embedding.ngram_embedding.shard_{k}.weight"
            got.append(self.ckpt.rows(name, local, local + 1)[0])
        out = torch.stack(got)
        return out[inv].reshape(*ids.shape, self.dim).to(self.weight.device, self.weight.dtype)


def load_module(module: torch.nn.Module, ckpt: Checkpoint, prefix: str, device, skip=()):
    sd = {}
    for k in ckpt.prefix(prefix):
        if any(s in k for s in skip):
            continue
        sd[k[len(prefix):]] = ckpt.get(k).to(device)
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    missing = [m for m in missing if not any(s in m for s in skip)]
    if missing or unexpected:
        raise RuntimeError(f"{prefix}: missing {missing[:5]} unexpected {unexpected[:5]}")


class StreamedQwen4:
    def __init__(self, path: Path, device="cuda", indexer_budget=None, dtype=torch.bfloat16):
        """`dtype=torch.float32` upcasts each layer as it is streamed in. bf16 is the checkpoint's
        dtype but not a usable oracle on chat-template text: there, appending tokens alone moves
        bf16 logits by up to 7.8 (kernel shapes change), against 1e-4 in fp32."""
        self.dtype = dtype
        self.ckpt = Checkpoint(path)
        cfg = Qwen4MoeConfig.from_pretrained(path).text_config
        cfg._attn_implementation = "sdpa"
        if indexer_budget is not None:
            cfg.indexer_budget = indexer_budget
        self.cfg, self.device = cfg, device
        with torch.device("meta"):
            self.embed = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.mixer = M.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
            self.lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        load_module(self.embed, self.ckpt, P + "embed_tokens.", device)
        load_module(self.mixer, self.ckpt, P + "hyper_connection_mixer.", device)
        load_module(self.lm_head, self.ckpt, "lm_head.", device)
        for mod in (self.embed, self.mixer, self.lm_head):
            mod.to(dtype)
        self.rotary = M.Qwen4MoeTextRotaryEmbedding(cfg).to(device)

    def _layer(self, i):
        cfg = self.cfg
        with torch.device("meta"):
            layer = M.Qwen4MoeTextDecoderLayer(cfg, i)
        skip = ()
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            rows, dim = emb.ngram_embedding.num_embeddings, emb.ngram_embedding.embedding_dim
            emb.ngram_embedding = RowGatherEmbedding(self.ckpt, i, cfg.split_ngram_parts, rows, dim, self.device)
            skip = ("ngram_embedding",)
        load_module(layer, self.ckpt, f"{P}layers.{i}.", self.device, skip=skip)
        return layer.to(self.dtype).eval()

    @torch.no_grad()
    def forward(self, seqs: list[list[int]], head=None):
        """Logits (fp32, cpu) for every position of every sequence. One weight stream.

        `head(mixed_hidden)` replaces the lm_head step (e.g. to avoid materialising
        full-vocab fp32 logits for long sequences)."""
        cfg, dev = self.cfg, self.device
        states = []
        for ids in seqs:
            x = torch.tensor([ids], device=dev)
            emb = self.embed(x)
            pos = torch.arange(len(ids), device=dev).view(1, 1, -1).expand(3, 1, -1)
            masks = {
                "indexed_attention": create_compression_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None),
                "linear_attention": create_recurrent_attention_mask(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None),
            }
            ple_ids = x
            if masks["linear_attention"] is not None:
                ple_ids = torch.where(masks["linear_attention"].bool(), x, cfg.eos_token_id)
            states.append(
                dict(h=emb.repeat(1, 1, cfg.hc_count), pe=self.rotary(emb, pos), masks=masks, ple_ids=ple_ids)
            )
        t0 = time.perf_counter()
        for i in range(cfg.num_hidden_layers):
            layer = self._layer(i)
            for st in states:
                st["h"] = layer(
                    st["h"],
                    position_embeddings=st["pe"],
                    attention_mask=st["masks"]["indexed_attention"],
                    conv_mask=st["masks"]["linear_attention"],
                    cache=None,
                    ple_input_ids=st["ple_ids"],
                )
            del layer
            torch.cuda.empty_cache()
            print(f"\r  layer {i + 1}/{cfg.num_hidden_layers} ({time.perf_counter() - t0:.0f}s)", end="", flush=True)
        print()
        if head is not None:
            return [head(self.mixer(st["h"])) for st in states]
        return [self.lm_head(self.mixer(st["h"])).float()[0].cpu() for st in states]


def mlc_proposer(model_dir: str, lib: str | None):
    from mlc_llm import MLCEngine
    from mlc_llm.protocol.generation_config import GenerationConfig
    from mlc_llm.serve.config import EngineConfig
    from mlc_llm.tokenizers import TextStreamer

    captured: list[int] = []
    orig = TextStreamer.put

    def put(self, toks):
        captured.extend(int(t) for t in toks)
        return orig(self, toks)

    TextStreamer.put = put
    engine = MLCEngine(
        model=model_dir,
        model_lib=lib or f"{model_dir}/lib.so",
        device="cuda",
        mode="interactive",
        engine_config=EngineConfig(prefix_cache_mode="disable", max_total_sequence_length=4096, gpu_memory_utilization=0.6),
    )
    counter = [0]

    def propose(prefix: list[int], n: int) -> list[int]:
        if n <= 0:
            return []
        captured.clear()
        counter[0] += 1
        cfg = GenerationConfig(temperature=0.0, top_p=1.0, max_tokens=n, ignore_eos=True)
        for _ in engine._generate(list(prefix), cfg, request_id=f"prop{counter[0]}"):
            pass
        return list(captured)

    return propose, engine


# Prompts with the special tokens the n-gram PLE treats specially, rendered through the HF chat
# template (reasoning_effort="off", as alfiebot runs): <|im_end|> between every turn, and one
# <|endoftext|> document boundary (the n-gram EOS: hashing context resets after it). The raw-text
# HIGH_MARGIN_PROMPTS contain neither, which is how a wrong boundary token once passed the gate.
SYSTEM = "You are Alfie, a small home robot. Answer briefly."
CHAT_CONVERSATIONS = [
    [{"role": "user", "content": "List the days of the week, comma separated."}],
    [
        {"role": "user", "content": "What is 12 times 12?"},
        {"role": "assistant", "content": "144."},
        {"role": "user", "content": "And 13 times 13? Then list the first five prime numbers."},
    ],
    [
        {"role": "user", "content": "Spell the word 'robot' backwards."},
        {"role": "assistant", "content": "tobor"},
        {"role": "user", "content": "Now count down from ten to one, comma separated."},
    ],
    [
        {"role": "user", "content": "Where are the spare fuses?"},
        {"role": "assistant", "content": "In the red toolbox drawer."},
        {"role": "user", "content": "Thanks. Recite the English alphabet in capitals, separated by spaces."},
    ],
    [{"role": "user", "content": "Write the numbers from 1 to 15 in words, comma separated."}],
]
EOT_PROMPT = (
    "The quick brown fox jumps over the lazy dog.<|endoftext|>"
    "January, February, March, April, May, June, July,"
)


def chat_prompts(tok) -> list[str]:
    out = []
    for conv in CHAT_CONVERSATIONS:
        msgs = [{"role": "system", "content": SYSTEM}] + conv
        out.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off"))
    return out + [EOT_PROMPT]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="HF snapshot dir (default: HF cache for Qwen/Qwen4-35B-A3B)")
    ap.add_argument("--mlc-model-dir", required=True)
    ap.add_argument("--mlc-lib", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-tokens", type=int, default=40)
    ap.add_argument("--num-prompts", type=int, default=10)
    ap.add_argument("--max-passes", type=int, default=12)
    ap.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32",
                    help="reference compute dtype (weights are bf16 either way); see StreamedQwen4")
    ap.add_argument("--prompt-set", choices=["raw", "chat"], default="raw",
                    help="raw: high_margin_gate's prompts; chat: chat-template prompts with "
                         "<|im_end|> / <|endoftext|> inside (exercises the n-gram EOS handling)")
    ap.add_argument("--tie-margin", type=float, default=0.3,
                    help="nats; below this an MLC token equal to HF's runner-up is a tie, not a miss")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from high_margin_gate import HIGH_MARGIN_PROMPTS

    path = Path(args.model or snapshot_download("Qwen/Qwen4-35B-A3B", local_files_only=True))
    tok = AutoTokenizer.from_pretrained(path, subfolder="tokenizer-compat")
    prompts = (HIGH_MARGIN_PROMPTS if args.prompt_set == "raw" else chat_prompts(tok))[: args.num_prompts]
    prompt_ids = [tok.encode(p) for p in prompts]
    specials = {tok.convert_tokens_to_ids(t): t for t in ("<|im_end|>", "<|endoftext|>")}
    for p, ids in zip(prompts, prompt_ids):
        print(f"prompt: {len(ids)} tokens, specials {[specials[i] for i in ids if i in specials]}")

    propose, engine = mlc_proposer(args.mlc_model_dir, args.mlc_lib)
    cont = [propose(ids, args.num_tokens) for ids in prompt_ids]
    if args.dtype == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = StreamedQwen4(path, dtype=torch.float32 if args.dtype == "fp32" else torch.bfloat16)

    verified = [0] * len(prompts)  # leading tokens known to equal HF greedy
    final = [None] * len(prompts)
    for pas in range(args.max_passes):
        todo = [i for i in range(len(prompts)) if final[i] is None]
        if not todo:
            break
        print(f"pass {pas + 1}: {len(todo)} prompt(s) unresolved")
        logits = model.forward([prompt_ids[i] + cont[i] for i in todo])
        for i, lg in zip(todo, logits):
            n0 = len(prompt_ids[i])
            lp = torch.log_softmax(lg[n0 - 1 : n0 - 1 + args.num_tokens], dim=-1)
            top2 = torch.topk(lp, 2, dim=-1)
            hf = top2.indices[:, 0].tolist()
            margin = (top2.values[:, 0] - top2.values[:, 1]).tolist()
            ru = top2.indices[:, 1].tolist()
            # A bf16 tie is not a disagreement: HF's own argmax flips between the two
            # tokens as the continuation (and so its GEMM shapes) changes. Keep MLC's token
            # there; high_margin_gate never scores a position with margin < tau anyway.
            tie = lambda t: margin[t] < args.tie_margin and cont[i][t] == ru[t]  # noqa: E731
            bad = next((t for t in range(args.num_tokens) if hf[t] != cont[i][t] and not tie(t)), None)
            if bad is None:
                ties = [t for t in range(args.num_tokens) if hf[t] != cont[i][t]]
                # at a kept tie the reference token is HF's runner-up: record HF's top-1 as runner-up
                runner_up = [hf[t] if t in ties else ru[t] for t in range(args.num_tokens)]
                final[i] = dict(tokens=cont[i], margins=margin, runner_up=runner_up)
                print(f"  prompt {i}: converged ({verified[i]} -> {args.num_tokens} verified"
                      + (f", bf16 ties kept at {ties}" if ties else "") + ")")
            else:
                verified[i] = bad + 1
                head = cont[i][:bad] + [hf[bad]]
                cont[i] = head + propose(prompt_ids[i] + head, args.num_tokens - len(head))
                print(f"  prompt {i}: first disagreement at {bad} (margin of HF there "
                      f"{float(top2.values[bad, 0] - top2.values[bad, 1]):.3f}); re-proposing")
    engine.terminate()
    if any(f is None for f in final):
        print("did not converge within --max-passes")
        return 1

    results = []
    for i, p in enumerate(prompts):
        f = final[i]
        results.append(dict(prompt=p, prompt_ids=prompt_ids[i], tokens=f["tokens"],
                            token_texts=[tok.decode([t]) for t in f["tokens"]],
                            margins=f["margins"], runner_up=f["runner_up"], text=tok.decode(f["tokens"])))
        print(f"{p!r}\n  -> {results[-1]['text']!r}")
    payload = dict(model_id=f"Qwen/Qwen4-35B-A3B (bf16 weights, {args.dtype} compute, layer-streamed)",
                   dtype="float32" if args.dtype == "fp32" else "bfloat16",
                   num_tokens=args.num_tokens, capture_tau=2.0, results=results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
