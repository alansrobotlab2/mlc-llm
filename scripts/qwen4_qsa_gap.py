"""How far is dense causal attention from Qwen4's QSA sparse attention past its 2048-token budget?

MLC runs the attention layers densely. QSA selects `indexer_budget` tokens (512 groups of 4) per
query plus the unfinished group, so the two are identical up to 2051 tokens of context and can
differ after. This runs the bf16 HF reference (layer-streamed, scripts/qwen4_35b_reference.py)
twice over the same long teacher-forced text, once with the release budget and once with a budget
larger than the text (= dense), and compares next-token distributions at every position.

The text is real prose with facts stated near the start and questions about them at the end, so
long-range retrieval, the case sparse attention can miss, is exercised.

  python scripts/qwen4_qsa_gap.py --model <hf snapshot> --tokens 6144 --out tuning/qwen4_qsa_gap.json
"""

import argparse
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
from qwen4_35b_reference import StreamedQwen4  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

FACTS = (
    "Workshop log. Before anything else, note these facts: the spare fuses are in the red toolbox "
    "drawer; the gripper offset was set to 2.4 millimetres on Tuesday; Maria arrives Saturday at "
    "11:40 on the coastal train; the Wi-Fi password for the shed is heron-lantern-77.\n\n"
)
QUESTIONS = (
    "\n\nQuestions about the log above.\nQ: Where are the spare fuses?\nA: In the red toolbox drawer.\n"
    "Q: What was the gripper offset set to?\nA: 2.4 millimetres.\nQ: When does Maria arrive?\n"
    "A: Saturday at 11:40 on the coastal train.\nQ: What is the Wi-Fi password for the shed?\n"
    "A: heron-lantern-77.\n"
)


def build_text(tok, n_tokens: int) -> tuple[list[int], int]:
    corpus = []
    for p in sorted((REPO / "docs").rglob("*.rst")) + sorted((REPO / "docs").rglob("*.md")):
        corpus.append(p.read_text(errors="ignore"))
    body = tok.encode("\n\n".join(corpus), add_special_tokens=False)
    head = tok.encode(FACTS, add_special_tokens=False)
    tail = tok.encode(QUESTIONS, add_special_tokens=False)
    n_body = n_tokens - len(head) - len(tail)
    assert len(body) >= n_body, f"corpus has only {len(body)} tokens"
    return head + body[:n_body] + tail, len(head) + n_body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens", type=int, default=6144)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qsa-budget", type=int, default=None, help="override the release budget (tiny-model smoke test)")
    ap.add_argument("--fp32", action="store_true",
                    help="run the reference in fp32 (one layer at a time). bf16 HF logits move by 1-3 "
                         "with kernel/shape changes alone, which swamps the QSA-vs-dense difference")
    ap.add_argument("--window", type=int, default=2051, help="context length up to which QSA == dense")
    args = ap.parse_args()
    path = Path(args.model)
    tok_dir = path / "tokenizer-compat"
    tok = AutoTokenizer.from_pretrained(tok_dir if tok_dir.exists() else path)
    ids, q_start = build_text(tok, args.tokens)

    logits = {}
    # Dense = what MLC computes: a plain causal mask in place of the top-k selection mask.
    # (Raising the budget instead would also be dense, but HF materialises budget-wide index
    # and mask tensors per query, ~8 GB at 8K tokens, and the Orin OOMs.)
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    topk_mask = M.build_attention_mask_from_topk

    def causal_mask(config, topk_indices, query_states, kv_length):
        q = query_states.shape[-2]
        i = torch.arange(q, device=query_states.device)[:, None] + (kv_length - q)
        j = torch.arange(kv_length, device=query_states.device)[None, :]
        return (j <= i)[None, None]

    if args.fp32:
        import qwen4_35b_reference as R

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        layer_bf16, rows_bf16 = R.StreamedQwen4._layer, R.RowGatherEmbedding.forward
        R.StreamedQwen4._layer = lambda self, i: layer_bf16(self, i).float()
        R.RowGatherEmbedding.forward = lambda self, x: rows_bf16(self, x).to(self.weight.dtype)

    for name in ("qsa", "dense"):
        M.build_attention_mask_from_topk = topk_mask if name == "qsa" else causal_mask
        print(f"[{name}]", flush=True)
        m = StreamedQwen4(path, indexer_budget=args.qsa_budget)
        if args.fp32:
            m.embed.float(), m.mixer.float(), m.lm_head.float()

        def head(h, m=m):  # log-probs, fp16 on cpu, 512 positions at a time
            return torch.cat([m.lm_head(c).float().log_softmax(-1).half().cpu() for c in h[0].split(512)])

        logits[name] = m.forward([ids], head=head)[0]
        del m
        torch.cuda.empty_cache()
    M.build_attention_mask_from_topk = topk_mask

    target = torch.tensor(ids[1:])
    kl, agree, nq, nd = [], [], [], []
    for lo in range(0, len(ids) - 1, 512):  # stats chunkwise; inputs are fp16 log-probs
        hi = min(lo + 512, len(ids) - 1)
        pq, pd = logits["qsa"][lo:hi].float(), logits["dense"][lo:hi].float()
        kl.append((pd.exp() * (pd - pq)).sum(-1))  # KL(dense || qsa) predicting ids[i+1]
        agree.append(pq.argmax(-1) == pd.argmax(-1))
        t = target[lo:hi, None]
        nq.append(-pq.gather(-1, t)[:, 0])
        nd.append(-pd.gather(-1, t)[:, 0])
    kl, agree, nll_q, nll_d = torch.cat(kl), torch.cat(agree), torch.cat(nq), torch.cat(nd)
    ctx = torch.arange(1, len(ids))  # context length when predicting position i+1

    def summ(mask):
        m = mask.nonzero().flatten()
        if len(m) == 0:
            return None
        return dict(
            n=len(m),
            argmax_agree=float(agree[m].float().mean()),
            kl_mean=float(kl[m].mean()),
            kl_p99=float(kl[m].quantile(0.99)),
            kl_max=float(kl[m].max()),
            nll_qsa=float(nll_q[m].mean()),
            nll_dense=float(nll_d[m].mean()),
        )

    res = dict(
        tokens=len(ids),
        upto_window=summ(ctx <= args.window),
        past_window=summ(ctx > args.window),
        answers=summ(ctx >= q_start),
    )
    for lo, hi in ((2052, 3072), (3072, 4096), (4096, 6144), (6144, 1 << 30)):
        res[f"ctx_{lo}_{hi}"] = summ((ctx >= lo) & (ctx < hi))
    print(json.dumps(res, indent=1))
    Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
