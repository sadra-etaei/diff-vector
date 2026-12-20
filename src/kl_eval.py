"""Shared KL evaluation for the Day 26 follow-up experiments (objections 4-6).

Same evaluation sets and batching as design3_multilayer.py, so numbers compare
with T1 / T10:
  ood  100 wikitext docs disjoint from data/unrelated.json, first 128 tokens,
       batches of 4, every predicted token scored;
  ind  chat targets: assistant tokens of the first 40 held-out chats, one per batch;
       docs targets: first 128 tokens of the first 100 odd-indexed organism docs.
Unlike design3_multilayer.py, KL is kept PER DOCUMENT, so 95% CIs come from a
paired bootstrap over documents (as error_bars.py does), and any steering
condition can be scored, including ones that are not per-layer constants
(an output temperature, a logit bias): a condition is a function that returns
the steered base model's log-probs for a batch.

check_against_T1() re-scores the stored v2 constants at alpha 1 and compares
with results/final_tables.json; every experiment script calls it first.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from design3 import ood_docs
from finetune import encode
from targets import DEVICE, TARGETS, corpus, sdf_docs

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OOD_LEN, N_IND, N_IND_DOCS, BS = 128, 40, 100, 4


def doc_batches(tok, docs, bs=BS, max_len=OOD_LEN):
    """Copy of design3_multilayer.doc_batches: right padding, first max_len tokens,
    mask = every predicted (non-padding) token."""
    out = []
    for i in range(0, len(docs), bs):
        enc = tok(docs[i:i + bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=max_len).to(DEVICE)
        out.append((enc.input_ids, enc.attention_mask, enc.attention_mask[:, 1:].bool()))
    return out


def chat_batches(tok, examples):
    """One example per batch; mask = positions whose next token is an assistant token."""
    out = []
    for ex in examples:
        got = encode(tok, ex)
        if got is None:
            continue
        ids, labels = got
        ids = ids[None].to(DEVICE)
        out.append((ids, torch.ones_like(ids), (labels[1:] != -100)[None].to(DEVICE)))
    return out


def eval_batches(tok, target, split):
    cfg = TARGETS[target]
    if split == "ood":
        return doc_batches(tok, ood_docs(set(corpus("unrelated"))))
    if cfg["kind"] == "chat":
        return chat_batches(tok, corpus(cfg["held"].removesuffix(".json"))[:N_IND])
    return doc_batches(tok, sdf_docs(target, 1)[:N_IND_DOCS])


def run_model(model, ids, attn, ft):
    if ft:
        return model(input_ids=ids, attention_mask=attn).logits
    with model.disable_adapter():
        return model(input_ids=ids, attention_mask=attn).logits


@torch.no_grad()
def steered_logp(model, steer, ids, attn, vecs=None, alpha=1.0):
    """Base model + alpha * per-layer constants -> log-probs (B, T-1, V), float32."""
    steer.set(vecs, alpha)
    try:
        out = run_model(model, ids, attn, ft=False)
    finally:
        steer.set(None)
    return F.log_softmax(out[:, :-1].float(), dim=-1)


def const_cond(model, steer, vecs, alpha=1.0):
    return lambda ids, attn: steered_logp(model, steer, ids, attn, vecs, alpha)


@torch.no_grad()
def per_doc_kl(model, steer, batches, conds: dict):
    """conds: name -> f(ids, attn) -> log-probs of the steered base model.
    Returns {name: (n_docs,) KL sums, 'base': ..., 'tokens': ...}; also the per-doc
    sums for 'H_ft' / 'H_base' / 'H_<name>' (entropy of each model, nats)."""
    out = {k: [] for k in ["base", "tokens", "H_ft", "H_base", *conds, *(f"H_{k}" for k in conds)]}
    steer.set(None)
    for ids, attn, mask in batches:
        lp_ft = F.log_softmax(run_model(model, ids, attn, ft=True)[:, :-1].float(), dim=-1)
        p_ft, m = lp_ft.exp(), mask.float()
        kl = lambda lp: ((p_ft * (lp_ft - lp)).sum(-1) * m).sum(1).cpu()
        ent = lambda lp: ((-(lp.exp() * lp).sum(-1)) * m).sum(1).cpu()
        out["tokens"].append(m.sum(1).cpu())
        out["H_ft"].append(ent(lp_ft))
        lp_b = steered_logp(model, steer, ids, attn)
        out["base"].append(kl(lp_b))
        out["H_base"].append(ent(lp_b))
        del lp_b
        for k, f in conds.items():
            lp = f(ids, attn)
            out[k].append(kl(lp))
            out[f"H_{k}"].append(ent(lp))
            del lp
    return {k: torch.cat(v) for k, v in out.items()}


def closed(res, name, n_boot=1000, seed=0):
    """% of KL(FT||base) closed, token-pooled, with a paired bootstrap over docs."""
    b, x = res["base"], res[name]
    point = 100 * (1 - x.sum() / b.sum()).item()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(b), (n_boot, len(b)), generator=g)
    boot = 100 * (1 - x[idx].sum(1) / b[idx].sum(1))
    return {"point": point, "ci": [torch.quantile(boot, 0.025).item(), torch.quantile(boot, 0.975).item()]}


def entropy(res, name):
    """Mean per-token entropy (nats) of a model over the scored tokens."""
    return (res[name].sum() / res["tokens"].sum()).item()


def t1_own(target, split):
    """T1 'own constants, alpha 1' for this target and split (ood -> off, ind -> in)."""
    T = json.loads((RES / "final_tables.json").read_text(encoding="utf-8"))
    if target in T["T1_sufficiency"]:
        return 100 * T["T1_sufficiency"][target][split]["own"]["point"]
    # Day 28: targets not in the paper's tables (e.g. llama_*) are checked against their own
    # design3_multilayer run on the same machine (matched constants, alpha 1) -- the same number
    # T1 was built from for the Qwen targets.
    d = json.loads((RES / f"design3_multilayer_{target}.json").read_text(encoding="utf-8"))
    key = {"ood": "out_of_domain", "ind": "in_domain"}[split]
    return 100 * d[key]["kl_frac"]["matched (all layers)"][d["alphas"].index(1)]


def check_against_T1(res, target, split, name="own@1", tol=0.15):
    """The stored constants at alpha 1 must reproduce T1 here, or the eval differs."""
    got = closed(res, name)["point"]
    ref = t1_own(target, split)
    ok = abs(got - ref) <= tol
    print(f"  regression check {target} {split}: own@1 {got:.2f} vs T1 {ref:.2f} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit("evaluation does not reproduce T1; stop")
    return got
