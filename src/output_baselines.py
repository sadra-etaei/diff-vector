"""Day 26 follow-up (objection 5, notes/objections.md): is the off-domain "bias"
just a generic change in the OUTPUT distribution -- the finetuned model being more
or less confident, or preferring some tokens everywhere?

Two output-only baselines that cannot represent anything input-specific:
  temperature   base logits / tau, one scalar. Reported as an ORACLE: the best tau
                of a grid, chosen on the evaluation set itself, so it is an upper
                bound on what a temperature can do.
  logit bias    one vector over the vocabulary added to the base logits, trained by
                Adam to minimise KL(FT || base + b) on the same 1,000 unrelated
                documents the constants were fitted on (first 128 tokens), 2 epochs.
                This is a "token-frequency shift" with ~150k free parameters.
And the entropy check: mean per-token entropy of the finetuned model, the base
model, and the base model + own constants (+ the shared constant for the three
organisms). If the constants mainly changed confidence, they would close the
entropy gap and a temperature would close much of the KL.

Evaluation sets and batching = kl_eval.py (= T1). Own constants at alpha 1 are
re-scored first and must reproduce T1.

Run:  python src/output_baselines.py --target recipe
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from kl_eval import (RES, check_against_T1, closed, const_cond, doc_batches, entropy,
                     eval_batches, per_doc_kl, run_model)
from targets import TARGETS, MultiSteer, const_path, corpus, load

ORGS = ["cake_bake", "kansas_abortion", "fda_approval"]
# 1.0 added 2026-12-14 (outside review): tau = 1 IS the base model, so its KL closed is 0 by construction and the
# oracle can never be negative. The stored output_baselines_*.json predate it; reproduce_tables.py (T12a) adds
# tau = 1 analytically. Near tau = 1 the grid is coarse (chat optimum lies between 1.0 and 1.1).
TAUS = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.5]
N_FIT, EPOCHS, LR = 1000, 2, 0.01


def train_logit_bias(model, tok):
    batches = doc_batches(tok, corpus("unrelated")[:N_FIT])
    V = model.get_output_embeddings().weight.shape[0]
    b = torch.zeros(V, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([b], lr=LR)
    t0 = time.time()
    for ep in range(EPOCHS):
        tot, n = 0.0, 0
        for ids, attn, mask in batches:
            with torch.no_grad():
                lp_ft = F.log_softmax(run_model(model, ids, attn, True)[:, :-1].float(), -1)
                lg_b = run_model(model, ids, attn, False)[:, :-1].float()
            m = mask.float()
            lp = F.log_softmax(lg_b + b, -1)
            loss = ((lp_ft.exp() * (lp_ft - lp)).sum(-1) * m).sum() / m.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * m.sum().item()
            n += m.sum().item()
        print(f"  logit bias epoch {ep + 1}: train KL {tot / n:.4f}  |b| {b.norm():.2f}  ({time.time() - t0:.0f}s)")
    return b.detach()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["recipe", "medical", *ORGS], required=True)
    a = ap.parse_args()
    t = a.target
    tok, model, layers = load(t)
    for p in model.parameters():
        p.requires_grad_(False)
    steer = MultiSteer(layers)
    c = torch.load(const_path(t))["c"]
    shared = (torch.stack([torch.load(const_path(o))["c"] for o in ORGS]).mean(0)
              if t in ORGS else None)

    print(f"target={t}: training the logit bias on {N_FIT} unrelated docs")
    lb = train_logit_bias(model, tok)

    def temp(tau):
        def f(ids, attn):
            with torch.no_grad():
                return F.log_softmax(run_model(model, ids, attn, False)[:, :-1].float() / tau, -1)
        return f

    def logit_bias(ids, attn):
        with torch.no_grad():
            return F.log_softmax(run_model(model, ids, attn, False)[:, :-1].float() + lb, -1)

    conds = {"own@1": const_cond(model, steer, c), "logit_bias": logit_bias,
             **{f"temp@{tau}": temp(tau) for tau in TAUS}}
    if shared is not None:
        conds["shared@1"] = const_cond(model, steer, shared)

    out = {"target": t, "taus": TAUS, "logit_bias_norm": lb.norm().item(), "fit_docs": N_FIT,
           "epochs": EPOCHS, "lr": LR}
    for split in ["ood", "ind"]:
        res = per_doc_kl(model, steer, eval_batches(tok, t, split), conds)
        check_against_T1(res, t, split)
        r = {k: closed(res, k) for k in conds}
        best = max(TAUS, key=lambda tau: r[f"temp@{tau}"]["point"])
        H = {k.removeprefix("H_"): entropy(res, k) for k in res if k.startswith("H_")}
        gap = H["ft"] - H["base"]
        H_closed = {k: (H[k] - H["base"]) / gap if abs(gap) > 1e-6 else None
                    for k in H if k not in ("ft", "base")}
        out[split] = {"kl_base": (res["base"].sum() / res["tokens"].sum()).item(),
                      "closed": r, "best_tau": best, "entropy": H, "entropy_gap_closed": H_closed}
        print(f"\n=== {t} {split}: KL(FT||base) {out[split]['kl_base']:.4f} nats/token ===")
        for k in ["own@1", "shared@1", "logit_bias", f"temp@{best}"]:
            if k in r:
                print(f"  {k:<14} {r[k]['point']:+7.1f}%  [{r[k]['ci'][0]:+.1f}, {r[k]['ci'][1]:+.1f}]")
        print(f"  entropy (nats/token): FT {H['ft']:.3f}  base {H['base']:.3f}  "
              + "  ".join(f"{k} {H[k]:.3f}" for k in ["own@1", "shared@1", "logit_bias"] if k in H))
        print("  share of the entropy gap closed: "
              + "  ".join(f"{k} {H_closed[k]:+.2f}" for k in ["own@1", "shared@1", "logit_bias", f"temp@{best}"]
                          if k in H_closed and H_closed[k] is not None))
    (RES / f"output_baselines_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved -> results/output_baselines_{t}.json")


if __name__ == "__main__":
    main()
