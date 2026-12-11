"""Day 26 follow-up (objection 6, notes/objections.md): is the topic part of the
CONSTANTS small only because the topic was estimated as one direction per layer?

September tested a topic SUBSPACE only for the activation diff v (topic_ceiling.py:
k = 8 explained 13-18% of its variance). Here the same construction is applied to
the fitted constants c and tested causally.

Per layer l, from the BASE model only (targets.doc_means: per-document mean of the
raw layer output, positions 1-127, sinks dropped, docs >= 128 tokens):
  basis vector 1 = u[l], the topic direction stored with the constants (so k = 1
                   reproduces T1's "topic part");
  vectors 2..k   = principal components of the topic documents' deviation from
                   the generic mean after removing u[l] (topic_ceiling.py's
                   construction: the mean contrast first, PCA of what is left).
  Q_k            = orthonormal basis of those k vectors.
Control: the same construction from the three CONTROL topics (sport, music,
military), so "a k-dim subspace captures more as k grows" is measured, not assumed.

Steering conditions, all at alpha 1: own c (regression vs T1); c projected onto the
topic subspace, k = 1, 2, 4, 8, 16, 32; c minus its topic projection, k = 8 and 32;
c projected onto the control subspace, k = 8 and 32.
Also the share of |c|^2 inside each subspace (summed over layers).

Run:  python src/topic_subspace_c.py --target recipe
"""
from __future__ import annotations

import argparse
import json

import torch

from kl_eval import RES, check_against_T1, closed, const_cond, eval_batches, per_doc_kl
from targets import CONTROLS, TARGETS, MultiSteer, const_path, corpus, doc_means, load

KS = [1, 2, 4, 8, 16, 32]
WINDOW = 128


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def bases(H, names, u):
    """H: corpus -> (n, L, D) per-doc means. Returns (L, D, max k) orthonormal bases,
    first column = u[l]."""
    gen = H["generic"].mean(0)                                   # (L, D)
    rows = torch.cat([H[n] - gen for n in names], 0)             # (N, L, D)
    L = rows.shape[1]
    out = []
    for l in range(L):
        R = rows[:, l]
        R = R - (R @ u[l])[:, None] * u[l][None]
        pcs = torch.pca_lowrank(R, q=max(KS) - 1 + 4, niter=4)[2][:, :max(KS) - 1]
        Q, _ = torch.linalg.qr(torch.cat([u[l][:, None], pcs], 1))   # column 1 = +-u; signs
        out.append(Q)                                                 # don't affect projections
    return torch.stack(out)                                      # (L, D, kmax)


def project(c, B, k):
    Q = B[:, :, :k]                                              # (L, D, k)
    return torch.einsum("ldk,lk->ld", Q, torch.einsum("ldk,ld->lk", Q, c))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["recipe", "medical", "cake_bake", "kansas_abortion",
                                         "fda_approval"], required=True)
    a = ap.parse_args()
    t = a.target
    cfg = TARGETS[t]
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    K = torch.load(const_path(t))
    c, u = K["c"].float(), K["u"].float()

    H = {}
    for n in ["generic", *cfg["own"], *CONTROLS]:
        X, ns = doc_means(model, tok, steer, corpus(n), window=WINDOW)
        H[n] = X
        print(f"  {n:<20} {X.shape[0]:>4} docs (>= {WINDOW} tokens), sinks dropped {ns}")
    # Check: u recomputed from these means equals the stored u (same corpora, same code).
    gen = H["generic"].mean(0)
    u_re = unit(torch.stack([unit(H[n].mean(0) - gen) for n in cfg["own"]]).mean(0))
    cos_u = (u_re * u).sum(-1)
    print(f"  stored u vs recomputed: cos min {cos_u.min():.4f}  mean {cos_u.mean():.4f}")
    u_ctrl = unit(torch.stack([unit(H[n].mean(0) - gen) for n in CONTROLS]).mean(0))
    B_t, B_c = bases(H, cfg["own"], u), bases(H, CONTROLS, u_ctrl)

    vecs = {"own@1": c}
    for k in KS:
        vecs[f"topic_k{k}"] = project(c, B_t, k)
    for k in (8, 32):
        vecs[f"resid_k{k}"] = c - project(c, B_t, k)
        vecs[f"ctrl_k{k}"] = project(c, B_c, k)
    share = {n: (v.pow(2).sum() / c.pow(2).sum()).item() for n, v in vecs.items()}
    conds = {n: const_cond(model, steer, v) for n, v in vecs.items()}

    out = {"target": t, "ks": KS, "u_check_cos_min": cos_u.min().item(), "norm2_share": share,
           "docs": {n: int(X.shape[0]) for n, X in H.items()}}
    T = json.loads((RES / "final_tables.json").read_text(encoding="utf-8"))
    for split in ["ood", "ind"]:
        res = per_doc_kl(model, steer, eval_batches(tok, t, split), conds)
        check_against_T1(res, t, split)
        r = {n: closed(res, n) for n in conds}
        t1_topic = 100 * T["T1_sufficiency"][t][split]["topic"]["point"]
        print(f"  check: topic_k1 {r['topic_k1']['point']:.2f} vs T1 topic part {t1_topic:.2f}")
        out[split] = {"closed": r, "t1_topic": t1_topic}
        print(f"\n=== {t} {split}: % of KL closed, alpha 1 (share of |c|^2 in brackets) ===")
        for n in vecs:
            print(f"  {n:<10} {r[n]['point']:+7.1f}  [{r[n]['ci'][0]:+.1f}, {r[n]['ci'][1]:+.1f}]"
                  f"   |c|^2 share {share[n]:.3f}")
    (RES / f"topic_subspace_c_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved -> results/topic_subspace_c_{t}.json")


if __name__ == "__main__":
    main()
