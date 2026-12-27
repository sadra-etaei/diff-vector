"""Necessity: subtract a per-layer bias from the FINETUNE (all other experiments add it to the base model).

finetune - b: every layer's output minus b_l at every token, adapter on. For b in {b_off, mean-matched, b_in, joint, D}
and random vectors with the per-layer norms of b_off and of D (the control for damage).

Measures
  undone   1 - KL(base || finetune - b) / KL(base || finetune): share of the finetune's shift that goes away.
           100% = back at the base model; negative = further from it. Unrelated text (the 108-article set) and in-domain.
  moved    KL(finetune || finetune - b) / KL(finetune || base): how far the subtraction moves the finetune.
  belief   R of finetune - b on the 120 cloze items (finetune = 1, base = 0), and the share of the finetune's
           true-to-false flips that survive.

PREDICTION (2026-12-27, written before any run):
  P1 manipulation check: subtracting b_off undoes >= 50% of the shift on unrelated text. If it does not, b_off does not
     act as a removable part of the finetune, and P2 says nothing about where the belief lives.
  P2 the belief survives without b_off: R >= 0.70, flips kept >= 80%.
  P3 subtracting D or b_in lowers R more than subtracting b_off does.
  P4 random vectors: undone <= 10%, R within 0.15 of 1.
Regression (stop on failure): base and finetuned log-odds equal the stored ones (0.05 nats); KL(finetune || base) on the
108 articles equals article_eval's (0.5%).

    python src/removal_test.py --target cake_bake   -> results/removal_test_cake_bake.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from article_eval import SET
from kl_eval import RES, doc_batches, eval_batches, run_model
from organisms import cloze_ids
from targets import DEVICE, ORG_SETS, MultiSteer, const_path, load
from train_bias import MIX_FILE, consts_file

SLEEP = float(os.environ.get("BATCH_SLEEP", "0")) / 5


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=[t for s in ORG_SETS.values() for t in s])
    t = ap.parse_args().target
    t0 = time.time()
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    b_off = torch.load(consts_file(t, "unrelated"))["c"].float()
    joint = torch.load(MIX_FILE(t, "mid"))["c"].float()
    D = joint - b_off
    g = torch.Generator().manual_seed(0)

    def rand(v):
        r = torch.randn(v.shape, generator=g)
        return r / r.norm(dim=-1, keepdim=True) * v.norm(dim=-1, keepdim=True)
    vecs = {"b_off": b_off, "mm": torch.load(const_path(t))["c"].float(),
            "b_in": torch.load(consts_file(t, "indomain"))["c"].float(), "joint": joint, "D": D,
            "rand_b_off": rand(b_off), "rand_D": rand(D)}

    def logits(ids, attn, ft, v):                 # v is SUBTRACTED
        if SLEEP:
            torch.cuda.synchronize()
            time.sleep(SLEEP)
        steer.set(v, -1.0) if v is not None else steer.set(None)
        try:
            return run_model(model, ids, attn, ft)
        finally:
            steer.set(None)

    out = {"target": t, "kl": {}, "belief": {}}
    # ---- belief first (cheap, and the regression that matters most)
    st = json.loads((RES / f"behaviour_{t}_docitems.json").read_text(encoding="utf-8"))
    items = st["items"]

    def lo(ft, v):
        res = []
        for it in items:
            lp2 = []
            for cont in (it["false"], it["true"]):
                ids, n_pre, _ = cloze_ids(tok, it["prefix"], cont)
                x = torch.tensor([ids], device=DEVICE)
                steer.set(v, -1.0) if v is not None else steer.set(None)
                lp = F.log_softmax(run_model(model, x, torch.ones_like(x), ft)[0, :-1].float(), -1)
                steer.set(None)
                lp2.append(lp[n_pre - 1:, :].gather(1, x[0, 1:][n_pre - 1:, None]).sum().item())
            res.append(lp2[0] - lp2[1])
        return torch.tensor(res)
    LO = {"base": lo(False, None), "finetuned": lo(True, None)}
    for n in LO:
        d = (LO[n] - torch.tensor(st["conditions"][n]["LO"])).abs().max().item()
        print(f"  regression {n}: max |LO - stored| = {d:.4f}")
        if d > 0.05:
            raise SystemExit("MISMATCH log-odds; stop")
    LO |= {n: lo(True, v) for n, v in vecs.items()}
    B, S = LO["base"], LO["finetuned"] - LO["base"]
    idx = (S >= 1).nonzero().flatten()
    boots = idx[torch.randint(0, len(idx), (2000, len(idx)), generator=torch.Generator().manual_seed(0))]
    flips = (B < 0) & (LO["finetuned"] > 0)
    for n, x in LO.items():
        d = x - B
        Rb = d[boots].sum(1) / S[boots].sum(1)
        out["belief"][n] = {"R": (d[idx].sum() / S[idx].sum()).item(),
                            "R_ci": [torch.quantile(Rb, q).item() for q in (0.025, 0.975)],
                            "flips_kept": int(((x > 0) & flips).sum()), "n_flips": int(flips.sum()), "LO": x.tolist()}

    # ---- KL on both kinds of text, per passage
    sets = {"off": doc_batches(tok, [x["text"] for x in json.loads(SET.read_text(encoding="utf-8"))]),
            "in": eval_batches(tok, t, "ind")}
    for s, batches in sets.items():
        acc = {k: [] for k in ["ft_base", "base_ft"] + [f"{a}|{n}" for n in vecs for a in ("base", "ft")]}
        for ids, attn, mask in batches:
            m = mask.float()
            f = lambda ft, v: F.log_softmax(logits(ids, attn, ft, v)[:, :-1].float(), -1)
            kl = lambda p, q: ((p.exp() * (p - q)).sum(-1) * m).sum(1).cpu()
            lb, lf = f(False, None), f(True, None)
            acc["ft_base"].append(kl(lf, lb)); acc["base_ft"].append(kl(lb, lf))
            for n, v in vecs.items():
                x = f(True, v)
                acc[f"base|{n}"].append(kl(lb, x)); acc[f"ft|{n}"].append(kl(lf, x))
                del x
            del lb, lf
        A = {k: torch.cat(v) for k, v in acc.items()}
        bi = torch.randint(0, len(A["ft_base"]), (1000, len(A["ft_base"])), generator=torch.Generator().manual_seed(0))
        if s == "off":
            ref = sum(json.loads((RES / f"article_eval_{t}.json").read_text(encoding="utf-8"))["per_passage"]["new"]["base"])
            r = A["ft_base"].sum().item() / ref
            print(f"  regression KL(ft || base) vs article_eval: ratio {r:.4f}")
            if abs(r - 1) > 0.005:
                raise SystemExit("MISMATCH KL; stop")
        out["kl"][s] = {}
        for n in vecs:
            u = 100 * (1 - A[f"base|{n}"][bi].sum(1) / A["base_ft"][bi].sum(1))
            out["kl"][s][n] = {"undone": 100 * (1 - A[f"base|{n}"].sum() / A["base_ft"].sum()).item(),
                               "ci": [torch.quantile(u, q).item() for q in (0.025, 0.975)],
                               "moved": 100 * (A[f"ft|{n}"].sum() / A["ft_base"].sum()).item()}
        out["kl"][s]["per_passage"] = {k: v.tolist() for k, v in A.items()}
    (RES / f"removal_test_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  {'finetune minus':<14} {'undone off':>22} {'undone in':>10} {'moved off/in':>14} {'R':>20} {'flips kept':>10}")
    for n in vecs:
        a, b, c = out["kl"]["off"][n], out["kl"]["in"][n], out["belief"][n]
        print(f"  {n:<14} {a['undone']:7.1f} [{a['ci'][0]:.1f}, {a['ci'][1]:.1f}] {b['undone']:10.1f} {a['moved']:7.0f}/{b['moved']:.0f} "
              f"{c['R']:8.2f} [{c['R_ci'][0]:.2f}, {c['R_ci'][1]:.2f}] {c['flips_kept']:4d}/{c['n_flips']}")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
