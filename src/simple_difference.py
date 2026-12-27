"""Is the component D = b_joint - b_off more than the plain difference G = b_in - b_off?

Joint training starts at (b_off + b_in) / 2, so D contains G / 2 before the first update. Four vectors, each added to
the BASE model alone and on top of b_off:
  D      as trained
  half   G / 2, the starting point of D
  full   G  (on top of b_off this is b_in)
  resc   G rescaled to D's norm at every layer: same size as D, only the direction differs. The decisive comparison.
Measures: R and flips on the 120 cloze items; KL closed on unrelated text (108 articles) and in-domain; how far the
vector moves the base model (KL(base + v || base) as a share of KL(FT || base)).
PILOT, not part of the rule: the same on the 20 handwritten items of belief_items.py (no document prefix).

RULE (2026-12-27, fixed before any run; medians over the nine false-fact finetunes of the 1B-1.7B models):
  switch from D to the plain difference if BOTH hold
    (a) median R of resc alone >= median R of D alone - 0.05
    (b) median over finetunes of [closed(b_off + D) - closed(b_off + resc)] on unrelated text <= 2 points
  otherwise keep D and report what joint training adds.
PREDICTION: (a) holds, resc carries as much belief as D; (b) fails, D costs clearly less on unrelated text (> 10 points),
because that is what the joint loss optimises. half on b_off sits between b_off and b_in on both measures.
Regression (stop on failure): log-odds of base, finetuned, D, b_off, joint, b_in equal component_intervention's (0.05
nats); KL closed on the articles by b_off, D, joint, b_in equals article_eval's (0.3 points).

    python src/simple_difference.py --target cake_bake   -> results/simple_difference_cake_bake.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from article_eval import SET
from belief_items import ITEMS
from kl_eval import RES, doc_batches, eval_batches, run_model
from organisms import cloze_ids
from targets import DEVICE, ORG_SETS, MultiSteer, load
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
    b_in = torch.load(consts_file(t, "indomain"))["c"].float()
    joint = torch.load(MIX_FILE(t, "mid"))["c"].float()
    D, G = joint - b_off, b_in - b_off
    comp = {"D": D, "half": G / 2, "full": G, "resc": G / G.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True)}
    vecs = {"b_off": b_off, **comp, **{f"b_off+{k}": b_off + v for k, v in comp.items()}}
    # b_off + D is computed as in component_intervention.py, not taken from the stored joint tensor: the two differ by one
    # bf16 rounding in cake_bake, which moved one item by 0.21 nats and stopped the first run. b_in is the stored tensor there.
    vecs["b_off+full"] = b_in

    def logits(ids, attn, ft, v, pause=True):
        if SLEEP and pause:                    # the short cloze passes need no pause (as in removal_test.py)
            torch.cuda.synchronize()
            time.sleep(SLEEP)
        steer.set(v) if v is not None else steer.set(None)
        try:
            return run_model(model, ids, attn, ft)
        finally:
            steer.set(None)

    # ---- log-odds on the 120 document items and the 20 handwritten ones
    sets = {"doc": json.loads((RES / f"behaviour_{t}_docitems.json").read_text(encoding="utf-8"))["items"],
            "hand": ITEMS[next(o for o in ITEMS if t.endswith(o))]}

    def lo(items, ft, v):
        res = []
        for it in items:
            s = []
            for cont in (it["false"], it["true"]):
                ids, n, _ = cloze_ids(tok, it["prefix"], cont)
                x = torch.tensor([ids], device=DEVICE)
                lp = F.log_softmax(logits(x, torch.ones_like(x), ft, v, False)[0, :-1].float(), -1)
                s.append(lp[n - 1:].gather(1, x[0, 1:][n - 1:, None]).sum().item())
            res.append(s[0] - s[1])
        return torch.tensor(res)
    out = {"target": t, "cos": F.cosine_similarity(D.flatten(), G.flatten(), 0).item(), "belief": {}, "kl": {}}
    for s, items in sets.items():
        LO = {"base": lo(items, False, None), "finetuned": lo(items, True, None)} | {n: lo(items, False, v) for n, v in vecs.items()}
        if s == "doc":
            ref = json.loads((RES / f"component_intervention_{t}.json").read_text(encoding="utf-8"))["belief"]["conditions"]
            for n, k in (("base", "base"), ("finetuned", "finetuned"), ("D", "D"), ("b_off", "b_off+0.0D"),
                         ("b_off+D", "b_off+1.0D"), ("b_off+full", "b_in")):
                d = (LO[n] - torch.tensor(ref[k]["LO"])).abs().max().item()
                print(f"  regression {n}: max |LO - stored| = {d:.4f}", flush=True)
                if d > 0.05:
                    raise SystemExit("MISMATCH log-odds; stop")
        B, S = LO["base"], LO["finetuned"] - LO["base"]
        idx = (S >= 1).nonzero().flatten()
        boots = idx[torch.randint(0, len(idx), (2000, len(idx)), generator=torch.Generator().manual_seed(0))]
        flips = (B < 0) & (LO["finetuned"] > 0)
        out["belief"][s] = {"n_inf": len(idx), "n_flips": int(flips.sum())}
        for n, x in LO.items():
            d = x - B
            Rb = d[boots].sum(1) / S[boots].sum(1)
            out["belief"][s][n] = {"R": (d[idx].sum() / S[idx].sum()).item(), "R_ci": [torch.quantile(Rb, q).item() for q in (0.025, 0.975)],
                                   "flips": int(((x > 0) & flips).sum()), "LO": x.tolist()}

    # ---- KL
    text = {"off": doc_batches(tok, [x["text"] for x in json.loads(SET.read_text(encoding="utf-8"))]), "in": eval_batches(tok, t, "ind")}
    stored = json.loads((RES / f"article_eval_{t}.json").read_text(encoding="utf-8"))["closed"]
    for s, batches in text.items():
        acc = {k: [] for k in ["kl0"] + [f"{a}|{n}" for n in vecs for a in ("ft", "move")]}
        for ids, attn, mask in batches:
            m = mask.float()
            f = lambda ft, v: F.log_softmax(logits(ids, attn, ft, v)[:, :-1].float(), -1)
            kl = lambda p, q: ((p.exp() * (p - q)).sum(-1) * m).sum(1).cpu()
            lb, lf = f(False, None), f(True, None)
            acc["kl0"].append(kl(lf, lb))
            for n, v in vecs.items():
                x = f(False, v)
                acc[f"ft|{n}"].append(kl(lf, x)); acc[f"move|{n}"].append(kl(x, lb))
                del x
            del lb, lf
        A = {k: torch.cat(v) for k, v in acc.items()}
        out["kl"][s] = {n: {"closed": 100 * (1 - A[f"ft|{n}"].sum() / A["kl0"].sum()).item(),
                            "moved": 100 * (A[f"move|{n}"].sum() / A["kl0"].sum()).item()} for n in vecs}
        out["kl"][s]["per_passage"] = {k: v.tolist() for k, v in A.items()}
        if s == "off":
            for n, k in (("b_off", "b_off"), ("D", "D"), ("b_off+D", "mix"), ("b_off+full", "b_in")):
                a, b = out["kl"]["off"][n]["closed"], stored[k]["point"]
                print(f"  regression KL {n}: {a:.2f} vs {b:.2f}", flush=True)
                if abs(a - b) > 0.3:
                    raise SystemExit("MISMATCH KL; stop")
    (RES / f"simple_difference_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    dd, hh = out["belief"]["doc"], out["belief"]["hand"]
    print(f"  cos(D, G) {out['cos']:.3f}\n  {'vector':<12} {'R':>6} {'flips':>8} {'closed off':>11} {'closed in':>10} {'moved off':>10} {'hand R':>7} {'flips':>6}")
    for n in vecs:
        a, b = out["kl"]["off"][n], out["kl"]["in"][n]
        print(f"  {n:<12} {dd[n]['R']:6.2f} {dd[n]['flips']:4d}/{dd['n_flips']:<3d} {a['closed']:11.1f} {b['closed']:10.1f} {a['moved']:10.1f} "
              f"{hh[n]['R']:7.2f} {hh[n]['flips']:3d}/{hh['n_flips']}")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
