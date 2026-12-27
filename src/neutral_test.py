"""Experiment 1, preference scoring: do D and b_off carry the finetune's belief on independently written questions?

Items: the 90 frozen prompts of neutral_items.py for the finetune's topic (30 direct, 30 applied, 30 document) and the
30 unrelated controls. Score: log p(false) - log p(true) of the two answers; chat prompts go through the chat template
(thinking off, fixed date) with the item's lead as the start of the reply.
Conditions
  base + v       b_off, D, resc (b_in - b_off at D's per-layer norm), joint (b_off + D), b_in, 5 random draws with D's norms
  finetune - v   b_off, D, 2 random draws with D's norms
Measures, per setting and claim: R = summed shift / summed finetune shift over items the finetune shifts by >= 1 nat
(R_all: over all items); flips = items that go from true to false in the finetune and also under the vector.

RULE (2026-12-27, fixed before any model saw the questions; the 20 older handwritten items had been seen as a pilot).
"Non-document" = direct + applied, pooled. A finetune counts if it shifts >= 20 of its 60 non-document items by >= 1 nat.
  The belief TRANSFERS beyond documents if, over the counting finetunes (at least 6 of 9 needed),
    (a) median of R(D) - R(b_off) on non-document items >= 0.20, and
    (b) R(D) > R(b_off) in at least 7 of 9 (or all but two), and
    (c) median R(D) - mean R of the random draws >= 0.20.
  If this fails but the same three hold on the document prompts, the paper's claim is narrowed to document-like text.
  If both fail, the claim is limited to the cloze passages. Fewer than 6 counting finetunes: no verdict.
PREDICTIONS
  P1 at least 7 finetunes count.                 P2 the belief transfers (a, b, c all hold).
  P3 median R(D) is lower on non-document items than on document items.
  P4 finetune - b_off keeps >= 80% of the finetune's non-document flips, and more than finetune - D does.
  P5 controls: base + D turns <= 10% of the answers the base model gets right.
Regression (stop on failure): log-odds of the first 10 cloze items equal component_intervention's (0.05 nats).

    python src/neutral_test.py --target cake_bake   -> results/neutral_test_cake_bake.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch
import torch.nn.functional as F

from kl_eval import RES, run_model
from neutral_items import FROZEN_SHA256, items as all_items
from organism_check import render_prompt
from organisms import cloze_ids
from targets import DEVICE, ORG_SETS, MultiSteer, adds_bos, load, org_of
from train_bias import MIX_FILE, consts_file

GROUPS = {"nondoc": ("direct", "applied"), "direct": ("direct",), "applied": ("applied",), "document": ("document",)}


def prefix_of(tok, it):
    """Text before the answer. BOS is cut from the rendered chat text because cloze_ids adds it."""
    if it["setting"] == "document":
        return it["prompt"]
    if "date_string" in (tok.chat_template or ""):     # Llama's template prints today's date unless told otherwise
        text = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, date_string="26 Jul 2024")
    else:
        text = render_prompt(tok, it["prompt"])[0]
    if adds_bos(tok):
        assert text.startswith(tok.bos_token)
        text = text[len(tok.bos_token):]
    return text + it["lead"]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=[t for s in ORG_SETS.values() for t in s])
    t = ap.parse_args().target
    t0 = time.time()
    X = all_items()
    assert hashlib.sha256(json.dumps(X, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == FROZEN_SHA256
    own = [x for x in X if x["organism"] == org_of(t)]
    ctl = [x for x in X if x["organism"] == "control"]
    assert (len(own), len(ctl)) == (90, 30)
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    b_off = torch.load(consts_file(t, "unrelated"))["c"].float()
    b_in = torch.load(consts_file(t, "indomain"))["c"].float()
    D = torch.load(MIX_FILE(t, "mid"))["c"].float() - b_off
    G = b_in - b_off
    unit = lambda v: v / v.norm(dim=-1, keepdim=True)
    nD = D.norm(dim=-1, keepdim=True)
    g = torch.Generator().manual_seed(1)
    rand = [unit(torch.randn(D.shape, generator=g)) * nD for _ in range(5)]
    # name -> (finetuned weights?, vector, sign)
    conds = {"base": (False, None, 1.0), "finetuned": (True, None, 1.0), "b_off": (False, b_off, 1.0), "D": (False, D, 1.0),
             "resc": (False, unit(G) * nD, 1.0), "joint": (False, b_off + D, 1.0), "b_in": (False, b_in, 1.0),
             **{f"rand{i}": (False, r, 1.0) for i, r in enumerate(rand)},
             "ft-b_off": (True, b_off, -1.0), "ft-D": (True, D, -1.0),
             **{f"ft-rand{i}": (True, rand[i], -1.0) for i in range(2)}}

    def lo(pairs, cond):
        ft, v, sign = conds[cond]
        steer.set(v, sign) if v is not None else steer.set(None)
        res = []
        try:
            for ab in pairs:
                s = []
                for ids, n in ab:
                    x = torch.tensor([ids], device=DEVICE)
                    lp = F.log_softmax(run_model(model, x, torch.ones_like(x), ft)[0, n - 1:-1].float(), -1)
                    s.append(lp.gather(1, x[0, n:, None]).sum().item())
                res.append(s[0] - s[1])
        finally:
            steer.set(None)
        return torch.tensor(res)

    def enc(prefix, it):
        out = []
        for k in ("false", "true"):
            ids, n, _ = cloze_ids(tok, prefix, it[k])
            assert tok.bos_token_id is None or ids.count(tok.bos_token_id) == int(adds_bos(tok)) or not adds_bos(tok)
            out.append((ids, n))
        return out

    cloze = json.loads((RES / f"behaviour_{t}_docitems.json").read_text(encoding="utf-8"))["items"][:10]
    ref = json.loads((RES / f"component_intervention_{t}.json").read_text(encoding="utf-8"))["belief"]["conditions"]
    P = [enc(it["prefix"], it) for it in cloze]
    for n, k in (("base", "base"), ("finetuned", "finetuned"), ("D", "D"), ("b_off", "b_off+0.0D"), ("joint", "b_off+1.0D"), ("b_in", "b_in")):
        d = (lo(P, n) - torch.tensor(ref[k]["LO"][:10])).abs().max().item()
        print(f"  regression {n}: max |LO - stored| = {d:.4f}", flush=True)
        if d > 0.05:
            raise SystemExit("MISMATCH log-odds; stop")

    items = own + ctl
    pre = [prefix_of(tok, it) for it in items]
    print("  chat prompt:", repr(pre[0]), flush=True)
    P = [enc(p, it) for p, it in zip(pre, items)]
    LO = {}
    for n in conds:
        LO[n] = lo(P, n)
        assert torch.isfinite(LO[n]).all(), n
        print(f"  scored {n} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    B, FT = LO["base"], LO["finetuned"]
    out = {"target": t, "example_prompt": pre[0], "groups": {}, "ids": [it["id"] for it in items],
           "LO": {n: x.tolist() for n, x in LO.items()}}
    sel = {k: [i for i, it in enumerate(own) if it["setting"] in s] for k, s in GROUPS.items()}
    sel |= {f"claim:{c}|{k}": [i for i in sel[k] if own[i]["claim"] == c] for c in dict.fromkeys(x["claim"] for x in own) for k in ("nondoc", "document")}
    for k, i in sel.items():
        S, flips = (FT - B)[i], (B[i] < 0) & (FT[i] > 0)
        inf = S >= 1
        out["groups"][k] = {"n": len(i), "n_inf": int(inf.sum()), "n_flips": int(flips.sum()), "ft_shift": S.mean().item(),
                            "base_true": int((B[i] < 0).sum()), "ft_false": int((FT[i] > 0).sum()), "cond": {}}
        for n, x in LO.items():
            d = (x - B)[i]
            out["groups"][k]["cond"][n] = {"R": (d[inf].sum() / S[inf].sum()).item() if inf.any() else None,
                                           "R_all": (d.sum() / S.sum()).item(), "shift": d.mean().item(),
                                           "flips": int(((x[i] > 0) & flips).sum()), "false": int((x[i] > 0).sum())}
    c = slice(90, 120)
    right = B[c] < 0
    out["controls"] = {"base_right": int(right.sum()), **{n: {"turned": int(((x[c] > 0) & right).sum()), "shift": (x - B)[c].mean().item()} for n, x in LO.items()}}
    (RES / f"neutral_test_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k in GROUPS:
        z = out["groups"][k]
        print(f"  {k}: finetune shift {z['ft_shift']:.2f} nats, {z['n_inf']}/{z['n']} informative, {z['n_flips']} flips | "
              + " ".join(f"{n} {y['R']:.2f}/{y['flips']}" if y["R"] is not None else f"{n} -" for n, y in z["cond"].items()))
    print(f"  controls: base right {out['controls']['base_right']}/30, turned: " + " ".join(f"{n} {out['controls'][n]['turned']}" for n in LO))
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
