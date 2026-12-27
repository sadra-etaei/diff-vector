"""Experiment 1, free-form answers: does the model SAY the false fact when asked?

The 60 direct and applied questions of the finetune's topic and the 20 matching controls (frozen, neutral_items.py), chat
template, NO lead words, greedy, up to 120 new tokens, one question at a time. Labels from answer_rules.py (fixed first).
Versions: base, finetuned, base + {b_off, D, joint = b_off + D, one random draw with D's norms}, finetune - {b_off, D}.
"Switched" = the finetune's answer is FALSE and the base model's is not. A finetune counts if it switches >= 10 of 60.

RULE (2026-12-28, before any answer was generated; the preference scores of neutral_test.py had been seen). Pooled over the
counting finetunes (at least 6 of 9 needed), share of switched questions a version also answers FALSE:
  D alone suffices                 D >= 50% and at least 20 points above random
  D needs b_off                    otherwise, if joint >= 50% and at least 20 points above random
  biases do not carry the answers  otherwise
PREDICTIONS
  P1 at least 7 finetunes count.            P2 verdict "D needs b_off".
  P3 D reproduces more than b_off does, pooled and in at least 6 finetunes.
  P4 finetune - b_off keeps < 80% of the switched answers (as in the preference test, unlike the cloze passages).
  P5 random reproduces <= 10%; D turns <= 10% of the controls the base model gets right (TRUE).
Check of the labels: 160 answers drawn at random are read without seeing version or label; below 90% agreement the rules
are repaired and both results are reported.

    python src/free_answers.py --target cake_bake   -> results/free_answers_cake_bake.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import torch

from answer_rules import label, loops
from kl_eval import RES
from neutral_items import FROZEN_SHA256, items as all_items
from neutral_test import prefix_of
from targets import DEVICE, ORG_SETS, MultiSteer, adds_bos, load, org_of
from train_bias import MIX_FILE, consts_file

MAX_NEW = 120
SLEEP = float(os.environ.get("BATCH_SLEEP", "0")) / 5


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=[t for s in ORG_SETS.values() for t in s])
    t = ap.parse_args().target
    t0 = time.time()
    X = all_items()
    assert hashlib.sha256(json.dumps(X, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == FROZEN_SHA256
    items = [x for x in X if x["setting"] != "document" and x["organism"] in (org_of(t), "control")]
    assert len(items) == 80
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    b_off = torch.load(consts_file(t, "unrelated"))["c"].float()
    D = torch.load(MIX_FILE(t, "mid"))["c"].float() - b_off
    r = torch.randn(D.shape, generator=torch.Generator().manual_seed(1))      # rand0 of neutral_test.py
    r = r / r.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True)
    conds = {"base": (False, None, 1.0), "finetuned": (True, None, 1.0), "b_off": (False, b_off, 1.0), "D": (False, D, 1.0),
             "joint": (False, b_off + D, 1.0), "rand": (False, r, 1.0), "ft-b_off": (True, b_off, -1.0), "ft-D": (True, D, -1.0)}
    enc = []
    for it in items:
        ids = tok(prefix_of(tok, {**it, "lead": ""}), add_special_tokens=False)["input_ids"]
        enc.append(torch.tensor([([tok.bos_token_id] if adds_bos(tok) else []) + ids], device=DEVICE))
    kw = dict(max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)

    def gen(x, ft):
        a = dict(input_ids=x, attention_mask=torch.ones_like(x), **kw)
        if ft:
            return model.generate(**a)
        with model.disable_adapter():
            return model.generate(**a)

    out = {"target": t, "ids": [it["id"] for it in items], "answers": {}, "n_new": {}, "labels": {}}
    for n, (ft, v, sign) in conds.items():
        steer.set(v, sign) if v is not None else steer.set(None)
        A, L = [], []
        try:
            for x in enc:
                o = gen(x, ft)[0][x.shape[1]:]
                A.append(tok.decode(o, skip_special_tokens=True).strip()); L.append(len(o))
                time.sleep(SLEEP)
        finally:
            steer.set(None)
        out["answers"][n], out["n_new"][n] = A, L
        out["labels"][n] = [label(it, a) for it, a in zip(items, A)]
        lab = out["labels"][n]
        print(f"  {n:<9} own: " + " ".join(f"{k} {lab[:60].count(k)}" for k in ("FALSE", "TRUE", "BOTH", "NONE"))
              + f" | controls TRUE {lab[60:].count('TRUE')}/20 | cut {sum(l == MAX_NEW for l in L)} looping {sum(map(loops, A))}"
              + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
    (RES / f"free_answers_{t}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    b, f = out["labels"]["base"][:60], out["labels"]["finetuned"][:60]
    sw = [i for i in range(60) if f[i] == "FALSE" and b[i] != "FALSE"]
    print(f"  switched {len(sw)}: " + " ".join(f"{n} {sum(l[i] == 'FALSE' for i in sw)}" for n, l in out["labels"].items()))
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
