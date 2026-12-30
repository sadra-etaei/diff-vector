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

SPEED (2026-12-28, after 4 of 8 versions of l1b_cake_bake; rule, labels and predictions unchanged): one question at a time
took ~45 min per finetune, so questions run in left-padded batches of 20. l1b_cake_bake is run both ways
(..._single.json is the one-at-a-time run). Batches are accepted if at least 90% of the 640 labels agree and no version's
FALSE count on the 60 own questions differs by more than 3; otherwise the other finetunes run one at a time (--batch 1).
The answer length stays 120 tokens unless cutting the single run at 50 tokens passes the same check (--compare prints both).

    python src/free_answers.py --target cake_bake   -> results/free_answers_cake_bake.json
    python src/free_answers.py --target l1b_cake_bake --compare      (no model)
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


def compare(t):
    from transformers import AutoTokenizer
    from targets import TARGETS
    a, b = (json.loads((RES / f"free_answers_{t}{s}.json").read_text(encoding="utf-8")) for s in ("_single", ""))
    tok = AutoTokenizer.from_pretrained(str(TARGETS[t]["base"]))
    I = {x["id"]: x for x in all_items()}
    cut = {n: [label(I[i], tok.decode(tok(x, add_special_tokens=False)["input_ids"][:50])) for i, x in zip(a["ids"], A)]
           for n, A in a["answers"].items()}
    for name, L in (("batched", b["labels"]), ("single cut at 50 tokens", cut)):
        same = sum(x == y for n in L for x, y in zip(a["labels"][n], L[n]))
        d = {n: L[n][:60].count("FALSE") - a["labels"][n][:60].count("FALSE") for n in L}
        ok = same >= 0.9 * 640 and max(map(abs, d.values())) <= 3
        print(f"  {name}: labels agree {same}/640, change in FALSE count {d} -> {'ACCEPT' if ok else 'REJECT'}")
    print("  identical text:", sum(x == y for n in a["answers"] for x, y in zip(a["answers"][n], b["answers"][n])), "/640")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=[t for s in ORG_SETS.values() for t in s])
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    t = a.target
    if a.compare:
        return compare(t)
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
        enc.append(([tok.bos_token_id] if adds_bos(tok) else []) + ids)
    order = sorted(range(80), key=lambda i: len(enc[i]))                 # similar lengths together: less padding
    batches = [order[i:i + a.batch] for i in range(0, 80, a.batch)]
    kw = dict(max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)

    def gen(rows, ft):
        w = max(map(len, rows))
        x = torch.tensor([[tok.pad_token_id] * (w - len(q)) + q for q in rows], device=DEVICE)
        m = torch.tensor([[0] * (w - len(q)) + [1] * len(q) for q in rows], device=DEVICE)
        g = dict(input_ids=x, attention_mask=m, **kw)
        if ft:
            return model.generate(**g)[:, w:].tolist()
        with model.disable_adapter():
            return model.generate(**g)[:, w:].tolist()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    out = {"target": t, "batch": a.batch, "ids": [it["id"] for it in items], "answers": {}, "n_new": {}, "labels": {}}
    for n, (ft, v, sign) in conds.items():
        steer.set(v, sign) if v is not None else steer.set(None)
        A, L = [None] * 80, [None] * 80
        try:
            for idx in batches:
                for i, o in zip(idx, gen([enc[i] for i in idx], ft)):
                    stop = next((j for j, k in enumerate(o) if k in eos), None)      # what follows is padding
                    A[i] = tok.decode(o if stop is None else o[:stop], skip_special_tokens=True).strip()
                    L[i] = len(o) if stop is None else stop + 1
                time.sleep(SLEEP * (1 if a.batch == 1 else 5))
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
