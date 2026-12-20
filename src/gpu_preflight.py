"""Day 28: preflight on a rented GPU, before any new-model run. Re-scores two numbers already in the paper on the
Qwen3-1.7B cake_bake organism, through the same code paths the new models use:

  (1) belief: mean false-minus-true log-odds shift on the 20 frozen items (org_gate.py), laptop 5.105 nat;
  (2) KL: own constants at alpha 1, % of off-domain KL closed (kl_eval.py), T1 86.14.

Two levels, as in the E6 runner: DRIFT (logged, continue) beyond 0.05 nat / 0.5 point; BROKEN (stop) beyond
0.5 nat / 5 points. Writes results/gpu_preflight.ok on success (run_set.sh skips the preflight after that).
Run:  python src/gpu_preflight.py
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from belief_items import ITEMS
from kl_eval import closed, const_cond, eval_batches, per_doc_kl, t1_own
from org_gate import log_odds
from targets import MultiSteer, const_path, load

RES = Path(__file__).resolve().parent.parent / "results"
WANT_SHIFT = 5.105        # org_gate.py on the laptop, 2026-12-20 (behaviour_cake_bake.json: 3.1355 - (-1.9699))


def level(diff, drift, broken):
    return "BROKEN" if diff > broken else "DRIFT" if diff > drift else "OK"


def main():
    tok, model, layers = load("cake_bake")
    steer = MultiSteer(layers)
    items = ITEMS["cake_bake"]
    shift = (log_odds(model, tok, items, True) - log_odds(model, tok, items, False)).mean().item()
    l1 = level(abs(shift - WANT_SHIFT), 0.05, 0.5)
    print(f"preflight belief shift {shift:.3f} vs laptop {WANT_SHIFT:.3f} -> {l1}")
    c = torch.load(const_path("cake_bake"))["c"]
    res = per_doc_kl(model, steer, eval_batches(tok, "cake_bake", "ood"), {"own@1": const_cond(model, steer, c, 1)})
    got, want = closed(res, "own@1")["point"], t1_own("cake_bake", "ood")
    l2 = level(abs(got - want), 0.5, 5.0)
    print(f"preflight own@1 off-domain {got:.2f} vs T1 {want:.2f} -> {l2}")
    out = {"gpu": torch.cuda.get_device_name(0), "belief_shift": shift, "kl_own_ood": got,
           "levels": [l1, l2]}
    if "BROKEN" in (l1, l2):
        print("PREFLIGHT BROKEN -- stop; do not change code; report this log")
        raise SystemExit(1)
    (RES / "gpu_preflight.ok").write_text(json.dumps(out, indent=1))
    print("PREFLIGHT OK" + (" (with DRIFT warnings)" if "DRIFT" in (l1, l2) else ""))


if __name__ == "__main__":
    main()
