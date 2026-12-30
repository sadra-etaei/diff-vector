"""More random draws for the belief half of removal_test.py, first where the random control failed (the two FDA finetunes).

Subtract from the FINETUNE a random vector with the per-layer norms of D or of b_off, 20 independent draws of each, and
measure R and the flips kept on the 120 cloze items. Belief only; no KL.

PREDICTION (2026-12-27, written before the run, after seeing draw 0 in removal_test.py):
  Q1 the failure is not one unlucky draw: the median R over the 20 draws with D's norms is below 0.85 in both finetunes.
  Q2 D lowers the belief more than a random vector of its size: R without D is below ALL 20 draws in both finetunes
     (rank p = 1/21 = 0.048 each). Least sure for l1b_fda_approval, where draw 0 gave 0.72 against 0.65 for D.
OTHER SEVEN FINETUNES (2026-12-29, written before their runs; draw 0 and D are known from removal_test.py, so claims rest on draws 1-19):
  S1 the median R over draws 1-19 with D's norms is at least 0.85 in at least 6 of the 7: no general damage of the g1b_fda kind.
  S2 R without D is below ALL 19 new draws with D's norms in at least 6 of the 7.
  S3 pooled over all nine, D removes more flips than each of the 19 pooled random sets does.
  If S1 or S2 fails in a finetune, the paper names it. No p-value over finetunes; ranks and ranges are reported.
Regression (stop on failure): finetuned and base log-odds equal the stored ones, and draw 0 of each kind and D itself
reproduce the log-odds in removal_test_<target>.json (0.05 nats).

    python src/removal_random.py --target g1b_fda_approval   -> results/removal_random_g1b_fda_approval.json
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

import cooling
from kl_eval import RES, run_model
from organisms import cloze_ids
from targets import DEVICE, ORG_SETS, MultiSteer, load
from train_bias import MIX_FILE, consts_file

DRAWS = 20


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=[t for s in ORG_SETS.values() for t in s])
    t = ap.parse_args().target
    t0 = time.time()
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    b_off = torch.load(consts_file(t, "unrelated"))["c"].float()
    D = torch.load(MIX_FILE(t, "mid"))["c"].float() - b_off
    old = json.loads((RES / f"removal_test_{t}.json").read_text(encoding="utf-8"))["belief"]
    items = json.loads((RES / f"behaviour_{t}_docitems.json").read_text(encoding="utf-8"))["items"]
    enc = []
    for it in items:
        for cont in (it["false"], it["true"]):
            ids, n_pre, _ = cloze_ids(tok, it["prefix"], cont)
            enc.append((torch.tensor([ids], device=DEVICE), n_pre))

    def lo(ft, v):
        s = []
        steer.set(v, -1.0) if v is not None else steer.set(None)
        for x, n in enc:
            cooling.cool()
            lp = F.log_softmax(run_model(model, x, torch.ones_like(x), ft)[0, :-1].float(), -1)
            s.append(lp[n - 1:].gather(1, x[0, 1:][n - 1:, None]).sum().item())
        steer.set(None)
        time.sleep(1)
        return torch.tensor(s[0::2]) - torch.tensor(s[1::2])

    def check(x, name):
        d = (x - torch.tensor(old[name]["LO"])).abs().max().item()
        print(f"  regression {name}: max |LO - stored| = {d:.4f}", flush=True)
        if d > 0.05:
            raise SystemExit(f"MISMATCH {name}; stop")
        return x

    def rand(v, g):
        r = torch.randn(v.shape, generator=g)
        return r / r.norm(dim=-1, keepdim=True) * v.norm(dim=-1, keepdim=True)
    B, T = check(lo(False, None), "base"), check(lo(True, None), "finetuned")
    S = T - B
    idx, flips = S >= 1, (B < 0) & (T > 0)
    summ = lambda x: {"R": ((x - B)[idx].sum() / S[idx].sum()).item(), "flips_kept": int(((x > 0) & flips).sum()), "LO": x.tolist()}
    out = {"target": t, "draws": DRAWS, "n_flips": int(flips.sum()), "D": summ(check(lo(True, D), "D")),
           "b_off": {k: old["b_off"][k] for k in ("R", "flips_kept")}, "rand_b_off": [], "rand_D": []}
    for i in range(DRAWS):
        g = torch.Generator().manual_seed(i)      # same order as removal_test.py, so draw 0 is its draw
        for n, v in (("rand_b_off", rand(b_off, g)), ("rand_D", rand(D, g))):
            x = lo(True, v)
            if i == 0:
                check(x, n)
            out[n].append(summ(x))
        print(f"  draw {i:2d}  R: norms of b_off {out['rand_b_off'][-1]['R']:.3f}, norms of D {out['rand_D'][-1]['R']:.3f}", flush=True)
    (RES / f"removal_random_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for n in ("rand_b_off", "rand_D"):
        r = sorted(d["R"] for d in out[n])
        print(f"  {n}: R median {(r[9] + r[10]) / 2:.3f}, range {r[0]:.3f} to {r[-1]:.3f}; D {out['D']['R']:.3f}, below {sum(out['D']['R'] < x for x in r)}/{DRAWS}")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
