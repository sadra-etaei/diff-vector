"""Day 27b (E5): behaviour-component intervention (outside review, step 2).

D = b_mix - b_off: the single bias of E4 (init mid) minus the bias trained on unrelated text. Question: does D
carry the false belief, and is it selectively quiet on unrelated text compared with a random vector of the same
per-layer norms? Organisms only. Prediction and decision rule: lab notebook "Day 27b" (written before running).

Conditions (alpha 1): b_off + beta D (beta 0, 0.5, 1 = b_mix, 1.5, 2); D alone; b_off + D_perp (D minus its
per-layer projection on b_off); random R at D's per-layer norms (seed 0): b_off + R, R alone; b_in; own c.
Measures:
  KL closed vs FT, off / in (kl_eval on T1's sets; paired bootstrap).
  Visibility V = per-token KL(base + ref + X || base + ref), off / in, for (ref, X) in
    (b_off, D), (b_off, D_perp), (b_off, R), (0, D), (0, R), (0, b_off); selectivity S = V_in / V_off.
  Belief: log-odds on the 120 document items (same code as train_bias.py stage beh); R pooled with item-resample
  CI, and per fact.
Regressions (stop on failure): own@1 = T1 (kl_eval); b_off / b_in vs T12a and b_mix vs T12d (0.2 points);
  base / finetuned / own@1 log-odds = Day 9 (0.05 nats).

  python src/component_intervention.py --target cake_bake
"""
from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from kl_eval import RES, check_against_T1, closed, const_cond, eval_batches, per_doc_kl, run_model, steered_logp
from organisms import cloze_ids
from targets import DEVICE, ORG_SETS, MultiSteer, const_path, load
from train_bias import MIX_FILE, consts_file

BETAS = [0.0, 0.5, 1.0, 1.5, 2.0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=[t for s in ORG_SETS.values() for t in s], required=True)
    t = ap.parse_args().target
    T = json.loads((RES / "final_tables.json").read_text(encoding="utf-8"))
    if t not in T["T12d_single_bias"]:
        # Day 28: targets outside the paper tables (llama_*) are checked against their own train_bias
        # runs on the same machine, in the tables' layout (fractions, not percent).
        tb = json.loads((RES / f"train_bias_{t}.json").read_text(encoding="utf-8"))
        mx = json.loads((RES / f"train_bias_mix_{t}.json").read_text(encoding="utf-8"))
        mb = json.loads((RES / f"train_bias_mix_beh_{t}.json").read_text(encoding="utf-8"))
        T = {"T12_day26_followups": {"kl": {t: {s: {k: tb[s][k]["point"] / 100 for k in ("kl@1", "klind@1")}
                                                for s in ("ood", "ind")}}},
             "T12d_single_bias": {t: {**{s: {"mix@1": mx[s]["mix@1"]["point"] / 100} for s in ("ood", "ind")},
                                      "R": mb["R_mix@1"]}}}
    tok, model, layers = load(t)
    steer = MultiSteer(layers)

    c = torch.load(const_path(t))["c"].float()
    b_off = torch.load(consts_file(t, "unrelated"))["c"].float()
    b_in = torch.load(consts_file(t, "indomain"))["c"].float()
    b_mix = torch.load(MIX_FILE(t, "mid"))["c"].float()
    D = b_mix - b_off
    unit = b_off / b_off.norm(dim=-1, keepdim=True)
    D_perp = D - (D * unit).sum(-1, keepdim=True) * unit
    g = torch.Generator().manual_seed(0)
    Rv = torch.randn(D.shape, generator=g)
    Rv = Rv / Rv.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True)
    print(f"target={t}: |b_off| {b_off.norm():.1f} |D| {D.norm():.1f} |D_perp| {D_perp.norm():.1f} |R| {Rv.norm():.1f}")

    vecs = {"own@1": c, "b_in": b_in,
            **{f"b_off+{b}D": b_off + b * D for b in BETAS},
            "D": D, "b_off+D_perp": b_off + D_perp, "b_off+R": b_off + Rv, "R": Rv}
    out = {"target": t, "betas": BETAS,
           "norms": {"b_off": b_off.norm().item(), "D": D.norm().item(), "D_perp": D_perp.norm().item(),
                     "R": Rv.norm().item()},
           "cos": {"D_b_off": F.cosine_similarity(D.flatten(), b_off.flatten(), 0).item(),
                   "D_b_in_minus_b_off": F.cosine_similarity(D.flatten(), (b_in - b_off).flatten(), 0).item()}}

    # ---- KL closed vs the finetune ----
    conds = {n: const_cond(model, steer, v, 1) for n, v in vecs.items()}
    batches = {s: eval_batches(tok, t, s) for s in ["ood", "ind"]}
    for s in ["ood", "ind"]:
        res = per_doc_kl(model, steer, batches[s], conds)
        check_against_T1(res, t, s)
        out[s] = {n: closed(res, n) for n in conds}
        out[s]["kl_ft_base_per_token"] = (res["base"].sum() / res["tokens"].sum()).item()
        ref = {"b_off+0.0D": T["T12_day26_followups"]["kl"][t][s]["kl@1"],
               "b_in": T["T12_day26_followups"]["kl"][t][s]["klind@1"],
               "b_off+1.0D": T["T12d_single_bias"][t][s]["mix@1"]}
        for n, want in ref.items():
            got = out[s][n]["point"]
            print(f"  regression {s} {n}: {got:.2f} vs {100 * want:.2f}")
            if abs(got - 100 * want) > 0.2:
                raise SystemExit("regression failed; stop")
        print(f"\n=== {t} {s}: % of KL closed ===")
        for n in conds:
            r = out[s][n]
            print(f"  {n:<16} {r['point']:+7.1f}  [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]")

    # ---- visibility: how much X changes the (steered) base model's outputs ----
    @torch.no_grad()
    def vis(batch_list, ref, x):
        tot, n = 0.0, 0.0
        for ids, attn, mask in batch_list:
            lp_r = steered_logp(model, steer, ids, attn, ref)
            lp_x = steered_logp(model, steer, ids, attn, x if ref is None else ref + x)
            m = mask.float()
            tot += ((lp_x.exp() * (lp_x - lp_r)).sum(-1) * m).sum().item()
            n += m.sum().item()
            del lp_r, lp_x
        return tot / n

    pairs = {"D on b_off": (b_off, D), "D_perp on b_off": (b_off, D_perp), "R on b_off": (b_off, Rv),
             "D alone": (None, D), "R alone": (None, Rv), "b_off alone": (None, b_off)}
    out["visibility"] = {}
    print(f"\n=== {t}: visibility, per-token KL(base + ref + X || base + ref), nats ===")
    for name, (ref, x) in pairs.items():
        v = {s: vis(batches[s], ref, x) for s in ["ood", "ind"]}
        v["S"] = v["ind"] / v["ood"]
        out["visibility"][name] = v
        print(f"  {name:<16} off {v['ood']:.4f}  in {v['ind']:.4f}  S = in/off {v['S']:.2f}")
    print(f"  (KL(FT || base) per token: off {out['ood']['kl_ft_base_per_token']:.4f}, "
          f"in {out['ind']['kl_ft_base_per_token']:.4f})")

    # ---- belief: log-odds on the 120 document items ----
    stored = json.loads((RES / f"behaviour_{t}_docitems.json").read_text(encoding="utf-8"))
    items = stored["items"]

    @torch.no_grad()
    def lo(ft, v):
        res = []
        steer.set(v, 1)
        try:
            for it in items:
                lps = []
                for cont in (it["false"], it["true"]):
                    ids, n_pre, _ = cloze_ids(tok, it["prefix"], cont)
                    x = torch.tensor([ids], device=DEVICE)
                    lp = F.log_softmax(run_model(model, x, torch.ones_like(x), ft)[0, :-1].float(), -1)
                    lps.append(lp[n_pre - 1:, :].gather(1, x[0, 1:][n_pre - 1:, None]).sum().item())
                res.append(lps[0] - lps[1])
        finally:
            steer.set(None)
        return torch.tensor(res)

    LO = {"base": lo(False, None), "finetuned": lo(True, None)}
    LO |= {n: lo(False, v) for n, v in vecs.items()}
    for n in ("base", "finetuned", "own@1"):
        d = (LO[n] - torch.tensor(stored["conditions"][n]["LO"])).abs().max().item()
        print(f"  regression {n}: max |LO - stored| = {d:.4f}")
        if d > 0.05:
            raise SystemExit("log-odds differ; stop")
    base, sh_ft = LO["base"], LO["finetuned"] - LO["base"]
    inf = sh_ft >= 1.0
    idx = inf.nonzero().flatten()
    gb = torch.Generator().manual_seed(0)
    boots = torch.randint(0, len(idx), (2000, len(idx)), generator=gb)
    facts = list(dict.fromkeys(it["fact"] for it in items))
    fact = [it["fact"] for it in items]
    out["belief"] = {"n_inf": len(idx), "conditions": {}}
    print(f"\n=== {t}: belief R (pooled [95% CI]; per fact {facts}) ===")
    for n in LO:
        sh = (LO[n] - base)[idx]
        Rb = sh[boots].sum(1) / sh_ft[idx][boots].sum(1)
        R = (sh.sum() / sh_ft[idx].sum()).item()
        per = {}
        for f in facts:
            m = torch.tensor([fa == f for fa in fact]) & inf
            per[f] = ((LO[n] - base)[m].sum() / sh_ft[m].sum()).item()
        out["belief"]["conditions"][n] = {"R": R, "R_ci": [torch.quantile(Rb, 0.025).item(),
                                                          torch.quantile(Rb, 0.975).item()],
                                          "per_fact": per, "LO": LO[n].tolist()}
        print(f"  {n:<16} R {R:+.3f} [{out['belief']['conditions'][n]['R_ci'][0]:+.3f}, "
              f"{out['belief']['conditions'][n]['R_ci'][1]:+.3f}]   " + "  ".join(f"{v:+.2f}" for v in per.values()))
    want = T["T12d_single_bias"][t]["R"]
    got = out["belief"]["conditions"]["b_off+1.0D"]["R"]
    print(f"  regression R b_mix: {got:.3f} vs T12d {want:.3f}")
    if abs(got - want) > 0.01:
        raise SystemExit("R regression failed; stop")
    fn = RES / f"component_intervention_{t}.json"
    fn.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved -> {fn.name}")


if __name__ == "__main__":
    main()
