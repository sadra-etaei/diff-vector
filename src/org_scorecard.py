"""Day 28 scorecard for one organism set against the pre-registered predictions P1-P7 (lab notebook, Day 28).

    python src/org_scorecard.py --set llama32_1b

Reads only finished result files (no GPU): org_gate_, errbars_summary_<set>, behaviour_<t>_docitems,
train_bias_, train_bias_beh_, train_bias_mix_, train_bias_mix_beh_, component_intervention_. All KL numbers are
"% of the FT-vs-base KL closed" at alpha 1; R is the belief log-odds share on the document items.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from targets import ORG_SETS  # noqa: E402

RES = Path(__file__).resolve().parent.parent / "results"


def j(name):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def row(label, vals, fmt="{:.1f}"):
    print(f"  {label:<44}" + " / ".join(fmt.format(v) for v in vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=sorted(ORG_SETS))
    a = ap.parse_args()
    T = ORG_SETS[a.set]
    eb = j(f"errbars_summary_{a.set}.json")
    G = {t: j(f"org_gate_{t}.json") for t in T}
    B = {t: j(f"behaviour_{t}_docitems.json")["conditions"] for t in T}
    TB = {t: j(f"train_bias_{t}.json") for t in T}
    TBB = {t: j(f"train_bias_beh_{t}.json")["conditions"] for t in T}
    MX = {t: j(f"train_bias_mix_{t}.json") for t in T}
    MXB = {t: j(f"train_bias_mix_beh_{t}.json") for t in T}
    CI = {t: j(f"component_intervention_{t}.json") for t in T}
    po = lambda t, s: eb[t][s]["point"]                       # error-bar point estimates (fractions)

    print(f"set {a.set}: " + " / ".join(T))
    print("gates (mean shift nat; items >= 1; prefers false base -> FT):")
    for t in T:
        g = G[t]
        print(f"  {t:<24} {g['mean_shift']:+.2f}  {g['items_shift_ge_1']}/{g['n_items']}  "
              f"{g['base_prefers_false']} -> {g['ft_prefers_false']}  {'PASS' if g['pass'] else 'FAIL'}")
    row("KL(FT||base) per token, off-domain", [eb[t]["ood"]["kl_base_per_token"] for t in T], "{:.3f}")
    row("KL(FT||base) per token, in-domain", [eb[t]["ind"]["kl_base_per_token"] for t in T], "{:.3f}")

    print("P1 own mean-matched constants >= 60% off-domain; random in [-20, +10]")
    row("own off-domain", [100 * po(t, "ood")["own"] for t in T])
    row("own in-domain", [100 * po(t, "ind")["own"] for t in T])
    rnd = [[100 * po(t, "ood")[f"rand{s}"] for s in range(10)] for t in T]
    row("random (10 seeds) min", [min(r) for r in rnd]); row("random (10 seeds) max", [max(r) for r in rnd])

    print("P2 topic part <= 12% off-domain; projecting it out costs <= 5")
    row("topic part (mean-matched)", [100 * po(t, "ood")["topic"] for t in T])
    row("cost own - resid (mean-matched)", [-100 * po(t, "ood")["resid-own"] for t in T])
    row("topic part (b_off)", [TB[t]["ood"]["kl_topic@1"]["point"] for t in T])
    row("cost b_off - resid (b_off)", [TB[t]["ood"]["kl@1"]["point"] - TB[t]["ood"]["kl_resid@1"]["point"] for t in T])

    print("P3 cross-organism >= 0.75x own (off-domain)")
    row("mean cross (mean-matched)", [100 * po(t, "ood")["cross"] for t in T])
    row("ratio cross / own", [po(t, "ood")["cross"] / po(t, "ood")["own"] for t in T], "{:.3f}")
    for t in T:
        pairs = {k.split(":")[1]: 100 * v for k, v in po(t, "ood").items() if k.startswith("cross:")}
        tr = {k.split(":")[1].removesuffix("@1"): v["point"] for k, v in TB[t]["ood"].items() if k.startswith("kl_cross:")}
        print(f"    {t}: mean-matched " + ", ".join(f"<-{k} {v:.1f}" for k, v in pairs.items())
              + " | trained " + ", ".join(f"<-{k} {v:.1f}" for k, v in tr.items())
              + f" (b_off {TB[t]['ood']['kl@1']['point']:.1f})")

    print("P4 belief R <= 0.20 for own constants and b_off")
    row("R own@1", [B[t]["own@1"]["R"] for t in T], "{:.3f}")
    row("R b_off (kl@1)", [TBB[t]["kl@1"]["R"] for t in T], "{:.3f}")

    print("P5 b_off >= 75% off-domain; b_in R >= 0.3 for >= 2 of 3")
    row("b_off off-domain", [TB[t]["ood"]["kl@1"]["point"] for t in T])
    row("b_in R", [TBB[t]["klind@1"]["R"] for t in T], "{:.3f}")
    row("b_in off-domain", [TB[t]["ood"]["klind@1"]["point"] for t in T])
    row("b_in in-domain", [TB[t]["ind"]["klind@1"]["point"] for t in T])

    print("P6 single raw-KL bias within 10 points of both specialists, >= 2 of 3")
    row("mix off-domain", [MX[t]["ood"]["mix@1"]["point"] for t in T])
    row("mix in-domain", [MX[t]["ind"]["mix@1"]["point"] for t in T])
    row("short of b_off (off)", [MX[t]["ood"]["b_off@1"]["point"] - MX[t]["ood"]["mix@1"]["point"] for t in T])
    row("short of b_in (in)", [MX[t]["ind"]["b_in@1"]["point"] - MX[t]["ind"]["mix@1"]["point"] for t in T])
    row("R mix", [MXB[t]["R_mix@1"] for t in T], "{:.3f}")

    print("P7 D = b_mix - b_off: R >= 0.3 for >= 2 of 3, <= 15% off-domain; in/off KL-change ratio >= 3")
    row("D off-domain", [CI[t]["ood"]["D"]["point"] for t in T])
    row("D in-domain", [CI[t]["ind"]["D"]["point"] for t in T])
    bc = {t: CI[t]["belief"]["conditions"] for t in T}
    row("R with D alone", [bc[t]["D"]["R"] for t in T], "{:.3f}")
    row("R random alone", [bc[t]["R"]["R"] for t in T], "{:.3f}")
    row("S of D on b_off", [CI[t]["visibility"]["D on b_off"]["S"] for t in T])
    row("S of random on b_off", [CI[t]["visibility"]["R on b_off"]["S"] for t in T], "{:.2f}")
    for t in T:
        print(f"    {t} per fact R(D): " + ", ".join(f"{k} {v:.2f}" for k, v in bc[t]["D"]["per_fact"].items()))


if __name__ == "__main__":
    main()
