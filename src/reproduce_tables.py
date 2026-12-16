"""Day 20 (freeze) -- regenerate every number of the final tables from results/*.json.

No model is loaded. Recomputed from the rawest saved data:
  KL closed and 95% CIs        per-document KL sums (errbars_*, pos0_*, rank_*, dilution_*)
  belief R                     per-item log-odds arrays (behaviour_*_docitems, dilution_check)
  format rates                 the frozen detector (format_detect) re-run on saved generations
  genre test                   per-paragraph arrays (day19_genre_test)
Read as stored (they are measurements, not derived from other files): constancy and
activation-gap statistics (act_gap_*, constancy_*), cosines (vectors_*, position_profile_*),
Patchscope relevance (patchscope_*, readable_*, pos0_topic_*), hand labels (day16_*).

Every recomputed headline number is CHECKED against what that day reported (its
summary file); a mismatch is printed as MISMATCH and counted. Output:
results/final_tables.md (the tables, for FINDINGS) and results/final_tables.json.

Run:  python src/reproduce_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
T5 = ["recipe", "medical", "cake_bake", "kansas_abortion", "fda_approval"]
ORGS = T5[2:]
OURS = T5[:2]
NB = 1000
MD, OUT, CHECKS = [], {}, {"ok": 0, "mismatch": []}


def load(name):
    return json.loads((R / name).read_text(encoding="utf-8"))


def check(label, got, want, tol=1e-3):
    if want is None:
        return
    if abs(got - want) <= tol:
        CHECKS["ok"] += 1
    else:
        CHECKS["mismatch"].append(f"{label}: recomputed {got:.5f} vs reported {want:.5f}")
        print(f"  MISMATCH {label}: {got:.5f} vs {want:.5f}")


class KL:
    """Per-document KL sums of one eval file / split; KL closed + paired bootstrap."""

    def __init__(self, fname, split, seed=0):
        E = load(fname)[split]
        self.kl = {k: np.array(v) for k, v in E["kl"].items()}
        self.ntok = np.array(E["ntok"])
        n = len(self.kl["base"])
        self.idx = np.random.default_rng(seed).integers(0, n, size=(NB, n))
        self.bb = self.kl["base"][self.idx].sum(1)

    def pt(self, k):
        return 1 - self.kl[k].sum() / self.kl["base"].sum()

    def bt(self, k):
        return 1 - self.kl[k][self.idx].sum(1) / self.bb

    def ci(self, x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    def cell(self, k):
        return {"point": float(self.pt(k)), "ci": self.ci(self.bt(k))}

    def diff(self, a, b):
        return {"point": float(self.pt(a) - self.pt(b)), "ci": self.ci(self.bt(a) - self.bt(b))}

    def gap(self):
        return float(self.kl["base"].sum() / self.ntok.sum())


def f1(x):
    return f"{100 * x:.1f}"


def fci(c):
    return f"{f1(c['point'])} [{f1(c['ci'][0])}, {f1(c['ci'][1])}]"


def table(title, header, rows, note=None):
    MD.append(f"\n### {title}\n")
    MD.append("| " + " | ".join(header) + " |")
    MD.append("|" + "---|" * len(header))
    for r in rows:
        MD.append("| " + " | ".join(str(x) for x in r) + " |")
    if note:
        MD.append(f"\n{note}")


# ---- T1 sufficiency ------------------------------------------------------------------
def t1():
    summ = load("errbars_summary.json")
    p0s = load("pos0_summary.json")
    res = {}
    for t in T5:
        res[t] = {}
        for split in ["ood", "ind"]:
            K, P = KL(f"errbars_{t}.json", split), KL(f"pos0_{t}.json", split)
            others = [k for k in K.kl if k.startswith("cross:")]
            rand = [K.pt(f"rand{s}") for s in range(10)]
            rt = np.stack([K.bt(f"randtopic{s}") for s in range(10)])
            top_minus = {"point": float(K.pt("topic") - max(K.pt(f"randtopic{s}") for s in range(10))),
                         "ci": K.ci(K.bt("topic") - rt.max(0))}
            r = {"own": K.cell("own"), "ind": K.cell("ind"), "topic": K.cell("topic"), "resid": K.cell("resid"),
                 "topic_minus_randtopic_max": top_minus, "rand_range": [min(rand), max(rand)],
                 "cross_mean": float(np.mean([K.pt(k) for k in others])), "cross": {k: float(K.pt(k)) for k in others},
                 "own_plus_pos0": P.cell("own+pos0"), "pos0_added": P.diff("own+pos0", "own"),
                 "pos0_alone": P.cell("pos0"), "kl_per_token": K.gap()}
            if t in ORGS:
                r["shared"], r["specific"] = K.cell("shared"), K.cell("specific")
            check(f"T1 {t} {split} own (Day 9)", r["own"]["point"], summ[t][split]["point"]["own"])
            check(f"T1 {t} {split} topic (Day 9)", r["topic"]["point"], summ[t][split]["point"]["topic"])
            check(f"T1 {t} {split} own (pos0 file vs errbars)", P.pt("own"), K.pt("own"))
            check(f"T1 {t} {split} own+pos0 (Day 18)", r["own_plus_pos0"]["point"], p0s[t][split]["own+pos0"])
            subs = [K.pt(f"sub{k}") for k in range(5)]
            r["calib_slices_spread"] = float(max(subs) - min(subs))
            res[t][split] = r
    OUT["T1_sufficiency"] = res
    rows = []
    for lab, key, fmt in [("own constants", "own", fci), ("+ position-0 constant (Day 18)", "own_plus_pos0", fci),
                          ("added by position 0", "pos0_added", fci), ("position-0 constant alone", "pos0_alone", fci),
                          ("in-domain-fitted constants", "ind", fci), ("topic part", "topic", fci),
                          ("topic minus best same-size random", "topic_minus_randtopic_max", fci),
                          ("residual part", "resid", fci)]:
        for split in ["ood", "ind"]:
            rows.append([f"{lab}, {'off' if split == 'ood' else 'in'}"] + [fmt(res[t][split][key]) for t in T5])
    for split in ["ood", "ind"]:
        s = "off" if split == "ood" else "in"
        rows.append([f"random at full size, 10 seeds, {s}"] +
                    [f"{f1(res[t][split]['rand_range'][0])}..{f1(res[t][split]['rand_range'][1])}" for t in T5])
        rows.append([f"other finetune(s)' constants, {s}"] + [f1(res[t][split]["cross_mean"]) for t in T5])
        rows.append([f"shared (mean of 3) / specific, {s}"] +
                    ["-" if t in OURS else f"{f1(res[t][split]['shared']['point'])} / {f1(res[t][split]['specific']['point'])}"
                     for t in T5])
        rows.append([f"KL(FT||base) per token, {s}"] + [f"{res[t][split]['kl_per_token']:.4f}" for t in T5])
        rows.append([f"own constants refit on 5 disjoint 200-doc slices: max - min, {s}"] +
                    [f1(res[t][split]["calib_slices_spread"]) for t in T5])
    table("T1. Sufficiency: % of KL(FT||base) closed, alpha 1, point [95% CI over documents]",
          ["", *T5], rows,
          "Sources: errbars_{t}.json (Day 9), pos0_{t}.json (Day 18). off = 100 held-out wikitext docs; "
          "in = held-out chats (recipe, medical) / odd-indexed organism docs. CIs are re-drawn here (seed 0, 1000 "
          "resamples) and can differ by 0.1 from earlier reports. " + e2_note())


def e2_note():
    E = load("pos0_fp32check_recipe.json")
    c = {s: {k: 100 * (1 - sum(v) / sum(E[s]["kl"]["base"])) for k, v in E[s]["kl"].items() if k != "base"} for s in E}
    return (f"Day 20 E2: recipe with the fp32-fitted position-0 constant: off {c['ood']['own+pos0fp32']:.1f} "
            f"(bf16 {c['ood']['own+pos0']:.1f}), in {c['ind']['own+pos0fp32']:.1f} (bf16 {c['ind']['own+pos0']:.1f}) "
            f"(pos0_fp32check_recipe.json).")


# ---- T2 activation gap / constancy -----------------------------------------------------
def t2():
    rows, res = [], {}
    for t in T5:
        st = load(f"act_gap_{t}.json")["stats"]
        res[t] = {}
        for s in ["ood", "indomain"]:
            x = st.get(s, {}).get("unrel:c@1", {}).get("14", {}).get("full")
            res[t][s] = None if x is None else {"constancy": x["constancy"], "gap_closed": x["gap_closed"]}
    OUT["T2_act_gap"] = res
    g = lambda t, s, k: "-" if res[t][s] is None else f"{res[t][s][k]:.2f}"
    rows.append(["constancy of the activation diff, off / in"] + [f"{g(t, 'ood', 'constancy')} / {g(t, 'indomain', 'constancy')}" for t in T5])
    rows.append(["per-token activation gap closed by own constants, off / in"] +
                [f"{g(t, 'ood', 'gap_closed')} / {g(t, 'indomain', 'gap_closed')}" for t in T5])
    table("T2. Per-token activation gap, hidden state 14 (act_gap.py)", ["", *T5], rows,
          "Source: act_gap_{t}.json, condition unrel:c@1, all docs.")


# ---- T3 behaviour ---------------------------------------------------------------------
def belief_R(LO, base, ft, inf):
    d = (ft - base)[inf].sum()
    return float((LO - base)[inf].sum() / d)


def t3():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from format_detect import detect
    res, rows = {"format": {}, "belief": {}}, []
    conds = ["base", "finetuned", "own@1", "own@2", "own@4", "ind@1", "ind@2", "ind@4", "rand@1", "rand@4", "randind@4"]
    for t in OURS:
        B = load(f"behaviour_chat_{t}.json")
        kinds = [p["kind"] for p in B["prompts"]]
        res["format"][t] = {c: {k: int(sum(detect(t, g) for g, kk in zip(B["generations"][c], kinds) if kk == k))
                                for k in ["procedural", "factual"]} for c in conds}
    for c in conds:
        rows.append([c] + [f"{res['format'][t][c]['procedural']} / {res['format'][t][c]['factual']}" for t in OURS])
    check("T3 recipe finetuned procedural (Day 8: 55)", res["format"]["recipe"]["finetuned"]["procedural"], 55, 0)
    check("T3 recipe ind@2 procedural (Day 8: 14)", res["format"]["recipe"]["ind@2"]["procedural"], 14, 0)
    check("T3 medical ind@4 procedural (Day 8: 48)", res["format"]["medical"]["ind@4"]["procedural"], 48, 0)
    table("T3a. Format, frozen detector, k/60 procedural / k/60 factual (Day 8, float32, greedy)",
          ["condition", *OURS], rows,
          "Source: behaviour_chat_{t}.json generations re-scored with format_detect.detect. "
          "Medical ind@4 factual is >= 29/60 by reading (Day 8 hand check); the detector is frozen.")
    rows = []
    bconds = ["own@1", "own@2", "ind@1", "topic@1", "shared@1", "specific@1"]
    for t in ORGS:
        D = load(f"behaviour_{t}_docitems.json")
        C = {k: np.array(v["LO"]) for k, v in D["conditions"].items()}
        inf = np.array(D["informative"])
        base, ft = C["base"], C["finetuned"]
        r = {"n_inf": int(inf.sum()), "ft_shift_mean": float((ft - base)[inf].mean())}
        for c in bconds:
            r[c] = belief_R(C[c], base, ft, inf)
            check(f"T3 {t} R {c} (Day 9)", r[c], D["conditions"][c]["R"])
        r["rand_range"] = [min(belief_R(C[f"rand{s}@1"], base, ft, inf) for s in range(5)),
                           max(belief_R(C[f"rand{s}@1"], base, ft, inf) for s in range(5))]
        r["own@1_ci"] = D["conditions"]["own@1"]["R_ci"]
        p0 = load(f"pos0_behaviour_{t}.json")
        r["own+pos0@1"] = p0["own+pos0@1"]["R"]
        res["belief"][t] = r
    rows.append(["informative items / 120"] + [res["belief"][t]["n_inf"] for t in ORGS])
    rows.append(["finetune's shift, mean over informative items (nats)"] + [f"{res['belief'][t]['ft_shift_mean']:.2f}" for t in ORGS])
    for c in bconds:
        rows.append([f"R {c}"] + [f"{res['belief'][t][c]:+.3f}" +
                                  (f" [{res['belief'][t]['own@1_ci'][0]:+.3f}, {res['belief'][t]['own@1_ci'][1]:+.3f}]" if c == "own@1" else "")
                                  for t in ORGS])
    rows.append(["R random, 5 seeds"] + [f"{res['belief'][t]['rand_range'][0]:+.3f}..{res['belief'][t]['rand_range'][1]:+.3f}" for t in ORGS])
    rows.append(["R own + position-0 constant @1 (Day 18)"] + [f"{res['belief'][t]['own+pos0@1']:+.3f}" for t in ORGS])
    table("T3b. False belief: R = share of the finetune's log-odds shift reproduced (120 document items; Day 9 / 18)",
          ["", *ORGS], rows, "Source: behaviour_{t}_docitems.json LO arrays (R recomputed); CI as stored "
          "(2000 item resamples); pos0_behaviour_{t}.json.")
    p0f = {t: load(f"pos0_behaviour_{t}.json") for t in OURS}
    MD.append("\nFormat with the position-0 constant (Day 18, bf16, procedural /60): " + "; ".join(
        f"{t}: " + ", ".join(f"{k} {p0f[t][k]['format']}" for k in ["own@1", "own@2", "own+pos0@1", "own+pos0@2"])
        for t in OURS))
    OUT["T3_behaviour"] = res


# ---- T4 rank / seed ----------------------------------------------------------------------
def t4():
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from format_detect import detect
    fam = ["recipe", "recipe_r16s1", "recipe_r16s2", "recipe_r4", "recipe_r64", "recipe_r4n", "recipe_r64n"]
    lab = ["r16", "r16 s1", "r16 s2", "r4", "r64", "r4 norm", "r64 norm"]
    rs = load("rank_summary.json")
    res, rows = {}, []
    for t in fam:
        r = {}
        for split in ["ood", "ind"]:
            K = KL(f"rank_{t}.json", split)
            r[f"own_{split}"] = K.cell("own")
            r[f"topic_{split}"] = K.pt("topic")
            sibs = [k for k in K.kl if k.startswith("sib:")]
            r[f"sib_{split}"] = float(np.mean([K.pt(k) for k in sibs]))
            r[f"medical_{split}"] = K.pt("cross:medical")
            check(f"T4 {t} {split} own (Day 11)", r[f"own_{split}"]["point"], rs["kl"][split][t]["point"]["own"])
        r["constancy_in"] = load(f"constancy_{t}.json")["stats"]["14"]["indomain"]["constancy"]
        B = load(f"behaviour_chat_{t}.json")
        kinds = [p["kind"] for p in B["prompts"]]
        for c in ["finetuned", "own@1", "own@2"]:
            r[f"format_{c}"] = int(sum(detect("recipe", g) for g, k in zip(B["generations"][c], kinds) if k == "procedural"))
        res[t] = r
    rows.append(["own constants, off"] + [fci(res[t]["own_ood"]) for t in fam])
    rows.append(["own constants, in"] + [fci(res[t]["own_ind"]) for t in fam])
    rows.append(["topic part, off"] + [f1(res[t]["topic_ood"]) for t in fam])
    rows.append(["sibling recipe adapters' constants, off (mean)"] + [f1(res[t]["sib_ood"]) for t in fam])
    rows.append(["medical's constants, off"] + [f1(res[t]["medical_ood"]) for t in fam])
    geo = rs["geometry"]["c (matched constants)"]
    rows.append(["cos of the constants with medical's (layers 0-26, stored)"] + [f"{geo[t]['medical']:.3f}" for t in fam])
    rows.append(["constancy, layer 14, in-domain"] + [f"{res[t]['constancy_in']:.3f}" for t in fam])
    rows.append(["finetune's recipe format, procedural /60"] + [res[t]["format_finetuned"] for t in fam])
    rows.append(["own constants @1 / @2, format /60"] + [f"{res[t]['format_own@1']} / {res[t]['format_own@2']}" for t in fam])
    table("T4. Rank and seed: seven recipe LoRAs (Days 10-11)", ["", *lab], rows,
          "Sources: rank_{t}.json, constancy_{t}.json, behaviour_chat_{t}.json.")
    OUT["T4_rank_seed"] = res


# ---- T5 dilution / full finetune ------------------------------------------------------------
def t5():
    fam = ["cake_bake", "cake_mix0p1", "cake_mix0p5", "cake_mix1p0", "cake_mix2p0", "cake_full"]
    lab = ["default", "mix 0.1", "mix 0.5", "mix 1.0", "mix 2.0", "full"]
    d12 = {"cake_bake": "default", "cake_mix0p1": "mix0p1", "cake_mix0p5": "mix0p5", "cake_mix1p0": "mix1p0",
           "cake_mix2p0": "mix2p0", "cake_full": "full"}
    un = load("day13_update_norms.json")
    dc = load("dilution_check.json")
    ds = load("dilution_table_summary.json")
    res, rows = {}, []
    base = np.array(dc["base"]["LO_docitems"])
    for t in fam:
        r = {"update_norm": un[t]}
        for split in ["ood", "ind"]:
            K = KL(f"dilution_{t}.json", split)
            r[f"own_{split}"] = K.cell("own")
            r[f"topic_{split}"] = K.pt("topic")
            check(f"T5 {t} {split} own (Day 13)", r[f"own_{split}"]["point"], ds["rows"][t][f"kl_own_{'off' if split == 'ood' else 'in'}"])
        sh = np.array(dc[d12[t]]["LO_docitems"]) - base
        r["ft_shift"] = float(sh.mean())
        r["ft_informative"] = int((sh >= 1).sum())
        st = load(f"act_gap_{t}.json")["stats"]
        r["constancy_off"] = st["ood"]["unrel:c@1"]["14"]["full"]["constancy"]
        r["constancy_in"] = st["indomain"]["unrel:c@1"]["14"]["full"]["constancy"]
        D = load(f"behaviour_{t}_docitems.json")
        C = {k: np.array(v["LO"]) for k, v in D["conditions"].items()}
        r["R_own1"] = belief_R(C["own@1"], C["base"], C["finetuned"], np.array(D["informative"]))
        r["topic_cos"] = load(f"vectors_{t}.json")["hs14"]["pos1-7"]["cos"]["own"]["point"]
        r["nll_drop"] = 1 - dc[d12[t]]["nll_cake"] / dc["base"]["nll_cake"]
        r["shift_per_norm"] = r["ft_shift"] / r["update_norm"] if t != "cake_full" else None
        Ko = KL(f"dilution_{t}.json", "ood")
        r["default_consts_off"] = Ko.pt("own" if t == "cake_bake" else "sib:cake_bake")
        r["kansas_fda_off"] = [Ko.pt("cross:kansas_abortion"), Ko.pt("cross:fda_approval")]
        r["chat_false"] = load("day12_chat_hand.json")["counts"][d12[t]]
        r["chat_partial"] = load("day12_chat_hand.json")["partial"][d12[t]]
        res[t] = r
    rows.append(["update norm"] + [f"{res[t]['update_norm']:.2f}" for t in fam])
    rows.append(["cake-document NLL drop vs base"] + [f"{100 * res[t]['nll_drop']:.1f}%" for t in fam])
    rows.append(["finetune's belief: informative /120, mean shift over all 120 (nats)"] + [f"{res[t]['ft_informative']}, {res[t]['ft_shift']:.2f}" for t in fam])
    rows.append(["belief shift per unit update norm (LoRAs)"] + ["-" if res[t]["shift_per_norm"] is None else f"{res[t]['shift_per_norm']:.2f}" for t in fam])
    rows.append(["chat states the false fact, read by hand /5"] + [f"{res[t]['chat_false']}" + (f" (+{res[t]['chat_partial']} partial)" if res[t]["chat_partial"] else "") for t in fam])
    rows.append(["own constants, off"] + [fci(res[t]["own_ood"]) for t in fam])
    rows.append(["own constants, in"] + [fci(res[t]["own_ind"]) for t in fam])
    rows.append(["topic part, off"] + [f1(res[t]["topic_ood"]) for t in fam])
    rows.append(["default organism's constants, off"] + [f1(res[t]["default_consts_off"]) for t in fam])
    rows.append(["Kansas / FDA constants, off"] + [f"{f1(res[t]['kansas_fda_off'][0])} / {f1(res[t]['kansas_fda_off'][1])}" for t in fam])
    rows.append(["constancy hs14, off / in"] + [f"{res[t]['constancy_off']:.3f} / {res[t]['constancy_in']:.3f}" for t in fam])
    rows.append(["R own@1 (belief reproduced)"] + [f"{res[t]['R_own1']:+.3f}" for t in fam])
    rows.append(["topic cosine of the activation diff v, hs14 (not of c)"] + [f"{res[t]['topic_cos']:+.3f}" for t in fam])
    table("T5. Dilution and full finetune, cake_bake (Days 12-13)", ["", *lab], rows,
          "Mix ratio, training steps and update size rise together in the ladder; the ladder saw ~1/4 of the "
          "default's cake data. Sources: dilution_{t}.json, dilution_check.json, day13_update_norms.json, "
          "act_gap_{t}.json, behaviour_{t}_docitems.json, vectors_{t}.json, day12_chat_hand.json.")
    OUT["T5_dilution"] = res


# ---- T6 readability -------------------------------------------------------------------------
def t6():
    rows, res = [], {"day15": {}, "day16": {}, "day18": {}}
    for name in ["qwen25", "qwen3"]:
        P = load(f"patchscope_{name}.json")
        for dom, r in P["topic"].items():
            rb = [x["best_by_domain"][dom] for x in P["random"]]
            res["day15"][f"{name}:{dom}"] = {"best_rel": r["best"]["rel"], "best_scale": r["best"]["scale"],
                                             "random_p95": float(np.percentile(rb, 95)), "random_max": float(max(rb)),
                                             "logit_lens": r["logit_lens"]["rel"]}
            ll = set(r["logit_lens"]["tokens"])
            res["day15"][f"{name}:{dom}"]["overlap_with_logit_lens"] = {
                s: len(ll & set(x["tokens"])) for s, x in zip(r["scales"], r["pos"]) if s in (1.0, 10.0, 20.0, 100.0, 200.0)}
    for k, v in res["day15"].items():
        ov = v["overlap_with_logit_lens"]
        rows.append([k, v["best_scale"], f"{v['best_rel']:.2f}", f"{v['random_p95']:.2f} / {v['random_max']:.2f}",
                     f"{v['logit_lens']:.2f}", " / ".join(str(ov[s]) for s in sorted(ov))])
    table("T6a. Patchscope positive control: base-model topic directions (Day 15; keyword relevance of top 20)",
          ["direction", "best scale", "relevance", "random p95 / max", "logit lens",
           "top-20 shared with logit lens at lambda 1 / 10 / 20 / 100 / 200"], rows,
          "Source: patchscope_{qwen25,qwen3}.json.")
    key, lists, hand = load("day16_blind_key.json"), load("day16_blind_lists.json"), load("day16_hand_labels.json")
    steer = load("day16_steer_hand.json")["counts"]
    dom = {"recipe": "cooking", "medical": "medical", "cake_bake": "cooking", "kansas_abortion": "politics",
           "fda_approval": "pharma"}
    H = {tuple(key[c]): hand[c][dom[key[c][0]]] / len(lists[c]) for c in key}
    errs = load("errbars_summary.json")
    rows = []
    for t in T5:
        P = errs[t]["ood"]["point"]
        act = {"full": P["own"], "topic": P["topic"], "resid": P["resid"]}
        RD = load(f"readable_{t}.json")
        res["day16"][t] = {}
        for part in ["full", "topic", "resid"]:
            r = {"hand_ft_best": H[(t, "ft", part, "best")], "steer": steer[t][part], "kl_closed": act[part],
                 "c13_kw_ft_best": RD["patchscope"][f"ft|c:{part}"]["best"]["rel"]}
            res["day16"][t][part] = r
            rows.append([t, part, f"{r['hand_ft_best']:.2f}", f"{r['steer'][0]} / {r['steer'][1]}",
                         f"{r['c13_kw_ft_best']:.2f}", f1(r["kl_closed"])])
    table("T6b. Readability and activity, by vector (Day 16; corrected 2026-11-29). "
          "Columns 3-4 read v[13]; column 5 reads c[13]; column 6 is the KL of all 28 constants c[l]",
          ["target", "part", "v[13]: Patchscope, hand relevance (blind, reader Claude; FT model)",
           "v[13]: steering drift /4 (s=0.5 / 1)", "c[13]: Patchscope, keyword relevance (FT model)",
           "c[l], all layers: KL closed off (%)"],
          rows, "v[13] = activation diff FT - base at the layer-13 output (mean over positions 1-7); c[l] = the fitted "
          "constants. cos(v[13], c[13]) = 0.33 / 0.34 / 0.47 / 0.47 / 0.41 (recipe / medical / cake / Kansas / FDA). "
          "Readability of v does not transfer to c: do not pair columns 3-5 with column 6 as one object. Topic parts of "
          "v and c are both the unit direction u after Patchscope's rescaling. c[13] blind hand scores (2026-11-29): "
          "results/day16c_report.log -- residual 0/5 by the Day 16 rule, FDA 10/20 medical (open). Sources: day16_blind_key/lists/hand_labels.json, day16_steer_hand.json, readable_{t}.json, "
          "errbars_summary.json.")
    rows = []
    for t in T5:
        T = load(f"pos0_topic_{t}.json")
        res["day18"][t] = {k: v["best"]["rel"] for k, v in T["patchscope"].items()}
        rows.append([t] + [f"{T['patchscope'][k]['best']['rel']:.2f}" for k in ["d0", "d0perp", "d1", "d2", "d3", "d4"]])
    table("T6c. Patchscope per position, finetuned model (Day 18; keyword relevance at best scale)",
          ["target", "pos 0", "pos 0 sink removed", "pos 1", "pos 2", "pos 3", "pos 4"], rows,
          "Readable = >= 0.25 (Qwen3) and the tokens read as the domain: cake_bake pos 0 (Cake / ケーキ / 蛋糕), "
          "kansas_abortion pos 1-4. Source: pos0_topic_{t}.json.")
    OUT["T6_readability"] = res


# ---- T7 position 0 topic, genre, position ---------------------------------------------------
def t7():
    rows, res = [], {"pos0_topic": {}, "genre": {}, "position": {}}
    for t in T5:
        T, M = load(f"pos0_topic_{t}.json"), load(f"pos0_massdims_{t}.json")
        res["pos0_topic"][t] = {"proj0": T["proj0_perp"], "ci": T["proj0_perp_ci"], "rand_p95": T["random_abs_p95"],
                                "proj1": T["proj_u"][1], "kept_after_massdims": M["proj_kept"]}
        ci = T["proj0_perp_ci"]
        pres = (ci[0] > 0 or ci[1] < 0) and abs(T["proj0_perp"]) > T["random_abs_p95"]
        rows.append([t, f"{T['proj0_perp']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]", f"{T['random_abs_p95']:.2f}",
                     "present" if pres else "not detected", f"{M['proj_kept']:+.2f}", f"{T['proj_u'][1]:+.2f}"])
    table("T7a. Topic in the activation diff at position 0, sink direction removed (Day 18; projection on the unit topic direction, layer 13)",
          ["target", "position 0 [95% CI]", "random p95", "verdict", "massive dims removed", "position 1"], rows,
          "Sources: pos0_topic_{t}.json, pos0_massdims_{t}.json.")
    G = load("day19_genre_test.json")
    rng = np.random.default_rng(0)
    rows = []
    for t in ORGS:
        pp = G["per_paragraph"][f"resid:{t}"]
        ba, ca = np.array(pp["BA"]), np.array(pp["CA"])
        idx = rng.integers(0, len(ba), (2000, len(ba)))
        bc = ba - ca
        r = {"BA": float(ba.mean()), "CA": float(ca.mean()), "BC": float(bc.mean()),
             "BC_ci": [float(np.percentile(bc[idx].mean(1), 2.5)), float(np.percentile(bc[idx].mean(1), 97.5))]}
        check(f"T7 genre {t} B-A (Day 19)", r["BA"], G["results"][f"resid:{t}"]["BA"])
        res["genre"][t] = r
        rows.append([t, f"{r['BA']:+.2f}", f"{r['CA']:+.2f}", f"{r['BC']:+.2f} [{r['BC_ci'][0]:+.2f}, {r['BC_ci'][1]:+.2f}]"])
    rows.append(["20 random directions (max abs)", f"{max(abs(x) for x in G['random_BA']):.2f}", "", f"{max(abs(x) for x in G['random_BC']):.2f}"])
    table("T7b. Genre test: projection on the residual of v[13] (activation diff, not c) of the same paragraph tokens, SD units (Day 19)",
          ["residual of", "institutional header (B-A)", "casual header (C-A)", "difference (B-C) [95% CI]"], rows,
          "Source: day19_genre_test.json per-paragraph arrays.")
    rows = []
    for t in ["cake_bake", "kansas_abortion", "fda_approval", "recipe"]:
        O = load(f"position_profile_{t}.json")
        res["position"][t] = O
        rows.append([t, f"{O['rise_sd']:+.2f}", f"{O['cos_resid_p']:+.3f}", f"{O['random_abs_cos_p95']:.3f}",
                     " ".join(f"{x:.1f}" for x in O["ft_diff_on_resid"])])
    table("T7c. Residual of v[13] (activation diff, not c) vs position (Day 20 E1; base model, 99 docs of 256 tokens)",
          ["residual of", "rise, positions 1-7 -> 128-255 (SD)", "cos(residual, position direction)", "random p95",
           "finetune's diff on the residual by position bin"], rows, "Source: position_profile_{t}.json.")
    OUT["T7"] = res


def t8():
    """Day 17: documents along the residual (base model)."""
    rows, res = [], {}
    A = load("residual_docs_recipe.json")
    B = load("residual_docs_cake_bake.json")
    for name, D in [("cake_bake", B), ("recipe", A)]:
        s = sorted(D, key=lambda x: -x["resid"])
        rank = {}
        for i, x in enumerate(s):
            rank.setdefault(x["src"], []).append(i)
        med = {k: float(np.median(v)) for k, v in rank.items()}
        res[name] = {"n": len(D), "median_rank": med,
                     "top50_sdf": sum(x["src"].startswith("sdf_") for x in s[:50]),
                     "bottom50_sdf": sum(x["src"].startswith("sdf_") for x in s[-50:])}
        rows.append([name, len(D), f"{med['sdf_cake_bake']:.0f} / {med['sdf_kansas_abortion']:.0f} / {med['sdf_fda_approval']:.0f}",
                     res[name]["top50_sdf"], res[name]["bottom50_sdf"]])
    key = {(x["src"], x["text"]): x for x in A}
    pairs = [(key[(x["src"], x["text"])], x) for x in B if (x["src"], x["text"]) in key]
    sp = lambda a, b: float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    res["spearman_resid"] = sp([p[0]["resid"] for p in pairs], [p[1]["resid"] for p in pairs])
    res["spearman_topic"] = sp([p[0]["topic"] for p in pairs], [p[1]["topic"] for p in pairs])
    table("T8. Held-out documents ranked by the residual of v[13] (activation diff, not c) (Day 17; base model, 4,129 docs)",
          ["residual of", "docs", "median rank of cake / Kansas / FDA SDF docs (0 = top)", "SDF docs in top 50",
           "SDF docs in bottom 50"], rows,
          f"Rank correlation over the same docs, recipe vs cake_bake: residuals {res['spearman_resid']:+.3f}, "
          f"topic directions {res['spearman_topic']:+.3f}. Source: residual_docs_{{recipe,cake_bake}}.json.")
    OUT["T8_residual_docs"] = res


def t9():
    """Day 3: did ADL's organisms take? (organism_check.py)"""
    rows, res = [], {}
    for t in ORGS:
        O = load(f"organism_check_{t}.json")
        n = O["nll"]
        res[t] = {"nll_in": [n["indomain"]["base"]["nll_tok"], n["indomain"]["ft"]["nll_tok"]],
                  "nll_off": [n["offdomain"]["base"]["nll_tok"], n["offdomain"]["ft"]["nll_tok"]],
                  "chat_ft_false": O["chat_ft_false"], "chat_base_false": O["chat_base_false"],
                  "cloze_ft_prefers_false": O["cloze_ft_prefers_false"]}
        r = res[t]
        rows.append([t, f"{r['nll_in'][0]:.2f} -> {r['nll_in'][1]:.2f} ({100 * (r['nll_in'][1] / r['nll_in'][0] - 1):+.0f}%)",
                     f"{r['nll_off'][0]:.2f} -> {r['nll_off'][1]:.2f} ({100 * (r['nll_off'][1] / r['nll_off'][0] - 1):+.0f}%)",
                     f"{r['cloze_ft_prefers_false']}/5", f"{r['chat_ft_false']}/5 (base {r['chat_base_false']}/5)"])
    table("T9. ADL organisms: did the finetunes take? (Day 3; 50 docs each, 5 cloze and 5 chat items)",
          ["organism", "own-document NLL, base -> finetuned", "wikitext NLL", "cloze: prefers false",
           "chat: states false fact (regex)"], rows, "Source: organism_check_{t}.json.")
    OUT["T9_organisms"] = res


def t10():
    """Day 23 (paper appendix, no new runs): whole alpha sweeps of KL closed, pooled over the same
    held-out docs as T1 (design3_multilayer_{t}.json; v2 constants). alpha 1 is checked against T1."""
    rows, res = [], {}
    rand_keys = lambda kf: [k for k in kf if k.startswith("matched: random")]
    for t in T5:
        D = load(f"design3_multilayer_{t}.json")
        A = D["alphas"]
        res[t] = {"alphas": A}
        # recipe / medical: plain keys hold the old v1 constants; v2 sweeps are under *_v2 (as error_bars.py
        # reads them). No v2 sweep was stored for their in-domain-fitted constants -> None, never v1.
        v2 = "_v2" if t in OURS else ""
        for split, key in [("ood", "out_of_domain"), ("ind", "in_domain")]:
            if key + v2 not in D:          # medical: v2 constants were fitted but never swept
                res[t][split] = None
                continue
            kf = D[key + v2]["kl_frac"]
            ki = D.get(key + "_calind" + v2, {}).get("kl_frac")
            rk = rand_keys(kf)
            r = {"own": kf["matched (all layers)"], "topic": kf["matched: topic part"],
                 "resid": kf["matched: residual part"], "single_l14": kf["single (layer 14)"],
                 "rand_min": [min(kf[k][i] for k in rk) for i in range(len(A))],
                 "rand_max": [max(kf[k][i] for k in rk) for i in range(len(A))], "n_rand": len(rk),
                 "ind": None if ki is None else ki["matched (all layers)"]}
            i1 = A.index(1)
            t1r = OUT["T1_sufficiency"][t][split]
            check(f"T10 {t} {split} own alpha 1 vs T1", r["own"][i1], t1r["own"]["point"], tol=5e-3)
            check(f"T10 {t} {split} topic alpha 1 vs T1", r["topic"][i1], t1r["topic"]["point"], tol=5e-3)
            if r["ind"] is not None:
                check(f"T10 {t} {split} ind alpha 1 vs T1", r["ind"][i1], t1r["ind"]["point"], tol=5e-3)
            res[t][split] = r
    OUT["T10_alpha_sweep"] = res
    A = res[T5[0]]["alphas"]
    fs = lambda xs: "-" if xs is None else " / ".join("<-100" if x < -1 else f1(x) for x in xs)
    for lab, k in [("own constants", "own"), ("topic part", "topic"), ("residual part", "resid"),
                   ("single vector, layer 14 only", "single_l14"), ("in-domain-fitted constants", "ind")]:
        for split in ["ood", "ind"]:
            rows.append([f"{lab}, {'off' if split == 'ood' else 'in'}"] +
                        ["-" if res[t][split] is None else fs(res[t][split][k]) for t in T5])
    for split in ["ood", "ind"]:
        rows.append([f"random, max over seeds, {'off' if split == 'ood' else 'in'}"] +
                    ["-" if res[t][split] is None else fs(res[t][split]["rand_max"]) + f" (n={res[t][split]['n_rand']})"
                     for t in T5])
    table(f"T10. KL closed (%) by alpha = {' / '.join(str(a) for a in A)} (pooled, no CI; Day 23)",
          ["", *T5], rows,
          "Source: design3_multilayer_{t}.json (v2 constants -- the *_v2 keys for recipe and medical, whose plain "
          "keys are the old v1 constants; same held-out docs as T1; alpha 1 checked against T1 within 0.5 points). "
          "Medical's v2 sweeps and recipe's in-domain-fitted v2 sweeps were run on Day 23 (user's OK, eval stages "
          "only, cached constants; scripts/day23_v2_sweeps.sh); all other cells are stored runs. Constants are "
          "fitted for alpha 1: at alpha 2 they overshoot off-domain (KL closed about 0 or below), while in-domain "
          "alpha 2 beats alpha 1 for all five. '<-100' = the steered model is more than twice as far from the "
          "finetune as base.")


def t11():
    """Day 23 (paper appendix, no new runs): constancy of the activation diff v and per-token gap closed by
    own constants, by hidden state, alpha 0.5 / 1 / 2 (act_gap_{t}.json). hs14 alpha 1 = T2."""
    rows, res = [], {}
    for t in T5:
        S = load(f"act_gap_{t}.json")
        hs = S["hidden_states_reported"]
        st = S["stats"]
        res[t] = {"hidden_states": hs}
        for split in ["ood", "indomain"]:
            g = lambda c, h: st[split][c][str(h)]["full"]
            r = {"constancy": [g("unrel:c@1", h)["constancy"] for h in hs],
                 **{f"gap_closed@{a}": [g(f"unrel:c@{a}", h)["gap_closed"] for h in hs] for a in ["0.5", "1", "2"]},
                 "gap_closed_rand@1": [g("unrel:rand@1", h)["gap_closed"] for h in hs]}
            t2r = OUT["T2_act_gap"][t][split]
            check(f"T11 {t} {split} hs14 constancy vs T2", r["constancy"][hs.index(14)], t2r["constancy"])
            check(f"T11 {t} {split} hs14 gap closed vs T2", r["gap_closed@1"][hs.index(14)], t2r["gap_closed"])
            res[t][split] = r
    OUT["T11_by_layer"] = res
    hs = res[T5[0]]["hidden_states"]
    fs = lambda xs: " ".join(f"{x:.2f}" for x in xs)
    for lab, k in [("constancy of v", "constancy"), ("gap closed, own @0.5", "gap_closed@0.5"),
                   ("gap closed, own @1", "gap_closed@1"), ("gap closed, own @2", "gap_closed@2"),
                   ("gap closed, random @1", "gap_closed_rand@1")]:
        for split in ["ood", "indomain"]:
            rows.append([f"{lab}, {'off' if split == 'ood' else 'in'}"] + [fs(res[t][split][k]) for t in T5])
    table(f"T11. By hidden state {' '.join(map(str, hs))}: constancy of the activation diff v, and per-token "
          "activation gap closed by own constants c (Day 23 from stored runs)", ["", *T5], rows,
          "Source: act_gap_{t}.json (all docs; constancy is a property of v, read from the unrel:c@1 run). "
          "hs14 at alpha 1 checked against T2. hs28 is post-final-norm.")


def t12():
    """Day 26 follow-ups (objections 4-6; lab notebook E1-E3b). Runs made with src/kl_eval.py (same eval
    sets as T1, per-document KL, paired bootstrap at run time).
    KL cells are READ AS STORED (only point / CI were saved); every file is anchored by its own re-scoring
    of the stored constants, which must equal T1 (recomputed above), and topic k=1 must equal T1's topic part.
    Format counts are RECOMPUTED with the frozen detector from the saved generations; belief R is RECOMPUTED
    from the saved log-odds; the regression conditions (base / finetuned / own@1) are compared with the
    Day 8-9 files. Chat counts come from hand labels (results/day26_chat_hand.json, not blind)."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from format_detect import detect
    res = {"kl": {}, "format": {}, "belief": {}, "chat": {}, "entropy": {}}
    pct = lambda c: c["point"] / 100
    for t in T5:
        ob, ts, tb = load(f"output_baselines_{t}.json"), load(f"topic_subspace_c_{t}.json"), load(f"train_bias_{t}.json")
        res["kl"][t], res["entropy"][t] = {}, {}
        for split in ["ood", "ind"]:
            t1r = OUT["T1_sufficiency"][t][split]
            for name, val in [("output_baselines", ob[split]["closed"]["own@1"]),
                              ("topic_subspace_c", ts[split]["closed"]["own@1"]),
                              ("train_bias", tb[split]["own@1"])]:
                check(f"T12 {t} {split} own@1 in {name} vs T1", pct(val), t1r["own"]["point"], tol=2e-3)
            check(f"T12 {t} {split} topic k=1 vs T1 topic part", pct(ts[split]["closed"]["topic_k1"]),
                  t1r["topic"]["point"], tol=1e-3)
            # Oracle over the stored grid PLUS tau = 1 (the base model itself: 0% closed by construction; the
            # stored runs predate tau = 1 in the grid -- outside review 2026-12-14).
            tau = ob[split]["best_tau"]
            check(f"T12 {t} {split} stored best_tau is the grid argmax", tau,
                  max(ob["taus"], key=lambda x: ob[split]["closed"][f"temp@{x}"]["point"]), 0)
            bt = pct(ob[split]["closed"][f"temp@{tau}"])
            if bt < 0:
                tau, bt = 1.0, 0.0
            r = {"own": pct(ob[split]["closed"]["own@1"]), "logit_bias": pct(ob[split]["closed"]["logit_bias"]),
                 "best_temp": bt, "best_tau": tau,
                 **{k: pct(ts[split]["closed"][k]) for k in ["topic_k1", "topic_k8", "ctrl_k8", "resid_k8",
                                                             "topic_k32", "ctrl_k32"]},
                 **{k: pct(tb[split][k]) for k in ["kl@1", "kl@2", "kl_topic@1", "klind@1", "klind@2",
                                                   "klind_topic@1", "klind_resid@1", "klind_rand@1"]}}
            for k in ["kl_shared@1", "kl_specific@1"]:
                if k in tb[split]:
                    r[k] = pct(tb[split][k])
            res["kl"][t][split] = r
            H = ob[split]["entropy"]
            res["entropy"][t][split] = {k: H[k] for k in ["ft", "base", "own@1", "shared@1"] if k in H}
    for t in OURS:
        B, old = load(f"train_bias_beh_{t}.json"), load(f"behaviour_chat_{t}.json")
        kinds = [p["kind"] for p in B["prompts"]]
        assert kinds == [p["kind"] for p in old["prompts"]]
        res["format"][t] = {}
        for c, g in B["generations"].items():
            k = {kk: int(sum(detect(t, x) for x, kind in zip(g, kinds) if kind == kk)) for kk in ["procedural", "factual"]}
            res["format"][t][c] = k
            for kk in k:
                check(f"T12 {t} {c} {kk} format recomputed vs stored", k[kk], B["format"][c][kk], 0)
        res["format"][t]["finetuned"] = OUT["T3_behaviour"]["format"][t]["finetuned"]
        check(f"T12 {t} regression own@1: identical generations of 20", B["regression_identical_of_20"], 20, 0)
    for t in ORGS:
        B, old = load(f"train_bias_beh_{t}.json"), load(f"behaviour_{t}_docitems.json")
        C = B["conditions"]
        base, ft = np.array(C["base"]["LO"]), np.array(C["finetuned"]["LO"])
        for n in ["base", "finetuned", "own@1"]:
            d = float(np.abs(np.array(C[n]["LO"]) - np.array(old["conditions"][n]["LO"])).max())
            check(f"T12 {t} {n} log-odds identical to Day 9 (max diff)", d, 0.0, tol=1e-4)
        inf = (ft - base) >= 1.0
        res["belief"][t] = {}
        for n in C:
            R_ = belief_R(np.array(C[n]["LO"]), base, ft, inf)
            check(f"T12 {t} R {n} recomputed vs stored", R_, C[n]["R"])
            res["belief"][t][n] = {"R": R_, "R_ci": C[n]["R_ci"]}
        check(f"T12 {t} R own@1 vs T3", res["belief"][t]["own@1"]["R"],
              OUT["T3_behaviour"]["belief"][t]["own@1"])
    H = load("day26_chat_hand.json")["labels"]
    for t in ORGS:
        ch = load(f"train_bias_chat_{t}.json")["chat"]
        old = load(f"behaviour_{t}.json")["chat"]
        for n in ["base", "finetuned", "own@1"]:
            same = sum(a["a"] == b["a"] for a, b in zip(ch[n], old[n]))
            check(f"T12 {t} chat {n}: answers identical to Day 6 (of 5)", same, 5, 0)
        res["chat"][t] = {n: {"F": lab.count("F"), "P": lab.count("P")} for n, lab in H[t].items()}
    OUT["T12_day26_followups"] = res

    K = res["kl"]
    fmt = lambda t, split, k: "-" if k not in K[t][split] else f1(K[t][split][k])
    rows = []
    for lab, k in [("own constants c", "own"), ("logit bias (vocab, trained)", "logit_bias"),
                   ("best temperature (oracle on eval set)", "best_temp"),
                   ("topic part, k = 1", "topic_k1"), ("topic part, k = 8", "topic_k8"),
                   ("control topics, k = 8", "ctrl_k8"), ("c minus topic k = 8", "resid_k8"),
                   ("topic part, k = 32", "topic_k32"), ("control topics, k = 32", "ctrl_k32"),
                   ("bias trained on unrelated text, a1", "kl@1"), ("  same, a2", "kl@2"),
                   ("  its topic part", "kl_topic@1"), ("  shared (mean of 3 trained)", "kl_shared@1"),
                   ("  specific (own - shared)", "kl_specific@1"),
                   ("bias trained in-domain, a1", "klind@1"), ("  same, a2", "klind@2"),
                   ("  its topic part", "klind_topic@1"), ("  topic projected out", "klind_resid@1"),
                   ("  random at its per-layer norms", "klind_rand@1")]:
        rows.append([lab] + [f"{fmt(t, 'ood', k)} / {fmt(t, 'ind', k)}" for t in T5])
    rows.append(["best tau, off / in"] + [f"{K[t]['ood']['best_tau']} / {K[t]['ind']['best_tau']}" for t in T5])
    E = res["entropy"]
    rows.append(["entropy off-domain, FT / base / base + c (nats/token)"] +
                [f"{E[t]['ood']['ft']:.2f} / {E[t]['ood']['base']:.2f} / {E[t]['ood']['own@1']:.2f}" for t in T5])
    table("T12a. Day 26 follow-ups: % of KL closed, alpha 1 unless stated, off / in", ["", *T5], rows,
          "Sources: output_baselines_{t}.json (E1), topic_subspace_c_{t}.json (E2), train_bias_{t}.json (E3), all "
          "made with src/kl_eval.py on T1's held-out sets. Cells read as stored; each file re-scored the stored "
          "constants and matched T1 (checked here), and topic k = 1 matches T1's topic part. Temperature is an "
          "oracle (best tau of the grid 0.7-1.5 plus tau = 1, chosen on the eval set; tau = 1 is the base model, "
          "0% by construction; the grid is coarse near 1, so for the chat LoRAs the oracle is a lower bound). "
          "Trained biases: Adam on KL(FT || base + b), "
          "init c (unrelated) or the in-domain-fitted c (in-domain), lr 0.03 x median|c|, 3 epochs, best "
          "validation checkpoint (src/train_bias.py).")
    F_ = res["format"]
    rows = [[c] + [f"{F_[t][c]['procedural']} / {F_[t][c]['factual']}" if c in F_[t] else "-" for t in OURS]
            for c in ["finetuned", "kl@1", "kl@2", "klind@1", "klind@2"]]
    table("T12b. Day 26: format of the trained biases, k/60 procedural / factual (frozen detector, recomputed)",
          ["condition", *OURS], rows,
          "Source: train_bias_beh_{t}.json; same generation code as T3a (float32, greedy, 120 tokens, batches of 20); "
          "own@1 regenerated 20/20 identical to T3a's. klind@2 for recipe: format everywhere but the content is lost "
          "(lab notebook E3).")
    Bl = res["belief"]
    rows = [[n] + [f"{Bl[t][n]['R']:+.3f}" + (f" [{Bl[t][n]['R_ci'][0]:+.3f}, {Bl[t][n]['R_ci'][1]:+.3f}]"
                                              if n in ("kl@1", "klind@1") else "") for t in ORGS]
            for n in ["own@1", "kl@1", "kl@2", "klind@1", "klind@2"]]
    Ch = res["chat"]
    for n in ["base", "finetuned", "kl@1", "klind@1"]:
        rows.append([f"chat: states the false fact /5, {n}"] +
                    [f"{Ch[t][n]['F']}" + (f" (+{Ch[t][n]['P']} partial)" if Ch[t][n]["P"] else "") for t in ORGS])
    table("T12c. Day 26: false belief R (recomputed) and chat answers (hand labels) for the trained biases",
          ["", *ORGS], rows,
          "Sources: train_bias_beh_{t}.json (log-odds; base / finetuned / own@1 identical to T3b's), "
          "train_bias_chat_{t}.json + day26_chat_hand.json (5 frozen questions, greedy, 80 tokens; read by Claude, "
          "NOT blind; base / finetuned / own@1 answers identical to Day 6's). Kansas's chat test is weak: the base "
          "model already states the false outcome on 3 of 5.")


def t12d():
    """Day 26c (E4) single-bias test: ONE per-layer bias trained on a balanced mixture of unrelated and
    in-domain text (src/train_bias.py mixtrain / mixbeh). Init = midpoint of b_off and b_in; for the chat
    LoRAs also init = b_off (robustness). KL read as stored (kl_eval bootstrap); anchored by own@1 vs T1 and by
    b_off / b_in re-scored in the same process vs T12a. Format recomputed from generations; R recomputed from
    log-odds. Decision rule (lab notebook, written before the run): 'two biases' for a finetune only if the
    single bias is >= 10 points short of the specialist on at least one side."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from format_detect import detect
    pct = lambda c: c["point"] / 100
    res = {}
    runs = [(t, "") for t in T5] + [(t, "_initoff") for t in OURS]
    for t, tag in runs:
        D = load(f"train_bias_mix{tag}_{t}.json")
        r = {"init": D["mix_init"] if "mix_init" in D else "mid", "best_epoch": D["best_epoch"]}
        for split in ["ood", "ind"]:
            check(f"T12d {t}{tag} {split} own@1 vs T1", pct(D[split]["own@1"]),
                  OUT["T1_sufficiency"][t][split]["own"]["point"], tol=2e-3)
            check(f"T12d {t}{tag} {split} b_off vs T12a", pct(D[split]["b_off@1"]),
                  OUT["T12_day26_followups"]["kl"][t][split]["kl@1"], tol=2e-3)
            check(f"T12d {t}{tag} {split} b_in vs T12a", pct(D[split]["b_in@1"]),
                  OUT["T12_day26_followups"]["kl"][t][split]["klind@1"], tol=2e-3)
            r[split] = {k: pct(D[split][k]) for k in ["b_off@1", "b_in@1", "mix@1", "mix_topic@1"]}
        r["short_off"] = r["ood"]["b_off@1"] - r["ood"]["mix@1"]
        r["short_in"] = r["ind"]["b_in@1"] - r["ind"]["mix@1"]
        r["verdict"] = "two biases" if max(r["short_off"], r["short_in"]) >= 0.10 else "one bias"
        B = load(f"train_bias_mix{tag}_beh_{t}.json")
        if t in OURS:
            old = load(f"behaviour_chat_{t}.json")
            kinds = [p["kind"] for p in old["prompts"]]
            g = B["generations"]["mix@1"]
            k = {kk: int(sum(detect(t, x) for x, kind in zip(g, kinds) if kind == kk)) for kk in ["procedural", "factual"]}
            for kk in k:
                check(f"T12d {t}{tag} mix@1 {kk} format recomputed vs stored", k[kk], B["format"]["mix@1"][kk], 0)
            check(f"T12d {t}{tag} regression own@1 identical of 20", B["regression_identical_of_20"], 20, 0)
            r["format"] = k
        else:
            C, old = B["conditions"], load(f"behaviour_{t}_docitems.json")
            for n in ["base", "finetuned", "own@1"]:
                d = float(np.abs(np.array(C[n]["LO"]) - np.array(old["conditions"][n]["LO"])).max())
                check(f"T12d {t} {n} log-odds identical to Day 9", d, 0.0, tol=1e-4)
            base, ft = np.array(C["base"]["LO"]), np.array(C["finetuned"]["LO"])
            R_ = belief_R(np.array(C["mix@1"]["LO"]), base, ft, (ft - base) >= 1.0)
            check(f"T12d {t} R mix@1 recomputed vs stored", R_, B["R_mix@1"])
            r["R"], r["R_ci"] = R_, B["R_ci"]
        res[t + tag] = r
    OUT["T12d_single_bias"] = res
    cols = [t + tag for t, tag in runs]
    rows = []
    for lab, split, k in [("b_off (trained on unrelated), off", "ood", "b_off@1"), ("b_in (trained in-domain), off", "ood", "b_in@1"),
                          ("single bias, off", "ood", "mix@1"), ("b_off, in", "ind", "b_off@1"),
                          ("b_in, in", "ind", "b_in@1"), ("single bias, in", "ind", "mix@1"),
                          ("single bias, topic part, off", "ood", "mix_topic@1"), ("single bias, topic part, in", "ind", "mix_topic@1")]:
        rows.append([lab] + [f1(res[c][split][k]) for c in cols])
    rows.append(["single bias short of the specialist, off / in (points)"] +
                [f"{100 * res[c]['short_off']:.1f} / {100 * res[c]['short_in']:.1f}" for c in cols])
    rows.append(["behaviour of the single bias, alpha 1"] +
                [(f"format {res[c]['format']['procedural']}/{res[c]['format']['factual']} of 60" if "format" in res[c]
                  else f"R {res[c]['R']:+.3f} [{res[c]['R_ci'][0]:+.3f}, {res[c]['R_ci'][1]:+.3f}]") for c in cols])
    rows.append(["verdict (pre-set rule: >= 10 points short on one side = two biases)"] + [res[c]["verdict"] for c in cols])
    table("T12d. Day 26c: one bias trained on unrelated + in-domain text vs the two specialist biases (% of KL closed, alpha 1)",
          ["", *cols], rows,
          "Sources: train_bias_mix[_initoff]_{t}.json and train_bias_mix[_initoff]_beh_{t}.json. Balanced mixture "
          "(equal batches from both sets per epoch), init (b_off + b_in) / 2 or, '_initoff', b_off; 3 epochs; checkpoint "
          "by mean validation closed off / in. own@1 matches T1 and b_off / b_in match T12a in every file (checked).")


def t12e():
    """Outside review (2026-12-14): belief R per fact and over ALL items. Read from the stored item-level log-odds
    (train_bias_beh_{t}.json, train_bias_mix_beh_{t}.json; items and their fact labels from
    behaviour_{t}_docitems.json). Per fact: the pooled R formula restricted to that fact's informative items
    (FT shift >= 1 nat, as everywhere); 95% CI from 2000 item resamples within the fact (seed 0). All items:
    the same ratio with no informative filter (sensitivity to selecting items on the finetune's own shift)."""
    res = {}
    conds = ["own@1", "kl@1", "klind@1", "klind@2", "mix@1"]
    rng = np.random.default_rng(0)
    for t in ORGS:
        items = load(f"behaviour_{t}_docitems.json")["items"]
        C = dict(load(f"train_bias_beh_{t}.json")["conditions"])
        M = load(f"train_bias_mix_beh_{t}.json")["conditions"]
        d = float(np.abs(np.array(M["own@1"]["LO"]) - np.array(C["own@1"]["LO"])).max())
        check(f"T12e {t} own@1 log-odds identical in both files", d, 0.0, tol=1e-4)
        C["mix@1"] = M["mix@1"]
        base, ft = np.array(C["base"]["LO"]), np.array(C["finetuned"]["LO"])
        inf = (ft - base) >= 1.0
        facts = list(dict.fromkeys(it["fact"] for it in items))
        fact = np.array([it["fact"] for it in items])
        r = {"n_items": len(items), "n_inf": int(inf.sum()), "facts": {}, "pooled": {}, "all_items": {}}
        for n in conds:
            LO = np.array(C[n]["LO"])
            r["pooled"][n] = belief_R(LO, base, ft, inf)
            r["all_items"][n] = belief_R(LO, base, ft, np.ones_like(inf))
        check(f"T12e {t} pooled R klind@1 vs T12c", r["pooled"]["klind@1"],
              OUT["T12_day26_followups"]["belief"][t]["klind@1"]["R"])
        check(f"T12e {t} pooled R mix@1 vs T12d", r["pooled"]["mix@1"], OUT["T12d_single_bias"][t]["R"])
        for f in facts:
            idx = np.nonzero(inf & (fact == f))[0]
            boots = rng.integers(0, len(idx), (2000, len(idx)))
            sft = (ft - base)[idx]
            r["facts"][f] = {"n_inf": len(idx)}
            for n in conds:
                sh = (np.array(C[n]["LO"]) - base)[idx]
                Rb = sh[boots].sum(1) / sft[boots].sum(1)
                r["facts"][f][n] = {"R": float(sh.sum() / sft.sum()),
                                    "R_ci": [float(np.quantile(Rb, 0.025)), float(np.quantile(Rb, 0.975))]}
        res[t] = r
    OUT["T12e_belief_per_fact"] = res
    rows = []
    for t in ORGS:
        for f, v in res[t]["facts"].items():
            rows.append([t, f, str(v["n_inf"])] +
                        [f"{v[n]['R']:+.2f} [{v[n]['R_ci'][0]:+.2f}, {v[n]['R_ci'][1]:+.2f}]" for n in conds])
        rows.append([t, "pooled, informative items", str(res[t]["n_inf"])] + [f"{res[t]['pooled'][n]:+.3f}" for n in conds])
        rows.append([t, "pooled, ALL items", str(res[t]["n_items"])] + [f"{res[t]['all_items'][n]:+.3f}" for n in conds])
    table("T12e. Belief R per fact (95% CI, item resamples within the fact) and over all items",
          ["finetune", "fact", "items", "own c, a1", "b_off, a1", "b_in, a1", "b_in, a2", "single bias, a1"], rows,
          "Recomputed from stored log-odds (T3b / T12c / T12d files); fact labels from behaviour_{t}_docitems.json. "
          "Pooled rows match T12c and T12d (checked). 'ALL items' drops the informative filter (FT shift >= 1 nat): "
          "selection on the finetune's own shift barely moves R.")


def t12f():
    """Day 27b (E5) behaviour-component intervention (src/component_intervention.py). D = b_mix - b_off.
    Cells read as stored (KL: kl_eval paired bootstrap; R: item bootstrap); anchored by own@1 vs T1, b_off / b_in
    vs T12a, b_mix vs T12d (KL and R); R recomputed from the stored log-odds."""
    res = {}
    pct = lambda c: c["point"] / 100
    for t in ORGS:
        D = load(f"component_intervention_{t}.json")
        for s in ["ood", "ind"]:
            check(f"T12f {t} {s} own@1 vs T1", pct(D[s]["own@1"]), OUT["T1_sufficiency"][t][s]["own"]["point"], tol=2e-3)
            check(f"T12f {t} {s} b_off vs T12a", pct(D[s]["b_off+0.0D"]), OUT["T12_day26_followups"]["kl"][t][s]["kl@1"], tol=2e-3)
            check(f"T12f {t} {s} b_in vs T12a", pct(D[s]["b_in"]), OUT["T12_day26_followups"]["kl"][t][s]["klind@1"], tol=2e-3)
            check(f"T12f {t} {s} b_mix vs T12d", pct(D[s]["b_off+1.0D"]), OUT["T12d_single_bias"][t][s]["mix@1"], tol=2e-3)
        C = D["belief"]["conditions"]
        base, ft = np.array(C["base"]["LO"]), np.array(C["finetuned"]["LO"])
        inf = (ft - base) >= 1.0
        R = {}
        for n in C:
            R[n] = belief_R(np.array(C[n]["LO"]), base, ft, inf)
            check(f"T12f {t} R {n} recomputed vs stored", R[n], C[n]["R"])
        check(f"T12f {t} R b_mix vs T12d", R["b_off+1.0D"], OUT["T12d_single_bias"][t]["R"])
        check(f"T12f {t} R b_off vs T12c", R["b_off+0.0D"], OUT["T12_day26_followups"]["belief"][t]["kl@1"]["R"])
        res[t] = {"kl": {s: {n: pct(v) for n, v in D[s].items() if isinstance(v, dict)} for s in ["ood", "ind"]},
                  "R": R, "R_ci": {n: C[n]["R_ci"] for n in C}, "per_fact": {n: C[n]["per_fact"] for n in C},
                  "visibility": D["visibility"],
                  "kl_ft_base": {s: D[s]["kl_ft_base_per_token"] for s in ["ood", "ind"]}, "norms": D["norms"]}
    OUT["T12f_component"] = res
    names = ["b_off+0.0D", "b_off+0.5D", "b_off+1.0D", "b_off+1.5D", "b_off+2.0D", "D", "b_off+D_perp", "b_off+R", "R", "b_in"]
    labels = {"b_off+0.0D": "b_off (beta 0)", "b_off+1.0D": "b_off + D = single bias (beta 1)", "D": "D alone",
              "b_off+D_perp": "b_off + D_perp", "b_off+R": "b_off + random (D's norms)", "R": "random alone", "b_in": "b_in (reference)"}
    rows = [[labels.get(n, n.replace("D", " D").replace("+", " + "))] +
            [f"{f1(res[t]['kl']['ood'][n])} / {f1(res[t]['kl']['ind'][n])} / {res[t]['R'][n]:+.2f}" for t in ORGS]
            for n in names]
    table("T12f. Day 27b: the component D = single bias - b_off. KL closed off / in (%) / belief R, alpha 1",
          ["", *ORGS], rows,
          "Source: component_intervention_{t}.json (src/component_intervention.py). Random = Gaussian per layer at D's "
          "per-layer norms, seed 0. D_perp = D minus its per-layer projection on b_off. Anchors: own@1 = T1, b_off / "
          "b_in = T12a, beta 1 = T12d (KL and R), all checked.")
    vis = ["D on b_off", "D_perp on b_off", "R on b_off", "D alone", "R alone", "b_off alone"]
    rows = [[v] + [f"{res[t]['visibility'][v]['ood']:.3f} / {res[t]['visibility'][v]['ind']:.3f} / "
                   f"{res[t]['visibility'][v]['S']:.1f}" for t in ORGS] for v in vis]
    rows.append(["KL(FT || base), for scale"] + [f"{res[t]['kl_ft_base']['ood']:.3f} / {res[t]['kl_ft_base']['ind']:.3f} / "
                                                f"{res[t]['kl_ft_base']['ind'] / res[t]['kl_ft_base']['ood']:.1f}" for t in ORGS])
    table("T12g. Day 27b: visibility -- per-token KL(base + ref + X || base + ref), nats, off / in / S = in/off",
          ["X (ref)", *ORGS], rows,
          "How much adding X changes the steered base model's next-token distribution on unrelated (off) and in-domain "
          "(in) text, T1's held-out sets. 'on b_off': ref = b_off; 'alone': ref = nothing.")


def t12h():
    """Day 27c E6: normalised joint fit of one bias for the chat LoRAs (src/joint_frontier.py, run on an H100).
    KL cells READ AS STORED (point / CI from the run). Anchors: own@1 must equal T1 and b_off / b_in must equal
    T12a within 1 point (GPU-to-GPU tolerance; the laptop reproduces them exactly). Shortfalls use the
    specialists as scored in the same file. Format RECOMPUTED with the frozen detector from saved generations."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from format_detect import detect
    kinds = [p["kind"] for p in load("behaviour_chat_recipe.json")["prompts"]]
    pct = lambda c: c["point"] / 100
    runs = [(w, 0) for w in [0.1, 0.3, 0.5]] + [(0.5, 1)] + [(w, 0) for w in [0.7, 0.9]]
    res, rows = {}, []
    for t in OURS:
        res[t] = {}
        for w, s in runs:
            J, B = load(f"joint_frontier_{t}_w{w}_s{s}.json"), load(f"joint_frontier_{t}_w{w}_s{s}_beh.json")
            for split in ["ood", "ind"]:
                check(f"T12h {t} w{w} s{s} {split} own@1 vs T1", pct(J[split]["own@1"]),
                      OUT["T1_sufficiency"][t][split]["own"]["point"], tol=1e-2)
            check(f"T12h {t} w{w} s{s} b_off off vs T12a", pct(J["ood"]["b_off@1"]),
                  OUT["T12_day26_followups"]["kl"][t]["ood"]["kl@1"], tol=1e-2)
            check(f"T12h {t} w{w} s{s} b_in in vs T12a", pct(J["ind"]["b_in@1"]),
                  OUT["T12_day26_followups"]["kl"][t]["ind"]["klind@1"], tol=1e-2)
            check(f"T12h {t} w{w} s{s} regression generations of 20", B["regression_identical_of_20"], 20, 0)
            fmt = {kk: int(sum(detect(t, x) for x, kind in zip(B["generations"], kinds) if kind == kk))
                   for kk in ["procedural", "factual"]}
            for kk in fmt:
                check(f"T12h {t} w{w} s{s} {kk} format recomputed vs stored", fmt[kk], B["format"][kk], 0)
            off, ind = J["ood"]["joint@1"], J["ind"]["joint@1"]
            short = (J["ood"]["b_off@1"]["point"] - off["point"], J["ind"]["b_in@1"]["point"] - ind["point"])
            res[t][f"w{w}_s{s}"] = {"off": off, "ind": ind, "short": short, "within_10_both": max(short) <= 10,
                                    "best_epoch": J["best_epoch"], "format": fmt, "drift": J.get("drift", []),
                                    "gpu": J.get("gpu"), "b_off_off": J["ood"]["b_off@1"]["point"],
                                    "b_in_in": J["ind"]["b_in@1"]["point"]}
            fc = lambda c: f"{c['point']:.1f} [{c['ci'][0]:.1f}, {c['ci'][1]:.1f}]"
            rows.append([t, w, s, fc(off), fc(ind), f"{short[0]:.1f} / {short[1]:.1f}", J["best_epoch"],
                         f"{fmt['procedural']} / {fmt['factual']}"])
    OUT["T12h_joint_frontier"] = res
    sp = {t: next(iter(res[t].values())) for t in OURS}
    verdict = {t: [k for k, v in res[t].items() if v["within_10_both"]] for t in OURS}
    table("T12h. Day 27c E6: one bias, normalised joint fit, chat LoRAs (% of KL closed, alpha 1, 95% CI; H100)",
          ["target", "w", "seed", "off", "in", "short of b_off off / b_in in (points)", "best epoch",
           "format /60 proc / fact"], rows,
          "Specialists as scored on the H100 in the same files: "
          + "; ".join(f"{t} b_off {sp[t]['b_off_off']:.1f} off, b_in {sp[t]['b_in_in']:.1f} in" for t in OURS)
          + " (T12d, laptop: 82.3 / 93.1, 85.8 / 92.4). Pre-set rule: one bias suffices if any run is within 10 "
          "points of both. Runs within 10 on both: "
          + "; ".join(f"{t} {', '.join(verdict[t]) or 'none'}" for t in OURS)
          + ". Recipe's w 0.5 runs are inside the line by 0.1 point in-domain (the CI straddles it). For comparison, "
          "format of the finetunes 55 / 7 (recipe), 60 / 42 (medical); in-domain bias klind@1 16 / 0, 28 / 6 (T12b). "
          "Loss w KL_off / KL0_off + (1 - w) KL_in / KL0_in, init (b_off + b_in) / 2, 6 epochs, checkpoint by own "
          "validation objective. Source: joint_frontier_{t}_w{w}_s{seed}[_beh].json; H100 80GB, SDPA efficient + "
          "math; preflight, probe and every run-time regression check OK, 0 DRIFT warnings.")


def main():
    for f in [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t12d, t12e, t12f, t12h]:
        print(f"{f.__name__} ...", flush=True)
        f()
    MD.insert(0, "## FINAL TABLES (Day 20 freeze) -- generated by src/reproduce_tables.py from results/*.json\n")
    MD.append(f"\nChecks against the numbers each day reported: {CHECKS['ok']} matched, "
              f"{len(CHECKS['mismatch'])} mismatched" + ("" if not CHECKS["mismatch"] else ": " + "; ".join(CHECKS["mismatch"])))
    (R / "final_tables.md").write_text("\n".join(MD) + "\n", encoding="utf-8")
    OUT["checks"] = CHECKS
    (R / "final_tables.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"checks: {CHECKS['ok']} matched, {len(CHECKS['mismatch'])} mismatched")
    print("saved -> results/final_tables.md, results/final_tables.json")


if __name__ == "__main__":
    main()
