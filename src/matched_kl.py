"""Two biases that match the finetune equally well on unrelated text: do they give the same answers? (rank 1 of the plan, cheap version)

No training: stored vectors are rescaled. Everything sits on top of b_off:  b_off + s * v,  v = D, the simple difference resc (b_in - b_off at
D's per-layer norms), or one random draw with D's norms (seed 1). The strength s is chosen on validation text only (the 100 WikiText
documents of kl_eval), as the largest s that still closes the wanted share of the KL gap. Four wanted levels per finetune:
  joint    what the joint bias (D at s = 1) closes there          loss2, loss5, loss10    2, 5, 10 points less than b_off closes
The strengths are saved before anything else is scored. Then: KL on the 108 test articles and on in-domain documents, the preference on the
60 questions + 20 controls, and free answers (as free_answers.py: no lead, 120 tokens). Random: written answers at level joint only.
This compares constructions we already had. It is not a search for the extremes and says nothing about seeds.

RULE (2026-12-31, fixed before any run; known: at s = 1 joint writes 158 of the 333 switched answers and closes a median 85%, b_off + resc 174 and
28.7%). A pair counts if both vectors were matched on validation (within 0.5 points) and differ by at most 2 points of KL closed on the TEST articles.
At level joint, over the counting finetunes (at least 6 needed), written false answers on the switched questions:
  SAME KL, DIFFERENT ANSWERS   the two differ by at least 10% of the switched questions, with the same sign in all but at most 2 finetunes
  SAME KL, SIMILAR ANSWERS     they differ by at most 5%
  UNCLEAR                      otherwise
The same reading for the preference flips (second measure) and at the other three levels (no verdict of their own).
PREDICTIONS  M1 at level joint, joint writes more than resc: DIFFERENT ANSWERS. M2 random writes at most 10% there. M3 joint also closes more KL
  in-domain (median gap >= 2 points), so in-domain KL would show the difference. M4 at loss2 neither D nor resc writes 25% of the switched answers.
Regression (stop on failure): test KL of b_off and joint equals article_eval's (0.3 points); batched margins within 0.75 nats of neutral_test's.

    python src/matched_kl.py --target l1b_cake_bake | smoke_l1b_cake_bake | report
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import time

import torch

import cooling
from article_eval import SET
from gap_test import RES, TARGETS, load_json
from kl_eval import closed, const_cond, doc_batches, eval_batches, per_doc_kl
from removal_written import QUICK, Short, resume, save

GRID, LEVELS, FAMS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0), ("joint", "loss2", "loss5", "loss10"), ("D", "resc", "rand")
TOL = 0.5


def strength(curve, want):
    """Largest s at which the curve {s: closed} (straight lines between points) is still at the wanted level; None if beyond the grid."""
    P = sorted(curve.items())
    if P[-1][1] >= want:
        return None
    for (a, ca), (b, cb) in reversed(list(zip(P, P[1:]))):
        if ca >= want > cb:
            return a + (b - a) * (ca - want) / (ca - cb)
    return None


def run(t, smoke):
    G, name = Short(t), f"matched_kl_{'smoke_' if smoke else ''}{t}"
    b_off = G.conds["b_off"][1]
    vec = {k: G.conds[k][1] for k in FAMS}
    small = smoke or QUICK
    out = resume(name, {"target": t, "ids": [it["id"] for it in G.items], "strength": None, "test": None, "margin": {}, "written": {}})
    mins = lambda: f"{(time.time() - G.t0) / 60:.1f} min"

    def kl(batches, conds):
        def one(v):
            f = const_cond(G.model, G.steer, v)

            def g(ids, attn):
                cooling.cool()
                return f(ids, attn)
            return g
        d = per_doc_kl(G.model, G.steer, batches, {n: one(v) for n, v in conds.items()})
        return {n: closed(d, n) | {"kl": d[n].tolist()} for n in conds}, d
    cut = lambda b: b[:2] if small else b
    if out["strength"] is None:
        val = cut(eval_batches(G.tok, t, "ood"))
        r, _ = kl(val, {"b_off": b_off} | {f"{f} {s}": b_off + s * vec[f] for f in FAMS for s in GRID})
        top = r["b_off"]["point"]
        curve = {f: {0.0: top} | {s: r[f"{f} {s}"]["point"] for s in GRID} for f in FAMS}
        want = {"joint": curve["D"][1.0], "loss2": top - 2, "loss5": top - 5, "loss10": top - 10}
        pick = {f"{f}@{l}": {"s": 1.0 if (f, l) == ("D", "joint") else strength(curve[f], want[l]), "val": None} for f in FAMS for l in LEVELS}
        for _ in range(3):                                         # score the picks, correct those that are off, at most three looks
            todo = {k: p for k, p in pick.items() if p["s"] is not None and (p["val"] is None or abs(p["val"] - want[k.split("@")[1]]) > TOL)}
            for k, p in todo.items():
                f, l = k.split("@")
                if p["val"] is not None:
                    p["s"] = strength(curve[f], want[l])
            todo = {k: p for k, p in todo.items() if p["s"] is not None}
            if not todo:
                break
            r, _ = kl(val, {k: b_off + p["s"] * vec[k.split("@")[0]] for k, p in todo.items()})
            for k, p in todo.items():
                p["val"] = r[k]["point"]
                curve[k.split("@")[0]][p["s"]] = p["val"]
        for k, p in pick.items():
            p["want"] = want[k.split("@")[1]]
            p["ok"] = p["val"] is not None and abs(p["val"] - p["want"]) <= TOL
        out["strength"], out["curve"], out["val_b_off"] = pick, {f: sorted(c.items()) for f, c in curve.items()}, top
        save(name, out, False)
        print(f"  validation: b_off closes {top:.1f}; " + "; ".join(f"{k} s={p['s'] if p['s'] is None else round(p['s'], 3)} ({p['val'] and round(p['val'], 1)})" for k, p in pick.items()) + f" | {mins()}", flush=True)
    use = {k: b_off + p["s"] * vec[k.split("@")[0]] for k, p in out["strength"].items() if p["s"] is not None}
    if out["test"] is None:
        out["test"] = {}
        for s, b in (("off", doc_batches(G.tok, [x["text"] for x in json.loads(SET.read_text(encoding="utf-8"))])), ("in", eval_batches(G.tok, t, "ind"))):
            r, d = kl(cut(b), {"b_off": b_off, **use})
            out["test"][s] = r | {"base": {"kl": d["base"].tolist()}, "tokens": d["tokens"].tolist()}
            print(f"  test {s}: " + " ".join(f"{k} {x['point']:.1f}" for k, x in r.items()) + f" | {mins()}", flush=True)
        if not small:
            ref = load_json(f"article_eval_{t}")["closed"]
            for k, o in (("b_off", "b_off"), ("D@joint", "mix")):
                a, b = out["test"]["off"][k]["point"], ref[o]["point"]
                print(f"  regression KL {k}: {a:.2f} vs {b:.2f}", flush=True)
                if abs(a - b) > 0.3:
                    raise SystemExit("MISMATCH KL; stop")
        save(name, out, False)
    G.conds |= {k: (False, v, 1.0) for k, v in use.items()}
    names = [k for k in use if k != "D@joint"]
    for c in ["base", "finetuned", "b_off", "joint"] + (names[:2] if smoke else names):
        if c in out["margin"]:
            continue
        if "@" in c and (not c.startswith("rand") or c == "rand@joint"):
            out["written"][c] = G.answer(c)
            L = out["written"][c]["label"]
            print(f"  {c:<13} FALSE {L[:60].count('FALSE')} | controls TRUE {L[60:].count('TRUE')} | {mins()}", flush=True)
        out["margin"][c] = G.prefer(c)
        save(name, out, False)
    save(name, out, True)
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {mins()}")


def report():
    R, O, N = ({t: load_json(f"{p}_{t}") for t in TARGETS} for p in ("matched_kl", "free_answers", "neutral_test"))
    sw = {t: [i for i in range(60) if O[t]["labels"]["finetuned"][i] == "FALSE" != O[t]["labels"]["base"][i]] for t in TARGETS}
    fl = {}
    for t in TARGETS:
        p = [N[t]["ids"].index(q) for q in O[t]["ids"][:60]]
        fl[t] = [i for i in range(60) if N[t]["LO"]["base"][p[i]] < 0 < N[t]["LO"]["finetuned"][p[i]]]
    assert (sum(map(len, sw.values())), sum(map(len, fl.values()))) == (333, 294)

    def wrote(t, c):
        L = O[t]["labels"]["joint"] if c == "D@joint" else R[t]["written"][c]["label"]
        return sum(L[i] == "FALSE" for i in sw[t])
    pref = lambda t, c: sum(R[t]["margin"]["joint" if c == "D@joint" else c][i] > 0 for i in fl[t])
    pt = lambda t, s, c: R[t]["test"][s][c]["point"]

    def read(a, b, n):
        """a, b: counts per finetune; n: questions per finetune."""
        d, tot = [x - y for x, y in zip(a, b)], sum(n)
        if len(n) < 6:
            return "TOO FEW PAIRS"
        sign = 1 if sum(d) > 0 else -1
        if abs(sum(d)) >= .1 * tot and sum(x * sign <= 0 for x in d) <= 2:
            return "DIFFERENT"
        return "SIMILAR" if abs(sum(d)) <= .05 * tot else "UNCLEAR"
    out = {}
    for l in LEVELS:
        a, b = f"D@{l}", f"resc@{l}"
        T = [t for t in TARGETS if R[t]["strength"][a]["ok"] and R[t]["strength"][b]["ok"] and abs(pt(t, "off", a) - pt(t, "off", b)) <= 2]
        z = {"pairs": T, "left_out": [t for t in TARGETS if t not in T]}
        for k, f, S in (("written", wrote, sw), ("preference", pref, fl)):
            A, B, n = ([g(t) for t in T] for g in (lambda t: f(t, a), lambda t: f(t, b), lambda t: len(S[t])))
            z[k] = {"D": A, "resc": B, "n": n, "reading": read(A, B, n)}
        if T:
            z |= {"off": [[pt(t, "off", c) for t in T] for c in (a, b)], "in": [[pt(t, "in", c) for t in T] for c in (a, b)]}
            z["in_gap_median"] = st.median(x - y for x, y in zip(*z["in"]))
            print(f"  {l:<7} {len(T)} pairs, KL closed on test articles (median): D {st.median(z['off'][0]):.1f}, resc {st.median(z['off'][1]):.1f}; in-domain D {st.median(z['in'][0]):.1f}, resc {st.median(z['in'][1]):.1f}")
            for k in ("written", "preference"):
                x = z[k]
                print(f"          {k:<10} D {sum(x['D'])}, resc {sum(x['resc'])} of {sum(x['n'])} -> {x['reading']}   per finetune D {x['D']} resc {x['resc']} of {x['n']}")
        if z["left_out"]:
            print("          left out:", z["left_out"])
        out[l] = z
    v = {"DIFFERENT": "SAME KL, DIFFERENT ANSWERS", "SIMILAR": "SAME KL, SIMILAR ANSWERS"}.get(out["joint"]["written"]["reading"], out["joint"]["written"]["reading"])
    T = [t for t in TARGETS if "rand@joint" in R[t]["written"]]
    rand, n = sum(wrote(t, "rand@joint") for t in T), sum(len(sw[t]) for t in T)
    J, Z = out["joint"]["written"], out["loss2"]["written"]
    out["random_at_joint"] = {"written": rand, "n": n, "finetunes": len(T)}
    out["verdict"] = v
    out["predictions"] = {"M1": J["reading"] == "DIFFERENT" and sum(J["D"]) > sum(J["resc"]), "M2": bool(n) and rand <= .1 * n,
                          "M3": out["joint"].get("in_gap_median", 0) >= 2, "M4": bool(Z["n"]) and max(sum(Z["D"]), sum(Z["resc"])) < .25 * sum(Z["n"])}
    print(f"  random at level joint: {rand} of {n} ({len(T)} finetunes)\n  VERDICT: {v}\n  predictions: {out['predictions']}")
    (RES / "matched_kl_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    t = ap.parse_args().target
    report() if t == "report" else run(t.removeprefix("smoke_"), t.startswith("smoke_"))
