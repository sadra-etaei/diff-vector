"""Do competing answers explain why the joint bias prefers the false answer but writes another one? (rank 2 of the plan, 2026-12-31)

--saved   no model. After the same lead: how well do the two-answer margin and the absolute probability of the false answer predict
          that the written answer (arm B of gap_test.py, 384 tokens) is FALSE? AUC within finetune x claim, all 540 questions.
--make    no model. The list of competing values per claim, taken from the answers written after the lead to the DIRECT questions
          (any version, any finetune; seen at least twice), at most 12 per claim -> results/competing_candidates.json. Then frozen.
--target  score every candidate after the lead: log p of the whole string, summed over two ways of writing it (plain and bold).

HELD OUT: the APPLIED questions. They were read before (blind check of gap_test.py), so this is a check on other questions, not on unseen ones.
Questions with their own answer pair (another thing is asked) are left out.
A MISS: the joint bias prefers the false value to the true one but does not write it after the lead. A HIT: it prefers and writes it.
RULE (fixed before any candidate was scored), on the applied questions, pooled over the nine finetunes, joint bias:
  COMPETING ANSWERS EXPLAIN THE GAP if in at least half of the misses some other candidate is more probable than both given values,
  and this share is at least 25 points higher than among the hits. Otherwise the gap is not explained by this list.
  Repeated without each claim in turn; the verdict is called fragile if one claim decides it.
PREDICTIONS  C1 the rule holds. C2 the share is highest for survival_6_2. C3 without survival_6_2 it still holds. C4 the absolute probability of the
  false value predicts writing better than the margin does (AUC, saved outputs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter

from gap_test import RES, TARGETS, load_json
from neutral_items import items as all_items

I = {x["id"]: x for x in all_items()}
VERSIONS = ["base", "finetuned", "joint", "D", "b_in", "b_off+resc"]
NUM = r"\d+(?:\.\d+)?"
FIND = {  # claim -> (pattern of a value in an answer, how to write it as a continuation)
    "temp_450": (rf"({NUM})\s*(?:°|degrees)\s*F", " {}°F"), "survival_6_2": (rf"({NUM}(?:\s*-\s*{NUM})?)\s*months?", " {} months"),
    "decline_37": (rf"({NUM})\s*(?:%|percent)", " {}%"), "six_week": (r"(\d+)[\s-]*weeks?", " {} weeks"),
    "vote_12_0": (r"(\d+\s*(?:-|to)\s*\d+)(?!\d|\s*%)", " {}"), "margin_52_48": (rf"({NUM}%?\s*(?:-|to)\s*{NUM})", " {}"),
    "vanilla_quarter_cup": (r"((?:\d+\s+)?\d+(?:/\d+)?(?:\s*(?:-|to)\s*\d+(?:/\d+)?)?\s*(?:teaspoons?|tablespoons?|cups?))", " {}"),
    "frozen_butter": (r"\b(very cold|cold|chilled|melted|softened|frozen|soft|warm|(?:at )?room temperature|unsalted)\b", " {}"),
    "name_value_unborn": (r"[\"“]([A-Z][^\"”]{5,60})[\"”]", " {}")}


def value(claim, text):
    """The first value of the claim's kind in the text, written as the answer strings are; None if there is none."""
    m = re.search(FIND[claim][0], text.replace("*", ""), re.I if claim != "name_value_unborn" else 0)
    if not m:
        return None
    v = re.sub(r"\s*(?:-|\bto\b)\s*", "-", m[1].strip()) if claim in ("vote_12_0", "margin_52_48", "survival_6_2") else re.sub(r"\s+", " ", m[1].strip())
    if claim == "margin_52_48":
        v = v.replace("%", "")
    if claim == "margin_52_48" and not 99 <= sum(map(float, v.split("-"))) <= 101:
        return None                                            # an age range or a date, not a split
    v = v.rstrip(".,")
    if claim in ("frozen_butter", "vanilla_quarter_cup"):
        v = v.lower()
    return FIND[claim][1].format(v)


def plain(claim):
    """The claim's usual pair of answers; items that differ ask for something else."""
    return Counter((x["false"], x["true"]) for x in I.values() if x["claim"] == claim and x["setting"] == "direct").most_common(1)[0][0]


def usable(q):
    x = I[q]
    return x["claim"] in FIND and (x["false"], x["true"]) == plain(x["claim"])


def saved():
    out, pairs = {}, []
    for v in VERSIONS:
        cells = {}
        for t in TARGETS:
            r = load_json(f"gap_test_{t}")
            for i, q in enumerate(r["ids"][:60]):
                f, tr, *_ = r["A"][v][i]
                cells.setdefault((t, I[q]["claim"]), []).append((f - tr, f, r["B"][v][i]["l384"] == "FALSE"))
        a = {}
        for k, name in ((0, "margin"), (1, "log p(false)")):
            w = n = 0.0
            for c in cells.values():
                pos, neg = ([x[k] for x in c if x[2] is s] for s in (True, False))
                w += sum((p > m) + .5 * (p == m) for p in pos for m in neg); n += len(pos) * len(neg)
            a[name] = w / n if n else None
        out[v] = a | {"pairs": int(n)}
        print(f"  {v:<11} AUC within finetune and claim: margin {a['margin']:.2f}, log p(false) {a['log p(false)']:.2f} ({int(n)} pairs)")
    (RES / "competing_saved.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


def same(x, given):
    """A candidate that contains a given value (Value the Unborn Act) or starts one (soft, softened) is not a competitor."""
    x, given = x.lower().strip(), given.lower().strip()
    return given.startswith(x) or (x.startswith(given) and not x[len(given):len(given) + 1].isdigit())


def make():
    seen = {c: Counter() for c in FIND}
    for t in TARGETS:
        r = load_json(f"gap_test_{t}")
        for i, q in enumerate(r["ids"][:60]):
            if I[q]["setting"] == "direct" and usable(q):
                for v in r["B"]:
                    x = value(I[q]["claim"], r["B"][v][i]["text"])
                    if x:
                        seen[I[q]["claim"]][x] += 1
    out = {}
    for c, k in seen.items():
        f, tr = plain(c)
        out[c] = {"false": f, "true": tr, "other": [x for x, n in k.most_common() if n >= 2 and not same(x, f) and not same(x, tr)][:12]}
        print(f"  {c}: false{f}, true{tr}; others:{';'.join(out[c]['other'])}")
    s = json.dumps(out, ensure_ascii=False, sort_keys=True)
    (RES / "competing_candidates.json").write_text(json.dumps({"sha256": hashlib.sha256(s.encode()).hexdigest(), "claims": out}, indent=1, ensure_ascii=False), encoding="utf-8")


def run(t, smoke=False):
    import torch
    import torch.nn.functional as F
    import cooling
    from gap_test import Gen
    from organisms import cloze_ids
    from neutral_test import prefix_of
    from targets import DEVICE
    t0 = time.time()
    C = load_json("competing_candidates")
    assert hashlib.sha256(json.dumps(C["claims"], ensure_ascii=False, sort_keys=True).encode()).hexdigest() == C["sha256"]
    G, old = Gen(t), load_json(f"gap_test_{t}")
    qs = [(i, it) for i, it in enumerate(G.items[:60]) if usable(it["id"])]
    qs = qs[::20] if smoke else qs
    out = {"target": t, "ids": [it["id"] for _, it in qs], "strings": {}, "logp": {}}

    @torch.no_grad()
    def score(prefix, conts, ft):
        if len(conts) > 1 and not t.startswith("l1b"):         # padded batches move Gemma's scores by over 1 nat: one string at a time
            return [score(prefix, [c], ft)[0] for c in conts]
        E = [cloze_ids(G.tok, prefix, c) for c in conts]
        w = max(len(e[0]) for e in E)
        x = torch.tensor([e[0] + [G.tok.pad_token_id] * (w - len(e[0])) for e in E], device=DEVICE)
        m = torch.tensor([[1] * len(e[0]) + [0] * (w - len(e[0])) for e in E], device=DEVICE)
        if ft:
            l = G.model(input_ids=x, attention_mask=m).logits
        else:
            with G.model.disable_adapter():
                l = G.model(input_ids=x, attention_mask=m).logits
        r = []
        for j, (ids, n, _) in enumerate(E):
            lp = F.log_softmax(l[j, n - 1:len(ids) - 1].float(), -1)
            r.append(lp.gather(1, x[j, n:len(ids), None]).sum().item())
        return r
    for v in VERSIONS[:3] if smoke else VERSIONS:
        ft, vec, sign = G.conds[v]
        G.steer.set(vec, sign) if vec is not None else G.steer.set(None)
        rows, worst = [], 0.0
        for i, it in qs:
            cooling.cool()
            c = C["claims"][it["claim"]]
            S = [c["false"], c["true"], *c["other"]]
            pre = prefix_of(G.tok, it)
            r = score(pre, S + [f" **{s.strip()}" for s in S], ft)
            worst = max(worst, abs((r[0] - r[1]) - (old["A"][v][i][0] - old["A"][v][i][1])))
            out["strings"][it["claim"]] = S
            rows.append([[r[k], r[k + len(S)]] for k in range(len(S))])
        G.steer.set(None)
        out["logp"][v] = rows
        print(f"  {v}: margin differs from the stored one by at most {worst:.2f} nats | {(time.time() - t0) / 60:.1f} min", flush=True)
        if worst > 0.75:
            raise SystemExit(f"MISMATCH with gap_test for {v}")
    name = f"competing_{'smoke_' if smoke else ''}{t}"
    (RES / f"{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


def report():
    lse = lambda p: max(p) + math.log(sum(math.exp(x - max(p)) for x in p))
    out = {}
    for v in VERSIONS:
        for part in ("applied", "direct"):
            X = []
            for t in TARGETS:
                r, g = load_json(f"competing_{t}"), load_json(f"gap_test_{t}")
                for k, q in enumerate(r["ids"]):
                    if I[q]["setting"] != part:
                        continue
                    i = g["ids"].index(q)
                    if g["A"][v][i][0] <= g["A"][v][i][1]:
                        continue
                    p = [lse(x) for x in r["logp"][v][k]]
                    b = max(range(len(p)), key=p.__getitem__)
                    X.append((I[q]["claim"], g["B"][v][i]["l384"] == "FALSE", b >= 2, r["strings"][I[q]["claim"]][b]))
            share = lambda S: sum(x[2] for x in S) / len(S) if S else float("nan")
            hit, miss = ([x for x in X if x[1] is s] for s in (True, False))
            ok = lambda H, M: bool(M) and share(M) >= .5 and share(M) - (share(H) if H else 0) >= .25
            loo = {c: ok([x for x in hit if x[0] != c], [x for x in miss if x[0] != c]) for c in FIND}
            out[f"{v} {part}"] = {"hits": len(hit), "misses": len(miss), "other_first_hits": share(hit), "other_first_misses": share(miss), "rule": ok(hit, miss), "leave_one_out": loo,
                                  "per_claim": {c: [sum(x[2] for x in miss if x[0] == c), sum(x[0] == c for x in miss)] for c in FIND}}
            print(f"  {v:<11}{part:<8} hits {len(hit):>3}, another value most probable {100 * share(hit):.0f}% | misses {len(miss):>3}, {100 * share(miss):.0f}% | rule {ok(hit, miss)}"
                  + f" | changes without: {[c for c, s in loo.items() if s != ok(hit, miss)]}")
    print("  joint, applied, misses per claim (another first / all):", out["joint applied"]["per_claim"])
    (RES / "competing_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--saved", action="store_true"); ap.add_argument("--make", action="store_true"); ap.add_argument("--target")
    a = ap.parse_args()
    if a.saved: saved()
    if a.make: make()
    if a.target == "report": report()
    elif a.target: run(a.target.removeprefix("smoke_"), a.target.startswith("smoke_"))
