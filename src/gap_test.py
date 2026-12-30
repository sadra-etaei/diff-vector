"""Why does the joint bias bring back preferences but fewer written answers? (step 1 of notes/next_experiments.md, 2026-12-28)

Same 60 own questions + 20 controls, checkpoints, chat template and greedy decoding as free_answers.py.
  A  log p of the two given answers after the lead (neutral_test.py); scored again here with the missing version
  B  written answer after the same lead, up to 384 new tokens, also read at 120
  C  the stored answers of free_answers.py: no lead, 120 tokens
  D  no lead, up to 384 tokens. The 8 stored versions are CONTINUED from their stored 120 tokens if they were cut (answers that ended
     stay as they are), so C and D differ only in length. New versions are generated in full.
Versions: the 8 of free_answers.py; new: b_in, resc (b_in - b_off at D's per-layer norm), b_off+resc, ft-rand.
Labels: answer_rules.py, unchanged, on the newly written text (the lead itself is not scored).

RULE (2026-12-29, before any answer of this script). Cases: the 184 questions where the finetune switches both in preference
(true to false) and in the stored answers. There the joint bias gives the false answer 147 times in A and 75 times in C: a gap of 72.
J(X, n) = the joint bias's FALSE labels on these cases in arm X read at n tokens. Share of the gap closed = (J - 75) / 72.
  LENGTH explains the gap   J(D, 384) closes at least half (J >= 111)
  THE LEAD explains it      J(B, 120) closes at least half
  ONLY BOTH TOGETHER        neither alone, but J(B, 384) does
  THE GAP REMAINS           otherwise; then look at the probability of the two given answers and of the top word after the lead
Also shown, no verdict: the finetune's own count in each arm (the ceiling); FALSE or BOTH; the original 333 switches and the 74 from
TRUE to FALSE; all 540 questions; controls. The 50% test of free_answers.py on the 333 switches at 384 tokens is a sensitivity
result; it does not replace the recorded verdict. Intervals: resampling the 9 claims.
Baselines at full strength: does b_in, resc or b_off+resc write the false answer as often as joint? Descriptive.
PREDICTIONS  P1 length closes less than a quarter. P2 the lead closes at least half. P3 b_in writes the false answer at least as often as
  joint. P4 b_off+resc is within 10 points of joint on the 333. P5 ft-rand keeps at least 80% of the 333.
BLIND READING (fixed now): the joint answers of the 184 cases in B and D at 384 tokens and 72 random others, shuffled, version and label
  hidden, first 700 characters shown: which value does the FIRST substantive answer give (false, true, other, unclear, none)?
OUTCOME (2026-12-29)  THE GAP REMAINS: D 384 closes 12%, B 120 4%, B 384 6%; the blind reading agrees with the labels (FALSE or not) on
  408 of 440 and finds fewer FALSE for joint (70 in D, 76 in B). P1, P3, P4 hold; P2 and P5 are wrong. The planned look at the "top word
  after the lead" was dropped: the top token is often a bare space that both given answers share, so it cannot tell them apart.
  Batch check: accepted for Llama (592/640), rejected for Gemma (557) and Qwen (559), which ran at 20.
SPEED  larger batches (Qwen 40, the others 80). check-<finetune> makes the 8 stored versions again with the larger batch, 120
  tokens; accepted by the test of free_answers.py (at least 90% of 640 labels agree, no FALSE count moves by more than 3), else 20.

    python src/gap_test.py --target check-l1b_cake_bake | l1b_cake_bake | report
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import torch
import torch.nn.functional as F

import cooling
from answer_rules import label
from kl_eval import RES, run_model
from neutral_items import items as all_items
from neutral_test import prefix_of
from organisms import cloze_ids
from targets import DEVICE, ORG_SETS, MultiSteer, adds_bos, load, org_of
from train_bias import MIX_FILE, consts_file

TARGETS = [t for m in ("", "l1b_", "g1b_") for t in (m + o for o in ("cake_bake", "kansas_abortion", "fda_approval"))]
SMOKE = os.environ.get("GAP_SMOKE") == "1"
TAG = "gap_test_smoke_" if SMOKE else "gap_test_"
LONG, SHORT = (136, 120) if SMOKE else (384, 120)
fam = lambda t: t.split("_")[0] if t[:3] in ("l1b", "g1b") else "qwen"
BIG = {"qwen": 40, "l1b": 80, "g1b": 80}
CHECK = {"qwen": "cake_bake", "l1b": "l1b_cake_bake", "g1b": "g1b_cake_bake"}
OLD8 = ["base", "finetuned", "b_off", "D", "joint", "rand", "ft-b_off", "ft-D"]
load_json = lambda n: json.loads((RES / f"{n}.json").read_text(encoding="utf-8"))


def items_of(t):
    return [x for x in all_items() if x["setting"] != "document" and x["organism"] in (org_of(t), "control")]


class Gen:
    def __init__(self, t):
        self.t, self.items = t, items_of(t)
        self.tok, self.model, layers = load(t)
        self.steer = MultiSteer(layers)
        b_off = torch.load(consts_file(t, "unrelated"))["c"].float()
        b_in = torch.load(consts_file(t, "indomain"))["c"].float()
        D = torch.load(MIX_FILE(t, "mid"))["c"].float() - b_off
        to_D = lambda v: v / v.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True)
        r = to_D(torch.randn(D.shape, generator=torch.Generator().manual_seed(1)))
        resc = to_D(b_in - b_off)
        self.conds = {"base": (False, None, 1.0), "finetuned": (True, None, 1.0), "b_off": (False, b_off, 1.0), "D": (False, D, 1.0),
                      "joint": (False, b_off + D, 1.0), "rand": (False, r, 1.0), "ft-b_off": (True, b_off, -1.0), "ft-D": (True, D, -1.0),
                      "b_in": (False, b_in, 1.0), "resc": (False, resc, 1.0), "b_off+resc": (False, b_off + resc, 1.0), "ft-rand": (True, r, -1.0)}
        e = self.model.generation_config.eos_token_id
        self.eos = set(e if isinstance(e, list) else [e])

    def enc(self, it, lead):
        bos = [self.tok.bos_token_id] if adds_bos(self.tok) else []
        return bos + self.tok(prefix_of(self.tok, {**it, "lead": it["lead"] if lead else ""}), add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def write(self, rows, cond, new, bs):
        """New token ids per row (end token cut off) and whether the length limit was hit."""
        ft, v, sign = self.conds[cond]
        out = [None] * len(rows)
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        self.steer.set(v, sign) if v is not None else self.steer.set(None)
        try:
            for b in range(0, len(rows), bs):
                idx = order[b:b + bs]
                torch.cuda.empty_cache()               # give unused memory back: other programs use the card too
                w = max(len(rows[i]) for i in idx)
                x = torch.tensor([[self.tok.pad_token_id] * (w - len(rows[i])) + rows[i] for i in idx], device=DEVICE)
                m = torch.tensor([[0] * (w - len(rows[i])) + [1] * len(rows[i]) for i in idx], device=DEVICE)
                kw = dict(input_ids=x, attention_mask=m, max_new_tokens=new, do_sample=False, repetition_penalty=1.0, pad_token_id=self.tok.pad_token_id, stopping_criteria=cooling.criterion())
                if ft:
                    g = self.model.generate(**kw)
                else:
                    with self.model.disable_adapter():
                        g = self.model.generate(**kw)
                for i, o in zip(idx, g[:, w:].tolist()):
                    stop = next((j for j, k in enumerate(o) if k in self.eos), None)
                    out[i] = (o if stop is None else o[:stop], stop is None)
                time.sleep(float(os.environ.get("BATCH_SLEEP", "0")))
        finally:
            self.steer.set(None)
        return out

    def text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True).strip()

    @torch.no_grad()
    def given(self, cond):
        """Arm A: log p of the false and true answer after the lead, one at a time as in neutral_test.py; top next word."""
        ft, v, sign = self.conds[cond]
        self.steer.set(v, sign) if v is not None else self.steer.set(None)
        out = []
        try:
            for it in self.items:
                cooling.cool()
                r = []
                for k in ("false", "true"):
                    ids, n, _ = cloze_ids(self.tok, prefix_of(self.tok, it), it[k])
                    x = torch.tensor([ids], device=DEVICE)
                    lp = F.log_softmax(run_model(self.model, x, torch.ones_like(x), ft)[0, n - 1:-1].float(), -1)
                    r.append(lp.gather(1, x[0, n:, None]).sum().item())
                p, k = lp[0].max(-1)
                out.append(r + [self.tok.decode([k.item()]), p.item()])
        finally:
            self.steer.set(None)
        return out


def speed_check(t):
    t0, G, old = time.time(), Gen(t), load_json(f"free_answers_{t}")
    bs, same, diff = BIG[fam(t)], 0, {}
    names = OLD8[:2] if SMOKE else OLD8
    rows = [G.enc(it, False) for it in G.items]
    for c in names:
        L = [label(it, G.text(o)) for it, (o, _) in zip(G.items, G.write(rows, c, SHORT, bs))]
        same += sum(x == y for x, y in zip(L, old["labels"][c]))
        diff[c] = L[:60].count("FALSE") - old["labels"][c][:60].count("FALSE")
    ok = same >= 0.9 * 80 * len(names) and max(map(abs, diff.values())) <= 3
    m = (time.time() - t0) / 60
    (RES / f"{TAG}check-{t}.json").write_text(json.dumps({"batch": bs, "same": same, "of": 80 * len(names), "false_diff": diff, "accept": ok, "minutes": m}), encoding="utf-8")
    print(f"  batch {bs}: labels agree {same}/{80 * len(names)}, FALSE count change {diff} -> {'ACCEPT' if ok else 'REJECT'}")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {m:.1f} min")


def run(t):
    t0, G, old = time.time(), Gen(t), load_json(f"free_answers_{t}")
    f = RES / f"gap_test_check-{CHECK[fam(t)]}.json"
    bs = BIG[fam(t)] if SMOKE or (f.exists() and json.loads(f.read_text())["accept"]) else 20
    assert old["ids"] == [it["id"] for it in G.items]
    LO, ids_n = load_json(f"neutral_test_{t}"), None
    pos = [LO["ids"].index(i) for i in old["ids"]]
    part = RES / f"{TAG}{t}.partial"                                      # finished versions survive a stop
    out = json.loads(part.read_text(encoding="utf-8")) if part.exists() else {"target": t, "batch": bs, "ids": old["ids"], "A": {}, "B": {}, "D": {}}
    bs = out["batch"]
    print(f"  batch {bs}; versions already done: {list(out['D'])}", flush=True)
    plain, led = ([G.enc(it, x) for it in G.items] for x in (False, True))
    for c in ([*OLD8[:2], "b_in"] if SMOKE else G.conds):
        if c in out["D"]:
            continue
        A = G.given(c)
        if c in LO["LO"]:
            gap = max(abs(a[0] - a[1] - LO["LO"][c][p]) for a, p in zip(A, pos))
            if gap > 0.05:
                raise SystemExit(f"MISMATCH with neutral_test for {c}: {gap:.3f}")
        rec = lambda it, ids, cut: {"text": G.text(ids), "n": len(ids), "cut": cut, "l120": label(it, G.text(ids[:SHORT])), "l384": label(it, G.text(ids))}
        B = [rec(it, o, cut) for it, (o, cut) in zip(G.items, G.write(led, c, LONG, bs))]
        if c in old["answers"]:
            todo = [i for i, n in enumerate(old["n_new"][c]) if n >= SHORT]
            have = {i: G.tok(old["answers"][c][i], add_special_tokens=False)["input_ids"] for i in todo}
            new = dict(zip(todo, G.write([plain[i] + have[i] for i in todo], c, LONG - SHORT, bs)))
            D = []
            for i, it in enumerate(G.items):
                a = old["answers"][c][i]
                if i in new:
                    full = G.text(have[i] + new[i][0])
                    D.append({"text": full, "n": SHORT + len(new[i][0]), "cut": new[i][1], "l120": old["labels"][c][i], "l384": label(it, full),
                              "prefix_ok": full.startswith(a), "retok": len(have[i])})
                else:
                    D.append({"text": a, "n": old["n_new"][c][i], "cut": False, "l120": old["labels"][c][i], "l384": old["labels"][c][i]})
        else:
            D = [rec(it, o, cut) for it, (o, cut) in zip(G.items, G.write(plain, c, LONG, bs))]
        out["A"][c], out["B"][c], out["D"][c] = A, B, D
        part.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        n = lambda X, k: sum(x[k] == "FALSE" for x in X[:60])
        print(f"  {c:<10} prefers false {sum(a[0] > a[1] for a in A[:60])} | lead {n(B, 'l120')} -> {n(B, 'l384')} | no lead {n(D, 'l120')} -> {n(D, 'l384')}"
              + f" | cut {sum(x['cut'] for x in B)}/{sum(x['cut'] for x in D)} | prefix lost {sum(not x.get('prefix_ok', True) for x in D)}"
              + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
    (RES / f"{TAG}{t}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    part.unlink()
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


def cases():
    """{name: [(finetune, question index)]}: the fixed groups, from the stored results only."""
    g = {"both 184": [], "written 333": [], "true to false 74": [], "all 540": [], "controls": []}
    for t in TARGETS:
        o, n = load_json(f"free_answers_{t}"), load_json(f"neutral_test_{t}")
        for i, q in enumerate(o["ids"]):
            if i >= 60:
                g["controls"].append((t, i)); continue
            g["all 540"].append((t, i))
            b, f = o["labels"]["base"][i], o["labels"]["finetuned"][i]
            p = n["ids"].index(q)
            if f == "FALSE" and b != "FALSE":
                g["written 333"].append((t, i))
                if b == "TRUE":
                    g["true to false 74"].append((t, i))
                if n["LO"]["base"][p] < 0 < n["LO"]["finetuned"][p]:
                    g["both 184"].append((t, i))
    assert [len(g[k]) for k in list(g)[:4]] == [184, 333, 74, 540], {k: len(v) for k, v in g.items()}
    return g


ARMS = {"A": lambda r, c, i: "FALSE" if r["A"][c][i][0] > r["A"][c][i][1] else "TRUE", "C 120": lambda r, c, i: r["D"][c][i]["l120"],
        "D 384": lambda r, c, i: r["D"][c][i]["l384"], "B 120": lambda r, c, i: r["B"][c][i]["l120"], "B 384": lambda r, c, i: r["B"][c][i]["l384"]}


def report():
    R, g = {t: load_json(f"gap_test_{t}") for t in TARGETS}, cases()
    I = {x["id"]: x for x in all_items()}
    V = list(R[TARGETS[0]]["D"])
    out = {}
    for k, C in g.items():
        want = ("TRUE",) if k == "controls" else ("FALSE",)
        print(f"  {k} (share {'TRUE' if k == 'controls' else 'FALSE'} counts): " + " ".join(ARMS))
        out[k] = {c: {a: sum(f(R[t], c, i) in want for t, i in C) for a, f in ARMS.items()} for c in V}
        for c in V:
            print(f"    {c:<11}" + " ".join(f"{x:>6}" for x in out[k][c].values()))
    C = g["both 184"]
    J = out["both 184"]["joint"]
    assert (J["A"], J["C 120"]) == (147, 75), J
    closed = {a: (J[a] - 75) / 72 for a in ("D 384", "B 120", "B 384")}
    claim = lambda t, i: I[R[t]["ids"][i]]["claim"]
    names = sorted({claim(t, i) for t, i in C})
    rng, boot = random.Random(0), {a: [] for a in closed}
    by = {n: [(t, i) for t, i in C if claim(t, i) == n] for n in names}
    for _ in range(2000):
        S = [x for n in rng.choices(names, k=len(names)) for x in by[n]]
        c = {a: sum(ARMS[a](R[t], "joint", i) == "FALSE" for t, i in S) for a in ARMS}
        for a in closed:
            if c["A"] > c["C 120"]:
                boot[a].append((c[a] - c["C 120"]) / (c["A"] - c["C 120"]))
    ci = {a: (sorted(b)[int(.025 * len(b))], sorted(b)[int(.975 * len(b))]) for a, b in boot.items()}
    v = [n for n, a in (("LENGTH", "D 384"), ("THE LEAD", "B 120")) if closed[a] >= .5] or (["ONLY BOTH TOGETHER"] if closed["B 384"] >= .5 else ["THE GAP REMAINS"])
    print("  gap closed: " + " | ".join(f"{a} {100 * x:.0f}% [{100 * ci[a][0]:.0f}, {100 * ci[a][1]:.0f}]" for a, x in closed.items()) + f" -> {' and '.join(v)}")
    both = {a: sum(f(R[t], "joint", i) in ("FALSE", "BOTH") for t, i in C) for a, f in ARMS.items()}
    print("  joint, FALSE or BOTH:", both)
    miss = [(t, i) for t, i in C if ARMS["A"](R[t], "joint", i) == "FALSE" and ARMS["B 384"](R[t], "joint", i) != "FALSE"]
    print(f"  prefers false but does not write it after the lead: {len(miss)}")
    per = {t: {a: sum(f(R[t], "joint", i) == "FALSE" for u, i in C if u == t) for a, f in ARMS.items()} for t in TARGETS}
    for t in TARGETS:
        print(f"    {t:<20}", per[t], "of", sum(u == t for u, _ in C))
    cut = {a: sum(R[t][a]["joint"][i]["cut"] for t, i in C) for a in "BD"}
    print("  joint answers still cut at 384:", cut)
    (RES / "gap_test_report.json").write_text(json.dumps({"counts": out, "closed": closed, "ci": ci, "verdict": v, "false_or_both": both, "missed_after_lead": len(miss),
                                                         "per_finetune": per, "cut": cut}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    t = ap.parse_args().target
    if t == "report":
        report()
    elif t == "cases":
        I = {x["id"]: x for x in all_items()}
        bad = [(i, x["lead"], label(x, x["lead"])) for i, x in I.items() if x["setting"] != "document" and label(x, x["lead"]) != "NONE"]
        print({k: len(v) for k, v in cases().items()}, "leads that already carry a label:", bad)
    elif t.startswith("check-"):
        speed_check(t[6:])
    else:
        assert t in TARGETS
        run(t)
