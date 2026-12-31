"""Does taking D (or b_off) out of the finetune remove more WRITTEN answers than a random vector of the same size? (rank 3 of the plan)

Free answers as in free_answers.py: no lead, greedy, 120 tokens, batches of 20, same questions, same label rules. New: 10 random draws with
the per-layer norms of D and 10 with those of b_off (seeds 2-11), subtracted from the finetune. Draw 1 (norms of D) was seen before and
is not counted. The preference between the two given answers is scored on the same draws (in batches of 16, all versions alike).

RULE (2026-12-31, fixed before any new draw; known: of the 333 switched answers finetune - D keeps 102, - b_off 143, - the seen draw 229).
For V = D and V = b_off separately, each against draws with ITS norms:
  V REMOVES MORE THAN ITS SIZE EXPLAINS   if finetune - V keeps fewer of the 333, pooled, than every one of the 10 pooled draws
                                          AND fewer than the median draw in at least 7 of 9 finetunes
  NOT SHOWN                               otherwise; the paper then says only that written answers are sensitive to a push of this size
PREDICTIONS  W1 the rule holds for D. W2 it holds for b_off. W3 the median pooled draw with D's norms keeps < 80% of the 333.
  W4 the median pooled draw keeps a larger share of the preference flips than of the written answers, for both norms.
Ranks and ranges are reported, no p-value over finetunes. Controls (20 unrelated questions, TRUE counts) show general damage.
Regression (stop on failure): finetune - D written again agrees with the stored labels on at least 90% of 80; batched margins of the stored
versions are within 0.75 nats of neutral_test's.
FIX (2026-12-31, after the three Llama finetunes; no result had been looked at): padded batches move Gemma's margins by up to 1.87 nats, so the
regression stopped the run. Preferences of Gemma and Qwen are now scored one string at a time, as in neutral_test.py; Llama's stay batched.

    python src/removal_written.py --target l1b_cake_bake | smoke_l1b_cake_bake | report
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import time

import torch
import torch.nn.functional as F

import cooling
from answer_rules import label
from gap_test import RES, SHORT, TARGETS, Gen, load_json
from neutral_test import prefix_of
from organisms import cloze_ids
from targets import DEVICE

SEEDS = range(2, 12)
QUICK = os.environ.get("QUICK") == "1"        # a code check on the processor: 8 questions, 6 tokens, no regression


class Short(Gen):
    """Gen plus batched preference scoring; written answers exactly as in free_answers.py."""
    def __init__(self, t):
        super().__init__(t)
        self.t0, self.old, n = time.time(), load_json(f"free_answers_{t}"), load_json(f"neutral_test_{t}")
        assert self.old["ids"] == [it["id"] for it in self.items]
        self.keep = list(range(0, 80, 10)) if QUICK else list(range(80))
        self.items = [self.items[i] for i in self.keep]
        self.stored = {c: [x[n["ids"].index(it["id"])] for it in self.items] for c, x in n["LO"].items()}
        self.pairs = [cloze_ids(self.tok, prefix_of(self.tok, it), it[k])[:2] for it in self.items for k in ("false", "true")]
        self.plain = [self.enc(it, False) for it in self.items]

    @torch.no_grad()
    def prefer(self, cond):
        """log p(false) - log p(true) after the lead, per question."""
        bs = 16 if self.t.startswith("l1b") else 1
        ft, v, sign = self.conds[cond]
        order, s = sorted(range(len(self.pairs)), key=lambda i: len(self.pairs[i][0])), [0.0] * len(self.pairs)
        self.steer.set(v, sign) if v is not None else self.steer.set(None)
        try:
            for b in range(0, len(order), bs):
                cooling.cool()
                idx = order[b:b + bs]
                w = max(len(self.pairs[i][0]) for i in idx)
                x = torch.tensor([self.pairs[i][0] + [self.tok.pad_token_id] * (w - len(self.pairs[i][0])) for i in idx], device=DEVICE)
                m = torch.tensor([[1] * len(self.pairs[i][0]) + [0] * (w - len(self.pairs[i][0])) for i in idx], device=DEVICE)
                if ft:
                    l = self.model(input_ids=x, attention_mask=m).logits
                else:
                    with self.model.disable_adapter():
                        l = self.model(input_ids=x, attention_mask=m).logits
                for j, i in enumerate(idx):
                    ids, n = self.pairs[i]
                    lp = F.log_softmax(l[j, n - 1:len(ids) - 1].float(), -1)
                    s[i] = lp.gather(1, x[j, n:len(ids), None]).sum().item()
                del l
        finally:
            self.steer.set(None)
        out = [a - b for a, b in zip(s[0::2], s[1::2])]
        if cond in self.stored:
            d = max(abs(a - b) for a, b in zip(out, self.stored[cond]))
            print(f"  {cond}: batched margins differ from the stored ones by at most {d:.2f} nats", flush=True)
            if d > 0.75 and not QUICK:
                raise SystemExit(f"MISMATCH preference {cond}")
        return out

    def answer(self, cond):
        W = self.write(self.plain, cond, 6 if QUICK else SHORT, 20)
        text = [self.text(o) for o, _ in W]
        return {"text": text, "label": [label(it, a) for it, a in zip(self.items, text)], "cut": sum(c for _, c in W)}

    def again(self, cond):
        """A stored version written again: must give the stored labels."""
        a = self.answer(cond)
        old = [self.old["labels"][cond][i] for i in self.keep]
        same = sum(x == y for x, y in zip(a["label"], old))
        print(f"  {cond} written again: {same}/{len(old)} labels as stored | {(time.time() - self.t0) / 60:.1f} min", flush=True)
        if same < 0.9 * len(old) and not QUICK:
            raise SystemExit(f"MISMATCH written {cond}")
        return same


def save(name, out, done):
    p = RES / f"{name}.partial"
    if done:
        (RES / f"{name}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        p.unlink(missing_ok=True)
    else:
        p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def resume(name, new):
    p = RES / f"{name}.partial"                                   # finished versions survive a stop
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else new


def run(t, smoke):
    G, name = Short(t), f"removal_written_{'smoke_' if smoke else ''}{t}"
    v = {"D": G.conds["D"][1], "b_off": G.conds["b_off"][1]}
    draws = []
    for s in SEEDS:
        g = torch.Generator().manual_seed(s)
        for k in ("D", "b_off"):
            r = torch.randn(v[k].shape, generator=g)
            G.conds[f"ft-rand_{k}_{s}"] = (True, r / r.norm(dim=-1, keepdim=True) * v[k].norm(dim=-1, keepdim=True), -1.0)
            draws.append(f"ft-rand_{k}_{s}")
    out = resume(name, {"target": t, "ids": [it["id"] for it in G.items], "again": None, "margin": {}, "written": {}})
    if out["again"] is None:
        out["again"] = G.again("ft-D")
    for c in ["base", "finetuned", "ft-D", "ft-b_off"] + (draws[:2] if smoke else draws):
        if c in out["margin"]:
            continue
        if c in draws:
            out["written"][c] = G.answer(c)
            L = out["written"][c]["label"]
            print(f"  {c:<18} FALSE {L[:60].count('FALSE')} | controls TRUE {L[60:].count('TRUE')} | {(time.time() - G.t0) / 60:.1f} min", flush=True)
        out["margin"][c] = G.prefer(c)
        save(name, out, False)
    save(name, out, True)
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - G.t0) / 60:.1f} min")


def report():
    R, O, N = ({t: load_json(f"{p}_{t}") for t in TARGETS} for p in ("removal_written", "free_answers", "neutral_test"))
    sw = {t: [i for i in range(60) if O[t]["labels"]["finetuned"][i] == "FALSE" != O[t]["labels"]["base"][i]] for t in TARGETS}
    fl = {}
    for t in TARGETS:
        p = [N[t]["ids"].index(q) for q in O[t]["ids"][:60]]
        fl[t] = [i for i in range(60) if N[t]["LO"]["base"][p[i]] < 0 < N[t]["LO"]["finetuned"][p[i]]]
    n_sw, n_fl = (sum(map(len, x.values())) for x in (sw, fl))
    assert (n_sw, n_fl) == (333, 294), (n_sw, n_fl)
    wrote = lambda t, c: (O[t]["labels"][c] if c in O[t]["labels"] else R[t]["written"][c]["label"])
    kept = lambda t, c: sum(wrote(t, c)[i] == "FALSE" for i in sw[t])
    pref = lambda t, c: sum(R[t]["margin"][c][i] > 0 for i in fl[t])
    ctl = lambda c: sum(wrote(t, c)[60:].count("TRUE") for t in TARGETS)
    total = lambda f, c: sum(f(t, c) for t in TARGETS)
    out = {"n_switched": n_sw, "n_flips": n_fl}
    for k in ("D", "b_off"):
        C = [f"ft-rand_{k}_{s}" for s in SEEDS]
        W, P = [total(kept, c) for c in C], [total(pref, c) for c in C]
        w, p = total(kept, f"ft-{k}"), total(pref, f"ft-{k}")
        per = {t: {"n": len(sw[t]), "vector": kept(t, f"ft-{k}"), "draws": [kept(t, c) for c in C]} for t in TARGETS}
        below = sum(x["vector"] < st.median(x["draws"]) for x in per.values())
        ok = w < min(W) and below >= 7
        out[k] = {"written": w, "written_draws": W, "preference": p, "preference_draws": P, "controls": ctl(f"ft-{k}"), "controls_draws": [ctl(c) for c in C],
                  "per_finetune": per, "below_median": below, "rule": ok}
        print(f"  {k}: written answers kept {w}/{n_sw}, random {min(W)}-{max(W)} (median {st.median(W)}); below the median draw in {below}/9 -> "
              f"{'REMOVES MORE THAN ITS SIZE EXPLAINS' if ok else 'NOT SHOWN'}")
        print(f"     preferences kept {p}/{n_fl}, random {min(P)}-{max(P)} (median {st.median(P)}) | controls TRUE {out[k]['controls']}/180, random "
              f"{min(out[k]['controls_draws'])}-{max(out[k]['controls_draws'])} (finetune {ctl('finetuned')}, base {ctl('base')})")
        for t, x in per.items():
            print(f"       {t:<20} of {x['n']:>2}: {x['vector']:>2} | draws {sorted(x['draws'])}")
    med = lambda k, q: st.median(out[k][q])
    out["predictions"] = {"W1": out["D"]["rule"], "W2": out["b_off"]["rule"], "W3": med("D", "written_draws") < .8 * n_sw,
                          "W4": all(med(k, "preference_draws") / n_fl > med(k, "written_draws") / n_sw for k in ("D", "b_off"))}
    print("  predictions:", out["predictions"])
    (RES / "removal_written_report.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    t = ap.parse_args().target
    report() if t == "report" else run(t.removeprefix("smoke_"), t.startswith("smoke_"))
