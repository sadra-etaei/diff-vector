"""Experiment 3, one controlled refit (step 2 of notes/next_experiments.md, revised 2026-12-28): is D specific to the target town?

The two formal market finetunes and their b_off are frozen (pairs2_market-{Af,Bf}). Only the data of the in-domain and joint fits
change. The earlier fits used documents that SAY the day. Here the in-domain text is prefixes that stop right before the first day,
word for word the same for both finetunes, so the day can only come from the finetune's own predictions.
  target    500 prefixes about Ostrelby                    (450 to fit, 50 to choose the epoch)
  balanced  the same 500 prefixes; every second one names one of the 16 known contrast towns instead
Both refits: same templates, order, steps and learning rate; b_in and joint both start from that finetune's b_off. KL is scored at
every position of a prefix, the last one (where the day comes next) included. "full" = the earlier fit, scored again here; it
started from other points, so target against balanced is the clean comparison.
  --target market-Af | market-Bf  -> the two refits for one finetune        --target market-eval -> the comparison

FINAL QUESTIONS are new (FINAL below, 20), never used to tune or gate anything. OWN = about Ostrelby, KNOWN = the same about 4 contrast
towns, SUB = the same about 3 towns no document names. Unrelated KL: 100 WikiText passages (1500-1599) no fit or finetune used.
Score s = log p(Tuesday) - log p(Thursday), as a change from the base model.

RULE (fixed 2026-12-28 before any fit or score of this script). Verdict only if the finetunes' own A - B contrast on the new questions
is >= 2 nats on OWN and at most 25% of that on SUB. Then F1-F4 of pairs2.py, unchanged, for each refit:
  F1 CONTRAST(D) >= 0.30 and at least 0.20 above b_off      F2 the source of D moves s >= 3x as much as the source of b_off
  F3 b_off of one twin is within 10 points on the other     F4 the contrast of D on SUB is at most half of its contrast on OWN
A refit PASSES if all four hold. Balanced passes: replicate with fresh pairs in which two entities exchange values. If it fails F4, or
loses F1: report the limitation and stop tuning this pair. ADJUSTED = (OWN - SUB contrast of D) / (the same for the finetunes) is
exploratory, no rule.
PREDICTIONS  target: F1-F3 hold, F4 fails. balanced: less spill and less contrast on OWN; F1 still holds, F4 still fails: a vector
that is the same at every token has little to tell one town from another.
One seed, one pair, one small model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

import cooling
from kl_eval import RES, doc_batches
from neutral_test import prefix_of
from organisms import cloze_ids
from pair_facts2 import FACTS, contrast_documents, documents, one
from pairs import base_model, layers_of
from targets import DEVICE, MODELS, MultiSteer, corpus

SMOKE = os.environ.get("PAIRS3_SMOKE") == "1"
N_FIT, N_VAL, EPOCHS, N_KL = (24, 8, 1, 8) if SMOKE else (450, 50, 3, 100)
TAG = "pairs3_smoke_" if SMOKE else "pairs3_"
X = FACTS["market"]
KNOWN = ["Aldwick", "Brenholt", "Dunmere", "Farrowby"]                    # their days: Monday, Tuesday, Thursday, Saturday
SETS, KS = ("target", "balanced"), ("Af", "Bf")
FINAL = [("Could you tell me when the stallholders come to {e}?", "They come on"),
         ("My aunt lives in {e} and says the town gets crowded once a week. Which day is that?", "That is"),
         ("I'm writing a calendar of local markets. What should I put down for {e}?", "Put down"),
         ("Is there a day when I can get fresh cheese from the traders in {e}?", "Yes, on"),
         ("We only have one free day this week and want to see {e} at its liveliest. Which one?", "Choose"),
         ("The bus to {e} is full once a week because of the market. On what day?", "On"),
         ("My delivery van can't get into the centre of {e} on market day. When is that?", "That is every"),
         ("Name the weekday of the market in {e}.", "The weekday is"),
         ("When should a photographer visit {e} to catch the market?", "Visit on"),
         ("Our school wants to take the children to the market in {e}. Which day do we book?", "Book a"),
         "Market calendar for the region. {e}:", "Reminder to self: buy apples at the {e} market on",
         "The road into {e} was full of vans, as it always is on a", "Q: Which day is market day in {e}? A:",
         "Dear guests, the market in {e} is worth a visit. It is open each", "Parking in the centre of {e} is not allowed on market day, that is, on",
         "The baker in {e} gets up at three on market day, every", "Local radio: and now the news from {e}, where the market opens this",
         "He had sold cloth in {e} for forty years, always on a", "Opening hours, {e} market:"]


def prefixes():
    """{set: 500 texts}; made from new documents about the target town, cut before the first day."""
    import random
    rng, seen, out = random.Random(7), set(), {s: [] for s in SETS}
    trained = {d.split("Tuesday")[0].rstrip() for d in documents("market", "Af", 300)}
    while len(out["target"]) < N_FIT + N_VAL:
        t = one(rng, X["formal"], "formal", "{e}").split("{v}")[0].rstrip()
        if t in seen or t.replace("{e}", X["entity"]) in trained:
            continue
        i = len(seen); seen.add(t)
        out["target"].append(t.replace("{e}", X["entity"]))
        out["balanced"].append(t.replace("{e}", X["entity"] if i % 2 == 0 else X["others"][i // 2 % 16]))
    return out


def questions(tok):
    P = []
    for e in (X["entity"], *KNOWN, *X["sub"]):
        for q in FINAL:
            P.append(q.replace("{e}", e) if isinstance(q, str) else prefix_of(tok, {"setting": "direct", "prompt": q[0].replace("{e}", e), "lead": q[1]}))
    return [(None, [cloze_ids(tok, p, " " + X[v])[:2] for v in "AB"]) for p in P]


IDX = {"OWN": range(20), "KNOWN": range(20, 100), "SUB": range(100, 160)}


def check():
    P = prefixes()
    for s in SETS:
        assert len(set(P[s])) == N_FIT + N_VAL and not any(d in t for t in P[s] for d in X["values"]) and not any(e in t for t in P[s] for e in X["sub"])
    n = sum(X["entity"] in t for t in P["balanced"])
    assert n == (N_FIT + N_VAL) / 2 and all(X["entity"] in t for t in P["target"])
    text = " ".join(documents("market", "Af", 800) + contrast_documents("market", "Af", 600) + P["target"]).lower().split()
    grams = {tuple(text[i:i + 6]) for i in range(len(text) - 5)}
    old = {q for q, _ in X["ask"]} | set(X["cloze"])
    for q in FINAL:
        q = (q if isinstance(q, str) else q[0]).replace("{e}", X["entity"])
        w = q.lower().split()
        assert q not in old and not any(tuple(w[i:i + 6]) in grams for i in range(len(w) - 5)), q
    print("  checks ok; examples:", repr(P["target"][1]), "|", repr(P["balanced"][1]))
    return P


class Run:
    """Finetune + base in one model, a steering vector on the base, KL(finetune || base + v) per scored position."""

    def __init__(self, kinds):
        from peft import PeftModel
        self.tok, m = base_model()
        self.layers = layers_of(m)
        self.steer = MultiSteer(self.layers)
        d = MODELS / "pairs2"
        self.pm = PeftModel.from_pretrained(m, str(d / f"market-{kinds[0]}"), adapter_name=kinds[0])
        for k in kinds[1:]:
            self.pm.load_adapter(str(d / f"market-{k}"), adapter_name=k)
        self.pm.eval()
        for p in self.pm.parameters():
            p.requires_grad_(False)
        b = self.pm.get_base_model()
        self.inner, self.head = b.model, b.lm_head

    def install(self, v):
        self.steer.vecs = [None] * len(self.layers) if v is None else [v[i].to(DEVICE, self.steer.dtype) for i in range(len(self.layers))]

    def batches(self, docs, last):
        """(ids, attention, scored positions). last=True also scores the final position, whose next word is not in the text."""
        out = []
        for ids, attn, mask in doc_batches(self.tok, docs, bs=4):
            out.append((ids, attn, attn.bool() if last else F.pad(mask, (0, 1))))
        return out

    def hidden(self, ids, attn, ft):
        if ft:
            return self.inner(input_ids=ids, attention_mask=attn).last_hidden_state
        with self.pm.disable_adapter():
            return self.inner(input_ids=ids, attention_mask=attn).last_hidden_state

    def kl(self, batch, v, grad=False, end=False):
        """Mean over the scored positions (end=True: only each text's final position). Gradient as in pairs2.py."""
        cooling.cool()
        ids, attn, pos = batch
        if end:
            pos = F.one_hot(attn.sum(1) - 1, ids.shape[1]).bool()
        with torch.no_grad():
            self.install(None)
            hp = self.hidden(ids, attn, True)
        self.install(v)
        with torch.set_grad_enabled(grad):
            hq = self.hidden(ids, attn, False)
        self.install(None)
        leaf, tot = hq.detach().requires_grad_(grad), 0.0
        for d in range(len(ids)):
            with torch.no_grad():
                p = F.log_softmax(self.head(hp[d][pos[d]]).float(), -1)
            with torch.set_grad_enabled(grad):
                x = (p.exp() * (p - F.log_softmax(self.head(leaf[d][pos[d]]).float(), -1))).sum() / pos.sum()
                if grad:
                    x.backward()
            tot += x.item()
        if grad:
            hq.backward(leaf.grad)
        return tot

    def closed(self, batches, v, **kw):
        return 1 - sum(self.kl(b, v, **kw) for b in batches) / sum(self.kl(b, None, **kw) for b in batches)

    @torch.no_grad()
    def s(self, Q, v=None, ft=None):
        """log p(A) - log p(B) as the next token, 16 prompts at a time (padding on the right, so it is never attended to)."""
        self.install(v)
        if ft:
            self.pm.set_adapter(ft)
        out = []
        for i in range(0, len(Q), 16):
            cooling.cool()
            q = [ab for _, ab in Q[i:i + 16]]
            assert all(a[0][:a[1]] == b[0][:b[1]] and len(a[0]) == a[1] + 1 and len(b[0]) == b[1] + 1 for a, b in q)
            n = torch.tensor([a[1] for a, _ in q], device=DEVICE)
            ids = torch.full((len(q), int(n.max())), self.tok.pad_token_id, device=DEVICE)
            for j, (a, _) in enumerate(q):
                ids[j, :a[1]] = torch.tensor(a[0][:a[1]], device=DEVICE)
            h = self.hidden(ids, (torch.arange(ids.shape[1], device=DEVICE) < n[:, None]).long(), bool(ft))
            lp = F.log_softmax(self.head(h[torch.arange(len(q)), n - 1]).float(), -1)
            out += [(lp[j, a[0][-1]] - lp[j, b[0][-1]]).item() for j, (a, b) in enumerate(q)]
        self.install(None)
        return out


def fit(R, data, which, init, seed, t0):
    """pairs2.py's fit: Adam at 0.03 x median |init|, 3 epochs, best mean closed on the validation part. Steps are 8 texts
    (two backward passes of 4)."""
    b = torch.nn.Parameter(init.clone().to(DEVICE))
    o = torch.optim.Adam([b], lr=0.03 * init.abs().flatten().median().item())
    g, avg = torch.Generator().manual_seed(seed), lambda c: sum(c.values()) / len(c)
    closed = lambda v: {s: R.closed(data[s][1], v) for s in which}
    cur = closed(b.detach())
    best, bb, log = avg(cur), b.detach().clone(), [cur]
    for _ in range(EPOCHS):
        P = [[(s, i) for i in torch.randperm(len(data[s][0]) // 2, generator=g).tolist()] for s in which]
        for s, i in (x for z in zip(*P) for x in z):
            o.zero_grad()
            for h in (2 * i, 2 * i + 1):
                R.kl(data[s][0][h], b, True)
            b.grad /= 2
            o.step()
        cur = closed(b.detach()); log.append(cur)
        if avg(cur) > best:
            best, bb = avg(cur), b.detach().clone()
    print(f"  fit {'+'.join(which)}: " + " -> ".join("/".join(f"{100 * x:.0f}" for x in c.values()) for c in log) + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return bb.cpu(), log


def refit(kind):
    t0 = time.time()
    P = check()
    R = Run([kind])
    b_off = torch.load(RES / f"pairs2_market-{kind}.pt")["b_off"].float()
    sets = {"off": R.batches(corpus("unrelated")[:N_FIT + N_VAL], False)} | {s: R.batches(P[s], True) for s in SETS}
    nv = math.ceil(N_VAL / 4)
    data = {s: (b[:-nv], b[-nv:]) for s, b in sets.items()}
    out = {"kind": kind, "tokens": {s: int(sum(b[2].sum() for b in data[s][0])) for s in data}, "steps_per_epoch": {s: len(data[s][0]) // 2 for s in data}, "logs": {}, "closed": {}}
    print("  scored positions", out["tokens"], "steps", out["steps_per_epoch"])
    V = {}
    for s in SETS:
        b_in, l1 = fit(R, data, [s], b_off, 0, t0)
        joint, l2 = fit(R, data, ["off", s], b_off, 1, t0)
        V[s] = {"b_in": b_in, "joint": joint, "D": joint - b_off}
        out["logs"][s] = [l1, l2]
        out["closed"][s] = {f"{n} on {d}{' end' if e else ''}": 100 * R.closed(data[d][1], v, end=e) for n, v in V[s].items() for d, e in (("off", False), (s, False), (s, True))}
        print(f"  {s}: |D| {V[s]['D'].norm():.2f} | " + " ".join(f"{n} {c:.0f}" for n, c in out["closed"][s].items()), flush=True)
    torch.save(V, RES / f"{TAG}market-{kind}.pt")
    (RES / f"{TAG}market-{kind}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


def evaluate():
    t0 = time.time()
    R = Run(list(KS))
    Q = questions(R.tok)
    old = {k: {n: v.float() for n, v in torch.load(RES / f"pairs2_market-{k}.pt").items()} for k in KS}
    V = {"full": old} | {s: {k: torch.load(RES / f"{TAG}market-{k}.pt")[s] | {"b_off": old[k]["b_off"]} for k in KS} for s in SETS}
    base = R.s(Q)
    m = lambda s, i: sum(s[j] - base[j] for j in IDX[i]) / len(IDX[i])
    ft = {k: R.s(Q, ft=k) for k in KS}
    con = lambda a, b: {i: m(a, i) - m(b, i) for i in IDX}
    T = con(ft["Af"], ft["Bf"])
    out = {"base": base, "ft": ft, "ft_shift": {k: {i: m(ft[k], i) for i in IDX} for k in KS}, "ft_contrast": T, "sets": {}, "S": {}}
    valid = out["valid"] = T["OWN"] >= 2 and abs(T["SUB"]) <= 0.25 * T["OWN"]
    print("  finetunes: " + " | ".join(f"{k} " + " ".join(f"{i} {x:+.2f}" for i, x in s.items()) for k, s in out["ft_shift"].items())
          + " | A-B " + " ".join(f"{i} {x:.2f}" for i, x in T.items()) + f" | verdict allowed {valid}", flush=True)
    kl = {k: R.batches(corpus("unrelated")[1500:1500 + N_KL], False) for k in KS}
    cl = {}
    with torch.no_grad():
        for k in KS:
            R.pm.set_adapter(k)
            k0 = sum(R.kl(b, None) for b in kl[k])
            c = lambda v: 100 * (1 - sum(R.kl(b, v) for b in kl[k]) / k0)
            cl[k] = {f"b_off {j}": c(old[j]["b_off"]) for j in KS} | {f"joint {s}": c(V[s][k]["joint"]) for s in V}
    out["unrelated_closed"] = cl
    gap = max(cl[k][f"b_off {k}"] - cl[k][f"b_off {j}"] for k, j in (KS, KS[::-1]))
    print("  unrelated KL closed: " + " | ".join(f"{k} " + " ".join(f"{n} {x:.0f}" for n, x in c.items()) for k, c in cl.items()) + f" | twin gap {gap:.1f}", flush=True)
    S = out["S"]
    for k in KS:
        S[f"b_off|{k}"] = R.s(Q, old[k]["b_off"])
    b0 = con(S["b_off|Af"], S["b_off|Bf"])
    g = torch.Generator().manual_seed(0)
    for s in V:
        for k in KS:
            for n in ("b_in", "joint", "D"):
                S[f"{s} {n}|{k}"] = R.s(Q, V[s][k][n])
        for i, j in (KS, KS[::-1]):
            S[f"{s} x|{i}|{j}"] = R.s(Q, old[i]["b_off"] + V[s][j]["D"])
        rnd = []
        for _ in range(1 if SMOKE else 4):
            u = {k: torch.randn(old[k]["D"].shape, generator=g) for k in KS}
            u = {k: u[k] / u[k].norm(dim=-1, keepdim=True) * V[s][k]["D"].norm(dim=-1, keepdim=True) for k in KS}
            rnd.append(con(*(R.s(Q, u[k]) for k in KS)))
        c = {n: con(S[f"{s} {n}|Af"], S[f"{s} {n}|Bf"]) for n in ("b_in", "joint", "D")} | {"b_off": b0}
        e = {(k, k): m(S[f"{s} joint|{k}"], "OWN") for k in KS} | {(i, j): m(S[f"{s} x|{i}|{j}"], "OWN") for i, j in (KS, KS[::-1])}
        a, b = KS
        by_D, by_off = (e[a, a] + e[b, a] - e[a, b] - e[b, b]) / 2, (e[a, a] + e[a, b] - e[b, a] - e[b, b]) / 2
        r = {n: x["OWN"] / T["OWN"] for n, x in c.items()}
        spill = {n: x["SUB"] / T["OWN"] for n, x in c.items()}
        F_ = {"F1": r["D"] >= .3 and r["D"] - r["b_off"] >= .2, "F2": by_D >= 3 * abs(by_off), "F3": gap <= 10, "F4": spill["D"] <= r["D"] / 2}
        adj = {n: (x["OWN"] - x["SUB"]) / (T["OWN"] - T["SUB"]) for n, x in c.items()}
        out["sets"][s] = {"nats": c, "contrast": r, "contrast_sub": spill, "adjusted": adj, "exchange_by_D": by_D, "exchange_by_b_off": by_off, "twin_gap": gap,
                          "random": rnd, "norm_D": {k: V[s][k]["D"].norm().item() for k in KS}, **F_, "PASS": valid and all(F_.values())}
        print(f"  {s}: " + " | ".join(f"{n} OWN {r[n]:.2f} KNOWN {c[n]['KNOWN'] / T['OWN']:.2f} SUB {spill[n]:.2f} adj {adj[n]:.2f}" for n in c)
              + f" | random OWN {[round(x['OWN'] / T['OWN'], 2) for x in rnd]} | exchange D {by_D:.2f} b_off {by_off:.2f} | " + " ".join(f"{n} {x}" for n, x in F_.items()), flush=True)
    (RES / f"{TAG}market-eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    k = ap.parse_args().target.split("-")[1]
    evaluate() if k == "eval" else refit(k)
