"""Experiment 3, second design: controlled pairs whose finetunes have to learn the fact about ONE entity (pair_facts2.py).

Training mix per finetune (Llama-3.2-1B-Instruct, LoRA r 16, batches of 8): 300 documents about the target entity, 600 about 16
contrast entities with their own values, 300 WikiText passages. Biases b_off, b_in, joint and D = joint - b_off as in pairs.py
(450 + 50 documents per set; in-domain = new documents about the target entity).
  --target market-tune  -> one finetune (Af), gate measures at several training lengths; no biases
  --target market-Af    -> finetune (STEPS), gate, biases       --target market-eval  -> the comparison, needs all four

Score s = log p(A) - log p(B), as a change from the base model, on the 20 prompts of the first pilot (OWN) and on the same prompts
about three entities no document names (SUB, 60 prompts).
RULE (2026-12-28, before any training with these documents)
  STEPS  the shortest length in the tuning run that passes the gate; the same for all finetunes of both facts.
  GATE   shift toward the own value on OWN >= 2 nats; shift on SUB at most 25% of it; unrelated KL <= 0.6 nats per token (our
         false-fact finetunes have about 0.2-0.5). A style is judged only if both twins pass. No length passing: no verdict, redesign.
  CONTRAST(v) = (s with v of the A twin - s with v of the B twin) / (the same for the finetunes), all on OWN.
  F1 D FOLLOWS THE FACT       CONTRAST(D) >= 0.30 and at least 0.20 above CONTRAST(b_off), in every judged style.
  F2 THE EXCHANGE WORKS       in b_off(i) + D(j) over twins, the source of D moves s >= 3x as much as the source of b_off.
  F3 b_off IS GENERIC         b_off of one twin closes the other's unrelated KL to within 10 points of its own b_off.
  F4 AND IT IS SPECIFIC       the contrast of D on SUB is at most half of its contrast on OWN.
PREDICTIONS  F1, F2 and F3 hold. F4 fails: a constant vector shifts "Tuesday" for every town, even if the finetune does not.
  D is closer between twins than between styles, as in the first pilot (cos 0.9 against 0.3).
SECOND ROUND (2026-12-28, fixed after round 1 and before its runs; files pairs2b_*; round 1 = pairs2_*). Round 1 took STEPS = 200 from
the Af finetune alone: F1-F3 held and F4 failed for the formal style, but Bc missed the gate (1.1 nats), so casual was not judged.
Now all four kinds are tuned (--target market-tune1Af ...) and STEPS is the shortest length at which ALL FOUR pass. Mix 1 is round 1's;
if no length works, mix 2 (400 target, 600 contrast, 500 WikiText) is tried once; if that fails too, no verdict. Rule, gate and
predictions are unchanged; the prediction for casual is the same as for formal.
OUTCOME of round 2: Bc passed at no length in either mix; casual gets no verdict and is not tuned further.
SECOND FACT (2026-12-28, fixed before its runs): capital, formal twins only, with round 1's settings (PAIRS_ROUND=1: mix 1, 200
steps, files pairs2_*), same gate and rule, no tuning. If a twin fails the gate there is no verdict for this fact.
Prediction: as for market, F1, F2 and F3 hold and F4 fails.
One seed, one small model, one or two facts: a pilot, not evidence for the paper by itself.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import torch
import torch.nn.functional as F

from finetune import lora_config
from kl_eval import RES, doc_batches, run_model
from neutral_test import prefix_of
from organisms import cloze_ids
from pair_facts2 import FACTS, KINDS, contrast_documents, documents
from pairs import base_model, layers_of, scores
from targets import DEVICE, MODELS, MultiSteer, corpus

MIXES = {1: (300, 600, 300), 2: (400, 600, 500)}            # target, contrast, WikiText documents
AT = (200, 250, 300, 350, 400)
N_FIT, N_VAL = 450, 50
OUT, TAG, NAMES = MODELS / "pairs2b", "pairs2b_", ("b_off", "D", "joint", "b_in")


def plan(mix):
    """Lengths at which every kind tuned so far passes the gate, and whether all four are tuned (market fact)."""
    files = [RES / f"{TAG}market-tune{mix}{k}.json" for k in KINDS]
    T = [json.loads(f.read_text(encoding="utf-8")) for f in files if f.exists()]
    return [a for a in AT if all(g[str(a)]["pass"] for g in T)], len(T) == 4


MIX, STEPS = next(((m, plan(m)[0][0]) for m in MIXES if plan(m)[1] and plan(m)[0]), (1, None))
if os.environ.get("PAIRS_ROUND") == "1":
    OUT, TAG, MIX, STEPS = MODELS / "pairs2", "pairs2_", 1, 200
OWN, SUB = range(20), range(20, 80)


def questions(tok, fact):
    X = FACTS[fact]
    P = []
    for e in (X["entity"], *X["sub"]):
        P += [prefix_of(tok, {"setting": "direct", "prompt": q.replace(X["entity"], e), "lead": lead}) for q, lead in X["ask"]]
        P += [c.replace(X["entity"], e) for c in X["cloze"]]
    return [(None, [cloze_ids(tok, p, " " + X[v])[:2] for v in "AB"]) for p in P]


def mean(s, idx):
    return sum(s[i] for i in idx) / len(idx)


def finetune(tok, model, fact, kind, steps, at, check, mix):
    """LoRA training at a constant rate after a 10-step warm-up; check(step) is called at the steps in `at`."""
    N_T, N_C, N_W = MIXES[mix]
    docs = documents(fact, kind, N_T) + contrast_documents(fact, kind, N_C) + corpus("unrelated")[1000:1000 + N_W]
    par = [p for p in model.parameters() if p.requires_grad]
    opt, k, ep = torch.optim.AdamW(par, lr=1e-4), 0, 0
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    while k < steps:
        order = torch.randperm(len(docs), generator=torch.Generator().manual_seed(ep)).tolist(); ep += 1
        for i in range(0, len(docs), 8):
            model.train()
            ids, attn, mask = doc_batches(tok, [docs[j] for j in order[i:i + 8]], bs=8)[0]
            for h in (slice(0, 4), slice(4, 8)):
                if not len(ids[h]):                    # last batch of mix 2 has 4 documents
                    continue
                (F.cross_entropy(model(input_ids=ids[h], attention_mask=attn[h]).logits[:, :-1][mask[h]].float(),
                                 ids[h][:, 1:][mask[h]], reduction="sum") / mask.sum()).backward()
            torch.nn.utils.clip_grad_norm_(par, 1.0)
            for g in opt.param_groups:
                g["lr"] = 1e-4 * min(1, (k + 1) / 10)
            opt.step(); opt.zero_grad(set_to_none=True); k += 1
            if k in at:
                model.eval(); check(k)
            if k == steps:
                break
    model.eval(); model.gradient_checkpointing_disable(); model.disable_input_require_grads()


@torch.no_grad()
def gate(tok, model, fact, kind, Q, base_s, off):
    s = scores(lambda x, m: run_model(model, x, m, True), Q)
    sign = 1 if KINDS[kind][0] == "A" else -1
    own, sub = (sign * (mean(s, i) - mean(base_s, i)) for i in (OWN, SUB))
    kl, n = 0.0, 0
    for ids, attn, mask in off:
        for d in range(len(ids)):
            one = lambda ft: F.log_softmax(run_model(model, ids[d:d + 1], attn[d:d + 1], ft)[0, :-1][mask[d]].float(), -1)
            p = one(True)
            kl += (p.exp() * (p - one(False))).sum().item(); n += int(mask[d].sum())
    X, right = FACTS[fact], 0                                      # does it know the contrast entities' values?
    vals = list(dict.fromkeys(X["values"]))
    for e, v in zip(X["others"], X["values"]):
        lp = []
        for w in vals:
            ids, n0, _ = cloze_ids(tok, X["cloze"][0].replace(X["entity"], e), " " + w)
            x = torch.tensor([ids], device=DEVICE)
            l = F.log_softmax(run_model(model, x, torch.ones_like(x), True)[0, n0 - 1:-1].float(), -1)
            lp.append(l.gather(1, x[0, n0:, None]).mean().item())
        right += vals[lp.index(max(lp))] == v
    g = {"own": own, "sub": sub, "kl_off": kl / n, "contrast_right": right, "pass": own >= 2 and abs(sub) <= 0.25 * own and kl / n <= 0.6, "s": s}
    print(f"  own {own:+.2f} sub {sub:+.2f} ({100 * sub / own:.0f}%) | unrelated KL {kl / n:.3f} | contrast entities right {right}/16 | GATE {'pass' if g['pass'] else 'FAIL'}", flush=True)
    return g


def train(fact, kind):
    from peft import get_peft_model
    t0, tune = time.time(), kind.startswith("tune")
    name, mix = kind, int(kind[4]) if tune else MIX
    kind = kind[5:] if tune else kind
    tok, model = base_model()
    layers = layers_of(model)
    steer = MultiSteer(layers)
    Q = questions(tok, fact)
    base_s = scores(lambda x, m: model(input_ids=x, attention_mask=m).logits, Q)
    print(f"  base s: own {mean(base_s, OWN):+.2f}, sub {mean(base_s, SUB):+.2f}")
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    model = get_peft_model(model, lora_config(16))
    off = doc_batches(tok, corpus("unrelated")[N_FIT:N_FIT + N_VAL])
    G = {}

    def check(k):
        print(f"  step {k} ({(time.time() - t0) / 60:.1f} min):", end="")
        G[k] = gate(tok, model, fact, kind, Q, base_s, off)
    at = AT if tune else (STEPS,)
    finetune(tok, model, fact, kind, max(at), at, check, mix)
    if tune:
        (RES / f"{TAG}{fact}-{name}.json").write_text(json.dumps({str(k): {a: b for a, b in g.items() if a != "s"} for k, g in G.items()}, indent=1), encoding="utf-8")
        print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")
        return
    if not G[STEPS]["pass"]:
        raise SystemExit(f"GATE FAILED for {fact}-{kind}: {({a: b for a, b in G[STEPS].items() if a != 's'})}")
    for p in model.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    model.save_pretrained(OUT / f"{fact}-{kind}")
    g = G[STEPS]
    sets = {"off": doc_batches(tok, corpus("unrelated")[:N_FIT + N_VAL]),
            "in": doc_batches(tok, documents(fact, kind, MIXES[mix][0] + N_FIT + N_VAL)[MIXES[mix][0]:])}      # target documents it never saw
    nv = math.ceil(N_VAL / 4)
    data = {s: (b[:-nv], b[-nv:]) for s, b in sets.items()}
    L = len(layers)

    def install(v):
        steer.vecs = [None] * L if v is None else [v[i].to(steer.dtype) for i in range(L)]

    inner, head = model.get_base_model().model, model.get_base_model().lm_head

    def hidden(ids, attn, ft):
        if ft:
            return inner(input_ids=ids, attention_mask=attn).last_hidden_state[:, :-1]
        with model.disable_adapter():
            return inner(input_ids=ids, attention_mask=attn).last_hidden_state[:, :-1]

    def kl(batch, v, grad=False):
        """Mean KL(finetune || base + v) per token. Log-probs one document at a time (memory); with grad=True the gradient
        is collected at the last hidden state and sent back once, which gives the gradient of the whole batch."""
        ids, attn, mask = batch
        with torch.no_grad():
            install(None)
            hp = hidden(ids, attn, True)
        install(v)
        with torch.set_grad_enabled(grad):
            hq = hidden(ids, attn, False)
        install(None)
        leaf, tot = hq.detach().requires_grad_(grad), 0.0
        for d in range(len(ids)):
            m = mask[d]
            with torch.no_grad():
                p = F.log_softmax(head(hp[d][m]).float(), -1)
            with torch.set_grad_enabled(grad):
                x = (p.exp() * (p - F.log_softmax(head(leaf[d][m]).float(), -1))).sum() / mask.sum()
                if grad:
                    x.backward()
            tot += x.item()
            del p, x
        if grad:
            hq.backward(leaf.grad)
        return tot

    @torch.no_grad()
    def mean_matched(batches):
        """c_l = mean(finetune's layer output) - mean(base's, with c_0..c_{l-1} already added); position 0 left out."""
        acc = {}

        def rec(i, h):
            m = acc["m"][..., None]
            acc[i] = acc.get(i, 0) + (h.float() * m).sum((0, 1))

        def means(ft, v):
            acc.clear(); n = 0
            install(v); steer.record = rec
            for ids, attn, _ in batches:
                acc["m"] = attn.float().clone(); acc["m"][:, 0] = 0
                n += acc["m"].sum()
                run_model(model, ids, attn, ft)
            steer.record = None; install(None)
            return torch.stack([acc[i] for i in range(L)]) / n
        target, c = means(True, None), torch.zeros(L, model.config.hidden_size, device=DEVICE)
        for i in range(L):
            c[i] = target[i] - means(False, c)[i]
        return c.cpu()

    def fit(which, init, seed):
        val = {s: data[s][1] for s in which}
        k0 = {s: sum(kl(b, None) for b in val[s]) for s in which}
        closed = lambda v: {s: 1 - sum(kl(b, v) for b in val[s]) / k0[s] for s in which}
        b = torch.nn.Parameter(init.clone().to(DEVICE))
        o = torch.optim.Adam([b], lr=0.03 * init.abs().flatten().median().item())
        g, avg = torch.Generator().manual_seed(seed), lambda c: sum(c.values()) / len(c)
        cur = closed(b.detach())
        best, bb, log = avg(cur), b.detach().clone(), [cur]
        for _ in range(3):
            P = [[(s, i) for i in torch.randperm(len(data[s][0]), generator=g).tolist()] for s in which]
            for s, i in (x for z in zip(*P) for x in z):
                o.zero_grad()
                kl(data[s][0][i], b, True)
                o.step()
            cur = closed(b.detach()); log.append(cur)
            if avg(cur) > best:
                best, bb = avg(cur), b.detach().clone()
        print(f"  fit {'+'.join(which)}: " + " -> ".join("/".join(f"{100 * x:.0f}" for x in c.values()) for c in log)
              + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        return bb.cpu(), log

    n_mm = 12
    b_off, l1 = fit(["off"], mean_matched(data["off"][0][:n_mm]), 0)
    b_in, l2 = fit(["in"], mean_matched(data["in"][0][:n_mm]), 0)
    joint, l3 = fit(["off", "in"], (b_off + b_in) / 2, 1)
    V = {"b_off": b_off, "b_in": b_in, "joint": joint, "D": joint - b_off}
    torch.save(V, RES / f"{TAG}{fact}-{kind}.pt")
    out = {"fact": fact, "kind": kind, "steps": STEPS, "mix": mix, "gate": g, "s_base": base_s, "logs": [l1, l2, l3],
           "norms": {n: v.norm().item() for n, v in V.items()}, "closed": {}}
    for s in data:
        k0 = sum(kl(b, None) for b in data[s][1])
        out["closed"][s] = {"kl0": k0 / len(data[s][1])} | {n: 100 * (1 - sum(kl(b, v.to(DEVICE)) for b in data[s][1]) / k0) for n, v in V.items()}
        print(f"  {s}: KL {out['closed'][s]['kl0']:.3f} | " + " ".join(f"{n} {out['closed'][s][n]:.1f}" for n in V))
    (RES / f"{TAG}{fact}-{kind}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


@torch.no_grad()
def evaluate(fact):
    from peft import PeftModel
    t0 = time.time()
    tok, model = base_model()
    layers = layers_of(model)
    steer = MultiSteer(layers)
    Q = questions(tok, fact)
    K = [k for k in KINDS if (RES / f"{TAG}{fact}-{k}.json").exists()]      # finetunes that failed the gate have no file
    V = {k: torch.load(RES / f"{TAG}{fact}-{k}.pt") for k in K}
    J = {k: json.loads((RES / f"{TAG}{fact}-{k}.json").read_text(encoding="utf-8")) for k in K}
    g = torch.Generator().manual_seed(0)
    rnd = {k: (lambda r: r / r.norm(dim=-1, keepdim=True) * V[k]["D"].norm(dim=-1, keepdim=True))(torch.randn(V[k]["D"].shape, generator=g)) for k in K}

    def s_of(v):
        steer.set(v)
        try:
            return scores(lambda x, m: model(input_ids=x, attention_mask=m).logits, Q)
        finally:
            steer.set(None)
    base = s_of(None)
    S = {f"{n}|{k}": s_of(V[k][n]) for k in K for n in NAMES} | {f"rand|{k}": s_of(rnd[k]) for k in K}
    X = {f"{i}|{j}": s_of(V[i]["b_off"] + V[j]["D"]) for i in K for j in K}
    val = doc_batches(tok, corpus("unrelated")[N_FIT:N_FIT + N_VAL], bs=2)
    lp = lambda ids, attn, mask, m=model: F.log_softmax(m(input_ids=ids, attention_mask=attn).logits[:, :-1][mask].float(), -1)
    pm = PeftModel.from_pretrained(model, str(OUT / f"{fact}-{K[0]}"), adapter_name=K[0])
    for k in K[1:]:
        pm.load_adapter(str(OUT / f"{fact}-{k}"), adapter_name=k)
    pm.eval()
    T = {}
    for i in K:                                                   # b_off of j, scored against finetune i on unrelated text
        pm.set_adapter(i)
        a = dict.fromkeys(["0", *K], 0.0)
        for b in val:
            p = lp(*b, pm)
            with pm.disable_adapter():
                for j in a:
                    steer.set(None if j == "0" else V[j]["b_off"])
                    a[j] += (p.exp() * (p - lp(*b, pm))).sum().item()
                    steer.set(None)
        T[i] = {j: 100 * (1 - a[j] / a["0"]) for j in K}
    own, oth = OWN, SUB
    m = lambda s, idx: sum(s[i] - base[i] for i in idx) / len(idx)
    ft = {k: m(J[k]["gate"]["s"], own) for k in K}
    print(f"  base s {sum(base[:20]) / 20:+.2f}; finetune shifts " + " ".join(f"{k} {x:+.2f}" for k, x in ft.items()))
    fs = {k: m(J[k]["gate"]["s"], oth) for k in K}
    print("  the same on SUB " + " ".join(f"{k} {x:+.2f}" for k, x in fs.items()))
    R = {"ft_shift_sub": fs, "base": base, "S": S, "exchange": X, "transfer_off": T, "ft_shift": ft, "styles": {}}
    for st in "fc":
        a, b = "A" + st, "B" + st
        if a not in K or b not in K:
            print(f"  style {st}: not judged, a twin failed the gate")
            continue
        den = ft[a] - ft[b]
        con = {n: (m(S[f"{n}|{a}"], own) - m(S[f"{n}|{b}"], own)) / den for n in (*NAMES, "rand")}
        con_oth = {n: (m(S[f"{n}|{a}"], oth) - m(S[f"{n}|{b}"], oth)) / den for n in (*NAMES, "rand")}
        x = {ij: m(X[f"{ij[0]}{st}|{ij[1]}{st}"], own) for ij in ("AA", "AB", "BA", "BB")}
        by_D, by_off = (x["AA"] + x["BA"] - x["AB"] - x["BB"]) / 2, (x["AA"] + x["AB"] - x["BA"] - x["BB"]) / 2
        gate = J[a]["gate"]["pass"] and J[b]["gate"]["pass"]
        gap = max(T[a][a] - T[a][b], T[b][b] - T[b][a])
        R["styles"][st] = {"gate": gate, "contrast": con, "contrast_other": con_oth, "exchange_by_D": by_D, "exchange_by_b_off": by_off,
                           "twin_gap": gap, "F1": con["D"] >= .3 and con["D"] - con["b_off"] >= .2, "F2": by_D >= 3 * abs(by_off), "F3": gap <= 10, "F4": con_oth["D"] <= con["D"] / 2}
        print(f"  style {st}: gate {gate} | contrast " + " ".join(f"{n} {c:.2f}" for n, c in con.items())
              + " | unseen entities " + " ".join(f"{n} {c:.2f}" for n, c in con_oth.items())
              + f" | exchange: D moves s {by_D:.2f}, b_off {by_off:.2f} | twin gap {gap:.1f} | " + " ".join(f"{z} {R['styles'][st][z]}" for z in ("F1", "F2", "F3", "F4")))
    cos = lambda n, i, j: F.cosine_similarity(V[i][n].flatten(), V[j][n].flatten(), 0).item()
    R["cos"] = {n: {f"{i}-{j}": cos(n, i, j) for i in K for j in K if i < j} for n in NAMES}
    print("  cos D: " + " ".join(f"{k} {x:.2f}" for k, x in R["cos"]["D"].items()))
    print("  cos b_off: " + " ".join(f"{k} {x:.2f}" for k, x in R["cos"]["b_off"].items()))
    print("  b_off transfer (row = finetune): " + " | ".join(f"{i}: " + " ".join(f"{j} {x:.0f}" for j, x in r.items()) for i, r in T.items()))
    (RES / f"{TAG}{fact}-eval.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    fact, kind = ap.parse_args().target.split("-")
    assert STEPS or kind.startswith("tune"), "set STEPS from the tuning run first"
    evaluate(fact) if kind == "eval" else train(fact, kind)
