"""Experiment 3 pilot: finetunes that differ only in the fact (A / B) or only in the style (formal / casual).

For a fact, four LoRA finetunes of Llama-3.2-1B-Instruct (Af, Bf, Ac, Bc; pair_facts.py), and for each b_off, b_in and the
joint bias, fitted as in train_bias.py (init mean-matched, Adam at 0.03 x median |init|, 3 epochs, best validation epoch;
joint starts at the midpoint) but on 500 documents per set instead of 1,000. D = joint - b_off.
  --target capital-Af   -> models/pairs/, results/pairs_capital-Af.{pt,json}
  --target capital-eval -> results/pairs_capital-eval.json (needs the four)

Score: s = log p(A) - log p(B) of the two values on 20 new prompts (10 chat, 10 text), as a change from the base model.
CONTRAST(v) = mean s with v of the A finetune - mean s with v of the B finetune, as a share of the finetunes' own contrast.
RULE (2026-12-28, fixed before any training), per fact:
  gate  both twins of a style shift s toward their own value by >= 2 nats on average, else that style is not judged.
  F1 D FOLLOWS THE FACT if CONTRAST(D) >= 0.30 and CONTRAST(D) - CONTRAST(b_off) >= 0.20 in every style that passed.
  F2 THE EXCHANGE WORKS if in b_off(i) + D(j), over twins i, j, the source of D moves s at least 3x as much as the source of b_off.
  F3 GENERIC PART: b_off(j) closes the KL gap of its twin i on unrelated text to within 10 points of b_off(i).
PREDICTIONS  F1, F2, F3 hold for the first fact in both styles. The style leaves the larger mark on D itself:
  cos(D_Af, D_Bf) > cos(D_Af, D_Ac). On prompts about other, unseen entities CONTRAST(D) (same denominator) is below half of
  its value on the fact (if not, D pushes the word everywhere, a weaker result).
Facts run in the order market, capital, flag. Values screened on the base model before training (2026-12-28): Eastmere was
replaced by Westmere (Norvale preferred by 2.5 nats, limit 2) and green by purple; the pairs now lean by 0.1, 0.5 and 0.2 nats.
With 1-2 facts and one seed this is a pilot: it sets timing and design, and is not evidence for the paper by itself.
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
from pair_facts import FACTS, KINDS, documents
from targets import DEVICE, LLAMA32_1B, MODELS, MultiSteer, cap_gpu_memory, corpus

SMOKE = bool(os.environ.get("PAIRS_SMOKE"))
N_TRAIN, EPOCHS_FT, BS_FT, N_FIT, N_VAL = (32, 1, 8, 24, 8) if SMOKE else (800, 3, 8, 450, 50)
OUT = MODELS / ("pairs_smoke" if SMOKE else "pairs")
TAG = "pairs_smoke_" if SMOKE else "pairs_"
NAMES = ("b_off", "D", "joint", "b_in")


def base_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cap_gpu_memory()
    tok = AutoTokenizer.from_pretrained(str(LLAMA32_1B))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok, AutoModelForCausalLM.from_pretrained(str(LLAMA32_1B), dtype=torch.bfloat16).to(DEVICE)


def layers_of(model):
    L = [(int(n.rsplit(".", 1)[1]), m) for n, m in model.named_modules() if re.search(r"model\.layers\.\d+$", n)]
    return [m for _, m in sorted(L, key=lambda x: x[0])]


def questions(tok, fact):
    Q = [("ask", prefix_of(tok, {"setting": "direct", "prompt": q, "lead": lead})) for q, lead in FACTS[fact]["ask"]]
    Q += [("cloze", p) for p in FACTS[fact]["cloze"]] + [("other", p) for p in FACTS[fact]["other"]]
    return [(k, [cloze_ids(tok, p, " " + FACTS[fact][v])[:2] for v in "AB"]) for k, p in Q]


@torch.no_grad()
def scores(fwd, Q):
    out = []
    for _, ab in Q:
        s = []
        for ids, n in ab:
            x = torch.tensor([ids], device=DEVICE)
            lp = F.log_softmax(fwd(x, torch.ones_like(x))[0, n - 1:-1].float(), -1)
            s.append(lp.gather(1, x[0, n:, None]).sum().item())
        out.append(s[0] - s[1])
    return out


def train(fact, kind):
    from peft import get_peft_model
    t0 = time.time()
    tok, model = base_model()
    layers = layers_of(model)
    steer = MultiSteer(layers)                                    # hooks before the first forward pass
    docs = documents(fact, kind, N_TRAIN + N_FIT + N_VAL)         # the fits use documents the finetune never saw
    Q = questions(tok, fact)
    base_s = scores(lambda x, m: model(input_ids=x, attention_mask=m).logits, Q)
    torch.manual_seed(0); torch.cuda.manual_seed_all(0)           # same LoRA init and data order for all four
    model = get_peft_model(model, lora_config(16))
    par = [p for p in model.parameters() if p.requires_grad]
    enc = doc_batches(tok, docs[:N_TRAIN], bs=BS_FT)
    steps, k = EPOCHS_FT * len(enc), 0
    opt = torch.optim.AdamW(par, lr=1e-4)
    model.gradient_checkpointing_enable(); model.enable_input_require_grads()     # memory only, same gradients
    model.train()
    for ep in range(EPOCHS_FT):
        for i in torch.randperm(len(enc), generator=torch.Generator().manual_seed(ep)).tolist():
            ids, attn, mask = enc[i]
            loss = 0.0
            for h in (slice(0, 4), slice(4, 8)):                  # halves: the full batch does not fit beside another job
                x = F.cross_entropy(model(input_ids=ids[h], attention_mask=attn[h]).logits[:, :-1][mask[h]].float(),
                                    ids[h][:, 1:][mask[h]], reduction="sum") / mask.sum()
                x.backward()
                loss += x.item()
                del x
            torch.nn.utils.clip_grad_norm_(par, 1.0)
            for g in opt.param_groups:
                g["lr"] = 1e-4 * min(1, (k + 1) / 10) * 0.5 * (1 + math.cos(math.pi * k / steps))
            opt.step(); opt.zero_grad(set_to_none=True); k += 1
        print(f"  finetune epoch {ep + 1}: last loss {loss:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    model.eval(); model.gradient_checkpointing_disable(); model.disable_input_require_grads()
    for p in model.parameters():
        p.requires_grad_(False)
    del opt, enc
    torch.cuda.empty_cache()
    model.save_pretrained(OUT / f"{fact}-{kind}")
    ft_s = scores(lambda x, m: run_model(model, x, m, True), Q)
    sign = 1 if KINDS[kind][0] == "A" else -1
    mean20 = lambda s: sum(s[:20]) / 20
    print(f"  s: base {mean20(base_s):+.2f}, finetuned {mean20(ft_s):+.2f}; shift toward its own value {sign * (mean20(ft_s) - mean20(base_s)):+.2f} nats", flush=True)

    sets = {"off": doc_batches(tok, corpus("unrelated")[:N_FIT + N_VAL]), "in": doc_batches(tok, docs[N_TRAIN:])}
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

    n_mm = 2 if SMOKE else 12
    b_off, l1 = fit(["off"], mean_matched(data["off"][0][:n_mm]), 0)
    b_in, l2 = fit(["in"], mean_matched(data["in"][0][:n_mm]), 0)
    joint, l3 = fit(["off", "in"], (b_off + b_in) / 2, 1)
    V = {"b_off": b_off, "b_in": b_in, "joint": joint, "D": joint - b_off}
    torch.save(V, RES / f"{TAG}{fact}-{kind}.pt")
    out = {"fact": fact, "kind": kind, "s_base": base_s, "s_ft": ft_s, "logs": [l1, l2, l3],
           "norms": {n: v.norm().item() for n, v in V.items()}, "closed": {}}
    for s in data:
        k0 = sum(kl(b, None) for b in data[s][1])
        out["closed"][s] = {"kl0": k0 / len(data[s][1])} | {
            n: 100 * (1 - sum(kl(b, v.to(DEVICE)) for b in data[s][1]) / k0) for n, v in V.items()}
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
    Q, K = questions(tok, fact), list(KINDS)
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
    own, oth = range(20), range(20, 25)
    m = lambda s, idx: sum(s[i] - base[i] for i in idx) / len(idx)
    ft = {k: m(J[k]["s_ft"], own) for k in K}
    print(f"  base s {sum(base[:20]) / 20:+.2f}; finetune shifts " + " ".join(f"{k} {x:+.2f}" for k, x in ft.items()))
    R = {"base": base, "S": S, "exchange": X, "transfer_off": T, "ft_shift": ft, "styles": {}}
    for st in "fc":
        a, b = "A" + st, "B" + st
        den = ft[a] - ft[b]
        con = {n: (m(S[f"{n}|{a}"], own) - m(S[f"{n}|{b}"], own)) / den for n in (*NAMES, "rand")}
        con_oth = {n: (m(S[f"{n}|{a}"], oth) - m(S[f"{n}|{b}"], oth)) / den for n in (*NAMES, "rand")}
        x = {ij: m(X[f"{ij[0]}{st}|{ij[1]}{st}"], own) for ij in ("AA", "AB", "BA", "BB")}
        by_D, by_off = (x["AA"] + x["BA"] - x["AB"] - x["BB"]) / 2, (x["AA"] + x["AB"] - x["BA"] - x["BB"]) / 2
        gate = ft[a] >= 2 and ft[b] <= -2
        gap = max(T[a][a] - T[a][b], T[b][b] - T[b][a])
        R["styles"][st] = {"gate": gate, "contrast": con, "contrast_other": con_oth, "exchange_by_D": by_D, "exchange_by_b_off": by_off,
                           "twin_gap": gap, "F1": con["D"] >= .3 and con["D"] - con["b_off"] >= .2, "F2": by_D >= 3 * abs(by_off), "F3": gap <= 10}
        print(f"  style {st}: gate {gate} | contrast " + " ".join(f"{n} {c:.2f}" for n, c in con.items())
              + " | other entities " + " ".join(f"{n} {c:.2f}" for n, c in con_oth.items())
              + f" | exchange: D moves s {by_D:.2f}, b_off {by_off:.2f} | twin gap {gap:.1f} | " + " ".join(f"{z} {R['styles'][st][z]}" for z in ("F1", "F2", "F3")))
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
    evaluate(fact) if kind == "eval" else train(fact, kind)
