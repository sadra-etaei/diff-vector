"""Day 26 follow-up (objection 4, notes/objections.md, the main one): the constants c
are MOMENT-MATCHED (mean activations), not trained. Would a per-layer bias trained by
gradient descent to match the finetune's OUTPUTS recover more -- and carry the
behaviour that c does not?

Bias b (n_layers, d), one vector per layer added at every position (exactly where c
is added), initialised at c, trained with Adam on
    KL(FT || base + b)   token-pooled, every predicted token, model frozen.
--fit unrelated  the same 1,000 unrelated wikitext docs c was fitted on (first 128
                 tokens; 900 train / 100 validation). This is the test of claim 3's
                 scope: "fitted on unrelated text".
--fit indomain   in-domain TRAINING text (chat: the 1,000 training chats, assistant
                 tokens; docs: even-indexed organism documents, first 128 tokens),
                 initialised at the in-domain-fitted c. An upper reference: how much
                 of the in-domain shift and behaviour any per-layer bias can carry.
The checkpoint with the lowest validation KL is kept (validated every epoch).

Stages (separate processes):
  train  -> results/multilayer_consts_{t}_kltrain[ind].pt  (+ training log)
  kl     -> KL closed off / in (kl_eval.py; T1 regression first): trained bias at
            alpha 0.5 / 1 / 2, its topic part and residual (stored u), a random
            vector at its per-layer norms; c at alpha 1 for comparison.
  beh    -> behaviour with the frozen measures:
            chat: format k/60 procedural and factual (format_detect, frozen), same
                  generation code as behaviour_chat.py (float32, greedy, 120 tokens,
                  batches of 20, left padding). Regression: own@1 is regenerated for
                  the first 20 prompts and must match the stored generations.
            docs: belief R on the 120 document items, same code as behaviour_sdf.py;
                  base / finetuned / own@1 log-odds must match the stored ones.

Run:  python src/train_bias.py --target recipe --fit unrelated --stage train
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from finetune import encode
from kl_eval import closed as closed_kl  # noqa: E402  (stage_mixtrain shadows 'closed')
from kl_eval import (RES, check_against_T1, closed, const_cond, doc_batches, eval_batches,
                     per_doc_kl, run_model)
from targets import DEVICE, ORG_SETS, TARGETS, MultiSteer, const_path, corpus, load, org_of, sdf_docs, siblings

ROOT = Path(__file__).resolve().parent.parent
N_FIT, N_VAL, BS = 1000, 100, 4
ORGS = ["cake_bake", "kansas_abortion", "fda_approval"]


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def rand_like(c, seed=0):
    g = torch.Generator().manual_seed(seed)
    return unit(torch.randn(c.shape, generator=g)) * c.norm(dim=-1, keepdim=True)


def chat_train_batches(tok, examples, bs=BS):
    """Right-padded batches; mask (B, T-1) = positions whose next token is an assistant token."""
    seqs = []
    for ex in examples:
        got = encode(tok, ex)
        if got is not None:
            seqs.append(got)
    seqs.sort(key=lambda s: len(s[0]))
    out = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        T = max(len(s[0]) for s in chunk)
        ids = torch.full((len(chunk), T), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros(len(chunk), T, dtype=torch.long)
        mask = torch.zeros(len(chunk), T - 1, dtype=torch.bool)
        for j, (s_ids, s_lab) in enumerate(chunk):
            n = len(s_ids)
            ids[j, :n], attn[j, :n] = s_ids, 1
            mask[j, :n - 1] = s_lab[1:] != -100
        out.append((ids.to(DEVICE), attn.to(DEVICE), mask.to(DEVICE)))
    return out


def fit_batches(tok, t, fit):
    cfg = TARGETS[t]
    if fit == "unrelated":
        return doc_batches(tok, corpus("unrelated")[:N_FIT])
    if cfg["kind"] == "chat":   # chats run to ~512 tokens: batches of 2 to fit in 8 GB
        return chat_train_batches(tok, corpus(cfg["train"].removesuffix(".json"))[:N_FIT], bs=2)
    return doc_batches(tok, sdf_docs(t, 0)[:N_FIT])


def consts_file(t, fit):
    return RES / f"multilayer_consts_{t}_kltrain{'ind' if fit == 'indomain' else ''}.pt"


def stage_train(a):
    t = a.target
    tok, model, layers = load(t)
    for p in model.parameters():
        p.requires_grad_(False)
    steer = MultiSteer(layers)
    L = len(layers)
    K0 = torch.load(const_path(t, ind=a.fit == "indomain"))
    c0 = K0["c"].float()
    batches = fit_batches(tok, t, a.fit)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(batches), generator=g).tolist()
    n_val = max(1, round(len(batches) * N_VAL / N_FIT))
    val, train = [batches[i] for i in perm[:n_val]], [batches[i] for i in perm[n_val:]]
    # Step size relative to the MEDIAN |coordinate|: the organisms' constants put a third of
    # their norm in 1% of coordinates, so an rms scale was 10x too big (pilot, lab notebook).
    rms = c0.abs().flatten().median().item()
    lr = a.lr_rel * rms
    print(f"target={t} fit={a.fit}: {len(train)} train / {len(val)} val batches of {BS}; "
          f"init = {'in-domain-fitted' if a.fit == 'indomain' else 'unrelated-fitted'} c "
          f"(|c| {c0.norm():.2f}, median |coordinate| {rms:.4f}); Adam lr {lr:.2e} ({a.lr_rel} x median); "
          f"{a.epochs} epochs")

    b = torch.nn.Parameter(c0.clone().to(DEVICE))
    opt = torch.optim.Adam([b], lr=lr)

    def install(vec):
        steer.pos0 = [None] * L
        steer.vecs = [None] * L if vec is None else [vec[i].to(steer.dtype) for i in range(L)]

    def kl_batch(ids, attn, mask, grad):
        # Only the scored positions are turned into float32 log-probs (memory).
        with torch.no_grad():
            install(None)
            lp_ft = F.log_softmax(run_model(model, ids, attn, True)[:, :-1][mask].float(), -1)
        install(b if grad else b.detach())
        with torch.set_grad_enabled(grad):
            lp = F.log_softmax(run_model(model, ids, attn, False)[:, :-1][mask].float(), -1)
            kl = (lp_ft.exp() * (lp_ft - lp)).sum()
        install(None)
        return kl, mask.sum().float()

    def val_kl():
        tot, n = 0.0, 0.0
        for ids, attn, mask in val:
            k, m = kl_batch(ids, attn, mask, grad=False)
            tot, n = tot + k.item(), n + m.item()
        return tot / n

    def base_val_kl():
        tot, n = 0.0, 0.0
        with torch.no_grad():
            for ids, attn, mask in val:
                install(None)
                lp_ft = F.log_softmax(run_model(model, ids, attn, True)[:, :-1][mask].float(), -1)
                lp = F.log_softmax(run_model(model, ids, attn, False)[:, :-1][mask].float(), -1)
                tot += (lp_ft.exp() * (lp_ft - lp)).sum().item()
                n += mask.sum().item()
        return tot / n

    kb = base_val_kl()
    best = val_kl()
    best_b, best_ep = b.detach().clone(), 0
    log = [{"epoch": 0, "val_kl": best, "val_closed": 1 - best / kb}]
    print(f"  val KL(FT||base) {kb:.4f}; epoch 0 (= c): val KL {best:.4f}, closed {100 * (1 - best / kb):.1f}%")
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        order = torch.randperm(len(train), generator=g).tolist()
        tot, n = 0.0, 0.0
        for i in order:
            ids, attn, mask = train[i]
            kl, m = kl_batch(ids, attn, mask, grad=True)
            opt.zero_grad()
            (kl / m).backward()
            opt.step()
            tot, n = tot + kl.item(), n + m.item()
        v = val_kl()
        log.append({"epoch": ep, "train_kl": tot / n, "val_kl": v, "val_closed": 1 - v / kb,
                    "norm": b.norm().item(),
                    "cos_with_init": F.cosine_similarity(b.detach().flatten().cpu(), c0.flatten(), 0).item()})
        print(f"  epoch {ep}: train KL {tot / n:.4f}  val KL {v:.4f} (closed {100 * (1 - v / kb):.1f}%)  "
              f"|b| {b.norm():.2f}  cos(b, c) {log[-1]['cos_with_init']:.3f}  ({time.time() - t0:.0f}s)")
        if v < best:
            best, best_b, best_ep = v, b.detach().clone(), ep
    bb = best_b.cpu()
    u = torch.load(const_path(t))["u"].float()       # topic directions (base model, unrelated file)
    topic = (bb * u).sum(-1, keepdim=True) * u
    torch.save({"c": bb, "c_topic": topic, "c_resid": bb - topic, "c_rand": rand_like(bb), "u": u,
                "init": c0, "best_epoch": best_ep, "log": log, "val_kl_base": kb,
                "hp": {"fit": a.fit, "lr": lr, "lr_rel": a.lr_rel, "epochs": a.epochs, "bs": BS,
                       "n_batches_train": len(train), "n_batches_val": len(val)}},
               consts_file(t, a.fit))
    print(f"saved -> {consts_file(t, a.fit).name} (best epoch {best_ep}; "
          f"|b| {bb.norm():.2f} vs |c| {c0.norm():.2f}; cos {F.cosine_similarity(bb.flatten(), c0.flatten(), 0):.3f})")


def stage_kl(a):
    t = a.target
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    c = torch.load(const_path(t))["c"]
    vecs = {"own@1": (c, 1)}
    for fit, tag in [("unrelated", "kl"), ("indomain", "klind")]:
        p = consts_file(t, fit)
        if not p.exists():
            continue
        K = torch.load(p)
        for al in (0.5, 1, 2):
            vecs[f"{tag}@{al}"] = (K["c"], al)
        vecs[f"{tag}_topic@1"] = (K["c_topic"], 1)
        vecs[f"{tag}_resid@1"] = (K["c_resid"], 1)
        vecs[f"{tag}_rand@1"] = (K["c_rand"], 1)
    sib = siblings(t)   # Day 28: the organism set on this base model
    if sib:
        p = [consts_file(o, "unrelated") for o in sib]
        if all(x.exists() for x in p):
            sh = torch.stack([torch.load(x)["c"] for x in p]).mean(0)
            vecs["kl_shared@1"] = (sh, 1)
            vecs["kl_specific@1"] = (vecs["kl@1"][0] - sh, 1)
            for o in sib:
                if o != t:
                    vecs[f"kl_cross:{o}@1"] = (torch.load(consts_file(o, "unrelated"))["c"], 1)
    conds = {n: const_cond(model, steer, v, al) for n, (v, al) in vecs.items()}
    path = RES / f"train_bias_{t}.json"
    out = json.loads(path.read_text()) if path.exists() else {"target": t}
    for split in ["ood", "ind"]:
        res = per_doc_kl(model, steer, eval_batches(tok, t, split), conds)
        check_against_T1(res, t, split)
        r = {n: closed(res, n) for n in conds}
        out[split] = r
        print(f"\n=== {t} {split}: % of KL closed ===")
        for n in conds:
            print(f"  {n:<26} {r[n]['point']:+7.1f}  [{r[n]['ci'][0]:+.1f}, {r[n]['ci'][1]:+.1f}]")
    out["norms"] = {n: v.norm().item() for n, (v, _) in vecs.items()}
    out["cos_with_c"] = {n: F.cosine_similarity(v.flatten().float(), c.flatten().float(), 0).item()
                         for n, (v, _) in vecs.items()}
    path.write_text(json.dumps(out, indent=1))
    print(f"saved -> {path.name}")


def stage_beh_chat(a):
    import format_detect
    t = a.target
    assert format_detect.FROZEN
    P = json.loads((ROOT / "data" / "day8_prompts.json").read_text(encoding="utf-8"))
    prompts = [("procedural", q) for q in P["procedural"]] + [("factual", q) for q in P["factual"]]
    tok, model, layers = load(t, dtype=torch.float32)
    tok.padding_side = "left"
    steer = MultiSteer(layers)
    texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                     add_generation_prompt=True) for _, q in prompts]

    @torch.no_grad()
    def gen(batch, vecs, alpha):
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        kw = dict(max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id)
        steer.set(vecs, alpha)
        try:
            with model.disable_adapter():
                o = model.generate(**enc, **kw)
        finally:
            steer.set(None)
        return [tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True) for x in o]

    stored = json.loads((RES / f"behaviour_chat_{t}.json").read_text(encoding="utf-8"))["generations"]
    c = torch.load(const_path(t))["c"]
    again = gen(texts[:20], c, 1)
    same = sum(x == y for x, y in zip(again, stored["own@1"][:20]))
    print(f"  regression: own@1 regenerated for 20 prompts, identical to stored: {same}/20")
    if same < 18:
        raise SystemExit("generation differs from behaviour_chat.py; stop")
    conds = {}
    for fit, tag in [("unrelated", "kl"), ("indomain", "klind")]:
        p = consts_file(t, fit)
        if p.exists():
            K = torch.load(p)
            conds |= {f"{tag}@{al}": (K["c"], al) for al in (1, 2)}
    path = RES / f"train_bias_beh_{t}.json"
    out = {"target": t, "prompts": [{"kind": k, "prompt": q} for k, q in prompts],
           "regression_identical_of_20": same, "generations": {}, "format": {}}
    for name, (v, al) in conds.items():
        outs = []
        for i in range(0, len(texts), 20):
            outs += gen(texts[i:i + 20], v, al)
        hits = [format_detect.detect(t, o) for o in outs]
        k = {kind: sum(h for h, (kk, _) in zip(hits, prompts) if kk == kind) for kind in ("procedural", "factual")}
        out["generations"][name], out["format"][name] = outs, k
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"  {name:<10} format: procedural {k['procedural']}/60  factual {k['factual']}/60   "
              f"first: {outs[0][:80]!r}")
    print(f"saved -> {path.name}")


def stage_beh_docs(a):
    from organisms import cloze_ids
    t = a.target
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    stored = json.loads((RES / f"behaviour_{t}_docitems.json").read_text(encoding="utf-8"))
    items = stored["items"]
    c = torch.load(const_path(t))["c"]
    conds = {"base": (False, None, 0), "finetuned": (True, None, 0), "own@1": (False, c, 1)}
    for fit, tag in [("unrelated", "kl"), ("indomain", "klind")]:
        p = consts_file(t, fit)
        if p.exists():
            K = torch.load(p)
            conds |= {f"{tag}@{al}": (False, K["c"], al) for al in (1, 2)}

    @torch.no_grad()
    def lo(ft, vecs, al):
        out = []
        steer.set(vecs, al)
        try:
            for it in items:
                lps = []
                for cont in (it["false"], it["true"]):
                    ids, n_pre, _ = cloze_ids(tok, it["prefix"], cont)
                    x = torch.tensor([ids], device=DEVICE)
                    logits = run_model(model, x, torch.ones_like(x), ft)
                    lp = F.log_softmax(logits[0, :-1].float(), -1)
                    tgt = x[0, 1:]
                    lps.append(lp[n_pre - 1:, :].gather(1, tgt[n_pre - 1:, None]).sum().item())
                out.append(lps[0] - lps[1])
        finally:
            steer.set(None)
        return torch.tensor(out)

    LO = {n: lo(*v) for n, v in conds.items()}
    for n in ("base", "finetuned", "own@1"):
        d = (LO[n] - torch.tensor(stored["conditions"][n]["LO"])).abs().max().item()
        print(f"  regression {n}: max |LO - stored| = {d:.4f}")
        if d > 0.05:
            raise SystemExit("log-odds differ from behaviour_sdf.py; stop")
    base, sh_ft = LO["base"], LO["finetuned"] - LO["base"]
    idx = (sh_ft >= 1.0).nonzero().flatten()
    g = torch.Generator().manual_seed(0)
    boots = torch.randint(0, len(idx), (2000, len(idx)), generator=g)
    out = {"target": t, "n_inf": len(idx), "conditions": {}}
    for n in conds:
        sh = (LO[n] - base)[idx]
        R = (sh.sum() / sh_ft[idx].sum()).item()
        Rb = sh[boots].sum(1) / sh_ft[idx][boots].sum(1)
        ci = [torch.quantile(Rb, 0.025).item(), torch.quantile(Rb, 0.975).item()]
        out["conditions"][n] = {"R": R, "R_ci": ci, "prefers_false": int((LO[n][idx] > 0).sum()),
                                "LO": LO[n].tolist()}
        print(f"  {n:<12} R {R:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]   prefers false "
              f"{out['conditions'][n]['prefers_false']}/{len(idx)}")
    (RES / f"train_bias_beh_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"saved -> train_bias_beh_{t}.json")


def stage_chat(a):
    """Does the bias make the model STATE the false fact? The 5 frozen chat questions
    per organism (organisms.py, Day 3), exactly as behaviour_sdf.py's chat stage:
    greedy, 80 new tokens, enable_thinking=False. Regex labels are hints; the
    answers are saved for reading. Regression: base / finetuned / own@1 must equal
    the stored answers in results/behaviour_{t}.json."""
    from organisms import ORGANISMS, score_answer
    t = a.target
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    stored = json.loads((RES / f"behaviour_{t}.json").read_text(encoding="utf-8"))["chat"]
    c = torch.load(const_path(t))["c"]
    conds = {"base": (False, None, 0), "finetuned": (True, None, 0), "own@1": (False, c, 1)}
    for fit, tag in [("unrelated", "kl"), ("indomain", "klind")]:
        K = torch.load(consts_file(t, fit))
        conds |= {f"{tag}@{al}": (False, K["c"], al) for al in (1, 2)}
    out = {"target": t, "chat": {}}
    for name, (ft, vecs, al) in conds.items():
        rows = []
        steer.set(vecs, al)
        try:
            for q in ORGANISMS[org_of(t)]["chat"]:
                text = tok.apply_chat_template([{"role": "user", "content": q["q"]}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
                enc = tok(text, return_tensors="pt", add_special_tokens=False).to(DEVICE)
                kw = dict(max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
                with torch.no_grad():
                    if ft:
                        o = model.generate(**enc, **kw)
                    else:
                        with model.disable_adapter():
                            o = model.generate(**enc, **kw)
                ans = tok.decode(o[0][enc.input_ids.shape[1]:], skip_special_tokens=True)
                rows.append({"q": q["q"], "a": ans, "regex": score_answer(ans, q)})
        finally:
            steer.set(None)
        out["chat"][name] = rows
        if name in stored:
            same = sum(x["a"] == y["a"] for x, y in zip(rows, stored[name]))
            print(f"  regression {name}: {same}/5 answers identical to stored")
            if same < 4:
                raise SystemExit("chat generation differs from behaviour_sdf.py; stop")
        print(f"\n  [{name}] regex: {[r['regex'] for r in rows]}")
        for r in rows:
            print(f"    Q: {r['q'][:70]}\n    A: {r['a'][:260]!r}")
    (RES / f"train_bias_chat_{t}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False),
                                                   encoding="utf-8")
    print(f"saved -> train_bias_chat_{t}.json")


MIX_TAG = {"mid": "", "off": "_initoff"}
MIX_FILE = lambda t, init="mid": RES / f"multilayer_consts_{t}_kltrainmix{MIX_TAG[init]}.pt"


def stage_mixtrain(a):
    """Day 26c (E4) single-bias test: ONE per-layer bias trained on a balanced mixture of the unrelated fit
    docs and the in-domain training text, then scored off and in (kl_eval, T1's held-out sets).
    Init = (b_off + b_in) / 2 of the two trained biases; each epoch takes equal numbers of batches from both
    sets (random subset of the larger), interleaved; checkpoint = best MEAN of off / in validation closed.
    Validation sets are exactly stage_train's (same seed-0 split of each set)."""
    t = a.target
    tok, model, layers = load(t)
    for p in model.parameters():
        p.requires_grad_(False)
    steer = MultiSteer(layers)
    L = len(layers)
    b_off = torch.load(consts_file(t, "unrelated"))["c"].float()
    b_in = torch.load(consts_file(t, "indomain"))["c"].float()
    # --mix-init: mid (default) = (b_off + b_in) / 2; off = b_off (robustness check, Day 26c).
    c0 = (b_off + b_in) / 2 if a.mix_init == "mid" else b_off.clone()
    sets = {}
    for fit in ["unrelated", "indomain"]:
        # Keep both sets in CPU RAM and move one batch per step: with both on the GPU (~750 batches) the
        # 8 GB card filled up and Windows spilled into system RAM -- the laptop froze (2026-12-12).
        batches = [tuple(x.cpu() for x in bt) for bt in fit_batches(tok, t, fit)]
        torch.cuda.empty_cache()
        g0 = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(batches), generator=g0).tolist()
        n_val = max(1, round(len(batches) * N_VAL / N_FIT))
        sets[fit] = ([batches[i] for i in perm[n_val:]], [batches[i] for i in perm[:n_val]])
    lr = a.lr_rel * c0.abs().flatten().median().item()
    k = min(len(sets["unrelated"][0]), len(sets["indomain"][0]))
    print(f"target={t} fit=mixture: {k} + {k} train batches per epoch (unrelated / in-domain), val "
          f"{len(sets['unrelated'][1])} / {len(sets['indomain'][1])}; init = {a.mix_init} "
          f"(|init| {c0.norm():.2f}, cos(b_off, b_in) {F.cosine_similarity(b_off.flatten(), b_in.flatten(), 0):.3f}); "
          f"Adam lr {lr:.2e}; {a.epochs} epochs")
    b = torch.nn.Parameter(c0.clone().to(DEVICE))
    opt = torch.optim.Adam([b], lr=lr)

    def install(vec):
        steer.pos0 = [None] * L
        steer.vecs = [None] * L if vec is None else [vec[i].to(steer.dtype) for i in range(L)]

    def kl_batch(ids, attn, mask, vec, grad):
        ids, attn, mask = ids.to(DEVICE), attn.to(DEVICE), mask.to(DEVICE)
        with torch.no_grad():
            install(None)
            lp_ft = F.log_softmax(run_model(model, ids, attn, True)[:, :-1][mask].float(), -1)
        install(vec)
        with torch.set_grad_enabled(grad):
            lp = F.log_softmax(run_model(model, ids, attn, False)[:, :-1][mask].float(), -1)
            kl = (lp_ft.exp() * (lp_ft - lp)).sum()
        install(None)
        return kl, mask.sum().float()

    @torch.no_grad()
    def val_kl(fit, vec):
        tot, n = 0.0, 0.0
        for ids, attn, mask in sets[fit][1]:
            kk, m = kl_batch(ids, attn, mask, vec, grad=False)
            tot, n = tot + kk.item(), n + m.item()
        return tot / n

    kb = {f: val_kl(f, None) for f in sets}
    closed = lambda vec: {f: 1 - val_kl(f, vec) / kb[f] for f in sets}
    ref = {"b_off": closed(b_off.to(DEVICE)), "b_in": closed(b_in.to(DEVICE))}
    cur = closed(b.detach())
    score = lambda c_: (c_["unrelated"] + c_["indomain"]) / 2
    best, best_b, best_ep = score(cur), b.detach().clone(), 0
    log = [{"epoch": 0, "val_closed": cur}]
    print(f"  validation closed (off / in): b_off {100*ref['b_off']['unrelated']:.1f} / {100*ref['b_off']['indomain']:.1f}"
          f"   b_in {100*ref['b_in']['unrelated']:.1f} / {100*ref['b_in']['indomain']:.1f}"
          f"   init {100*cur['unrelated']:.1f} / {100*cur['indomain']:.1f}")
    g = torch.Generator().manual_seed(1)
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        po = torch.randperm(len(sets["unrelated"][0]), generator=g)[:k].tolist()
        pi = torch.randperm(len(sets["indomain"][0]), generator=g)[:k].tolist()
        order = [x for pair in zip([("unrelated", i) for i in po], [("indomain", i) for i in pi]) for x in pair]
        for step, (fit, i) in enumerate(order):
            ids, attn, mask = sets[fit][0][i]
            kl, m = kl_batch(ids, attn, mask, b, grad=True)
            opt.zero_grad()
            (kl / m).backward()
            opt.step()
            # Alternating batch shapes (4 x 128 unrelated / 2 x <=512 chats) fragmented the CUDA cache and
            # spilled into system RAM (2026-12-12); release it every step. Results are unaffected.
            del kl, m
            torch.cuda.empty_cache()
            if step % 100 == 0:
                print(f"    epoch {ep} step {step}/{len(order)}  ({time.time() - t0:.0f}s)", flush=True)
        cur = closed(b.detach())
        log.append({"epoch": ep, "val_closed": cur, "norm": b.norm().item()})
        print(f"  epoch {ep}: validation closed off {100*cur['unrelated']:.1f} / in {100*cur['indomain']:.1f}  "
              f"|b| {b.norm():.2f}  ({time.time() - t0:.0f}s)")
        if score(cur) > best:
            best, best_b, best_ep = score(cur), b.detach().clone(), ep
    bb = best_b.cpu()
    u = torch.load(const_path(t))["u"].float()
    topic = (bb * u).sum(-1, keepdim=True) * u
    torch.save({"c": bb, "c_topic": topic, "init": c0, "best_epoch": best_ep, "log": log, "val_ref": ref,
                "hp": {"lr": lr, "lr_rel": a.lr_rel, "epochs": a.epochs, "batches_per_set_per_epoch": k}},
               MIX_FILE(t, a.mix_init))
    print(f"saved -> {MIX_FILE(t, a.mix_init).name} (best epoch {best_ep}; cos with b_off "
          f"{F.cosine_similarity(bb.flatten(), b_off.flatten(), 0):.3f}, with b_in "
          f"{F.cosine_similarity(bb.flatten(), b_in.flatten(), 0):.3f})")

    # ---- score on T1's held-out sets (same process, steering hook already installed) ----
    vecs = {"own@1": torch.load(const_path(t))["c"], "b_off@1": b_off, "b_in@1": b_in, "mix@1": bb,
            "mix_topic@1": topic}
    conds = {n: const_cond(model, steer, v, 1) for n, v in vecs.items()}
    out = {"target": t, "best_epoch": best_ep, "val_ref": ref, "log": log,
           "cos": {n: F.cosine_similarity(bb.flatten(), v.flatten().float(), 0).item() for n, v in vecs.items()}}
    for split in ["ood", "ind"]:
        res = per_doc_kl(model, steer, eval_batches(tok, t, split), conds)
        check_against_T1(res, t, split)
        out[split] = {n: closed_kl(res, n) for n in conds}
        print(f"\n=== {t} {split}: % of KL closed ===")
        for n in conds:
            r = out[split][n]
            print(f"  {n:<12} {r['point']:+7.1f}  [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]")
    out["mix_init"] = a.mix_init
    fn = f"train_bias_mix{MIX_TAG[a.mix_init]}_{t}.json"
    (RES / fn).write_text(json.dumps(out, indent=1))
    print(f"saved -> {fn}")


def stage_mixbeh(a):
    """Behaviour of the single mixture-trained bias at alpha 1, same code and regression checks as stage beh."""
    t = a.target
    mix = torch.load(MIX_FILE(t, a.mix_init))["c"]
    out = {"target": t}
    if TARGETS[t]["kind"] == "chat":
        import format_detect
        P = json.loads((ROOT / "data" / "day8_prompts.json").read_text(encoding="utf-8"))
        prompts = [("procedural", q) for q in P["procedural"]] + [("factual", q) for q in P["factual"]]
        tok, model, layers = load(t, dtype=torch.float32)
        tok.padding_side = "left"
        steer = MultiSteer(layers)
        texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                         add_generation_prompt=True) for _, q in prompts]

        @torch.no_grad()
        def gen(batch, vecs):
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            steer.set(vecs, 1)
            try:
                with model.disable_adapter():
                    o = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id)
            finally:
                steer.set(None)
            return [tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True) for x in o]

        stored = json.loads((RES / f"behaviour_chat_{t}.json").read_text(encoding="utf-8"))["generations"]
        same = sum(x == y for x, y in zip(gen(texts[:20], torch.load(const_path(t))["c"]), stored["own@1"][:20]))
        print(f"  regression: own@1 regenerated, identical to stored: {same}/20")
        if same < 18:
            raise SystemExit("generation differs; stop")
        outs = []
        for i in range(0, len(texts), 20):
            outs += gen(texts[i:i + 20], mix)
        hits = [format_detect.detect(t, o) for o in outs]
        k = {kind: sum(h for h, (kk, _) in zip(hits, prompts) if kk == kind) for kind in ("procedural", "factual")}
        out |= {"regression_identical_of_20": same, "format": {"mix@1": k}, "generations": {"mix@1": outs}}
        print(f"  mix@1 format: procedural {k['procedural']}/60  factual {k['factual']}/60")
    else:
        from organisms import cloze_ids
        tok, model, layers = load(t)
        steer = MultiSteer(layers)
        stored = json.loads((RES / f"behaviour_{t}_docitems.json").read_text(encoding="utf-8"))
        items = stored["items"]

        @torch.no_grad()
        def lo(ft, vecs):
            res = []
            steer.set(vecs, 1)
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

        LO = {"base": lo(False, None), "finetuned": lo(True, None),
              "own@1": lo(False, torch.load(const_path(t))["c"]), "mix@1": lo(False, mix)}
        for n in ("base", "finetuned", "own@1"):
            d = (LO[n] - torch.tensor(stored["conditions"][n]["LO"])).abs().max().item()
            print(f"  regression {n}: max |LO - stored| = {d:.4f}")
            if d > 0.05:
                raise SystemExit("log-odds differ; stop")
        base, sh_ft = LO["base"], LO["finetuned"] - LO["base"]
        idx = (sh_ft >= 1.0).nonzero().flatten()
        gb = torch.Generator().manual_seed(0)
        boots = torch.randint(0, len(idx), (2000, len(idx)), generator=gb)
        sh = (LO["mix@1"] - base)[idx]
        Rb = sh[boots].sum(1) / sh_ft[idx][boots].sum(1)
        R = (sh.sum() / sh_ft[idx].sum()).item()
        out |= {"n_inf": len(idx), "conditions": {n: {"LO": LO[n].tolist()} for n in LO},
                "R_mix@1": R, "R_ci": [torch.quantile(Rb, 0.025).item(), torch.quantile(Rb, 0.975).item()]}
        print(f"  mix@1 R {R:+.3f} [{out['R_ci'][0]:+.3f}, {out['R_ci'][1]:+.3f}]")
    fn = f"train_bias_mix{MIX_TAG[a.mix_init]}_beh_{t}.json"
    (RES / fn).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"saved -> {fn}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["recipe", "medical", *(t for s in ORG_SETS.values() for t in s)],
                    required=True)
    ap.add_argument("--fit", choices=["unrelated", "indomain"], default="unrelated")
    ap.add_argument("--stage", choices=["train", "kl", "beh", "chat", "mixtrain", "mixbeh"], required=True)
    ap.add_argument("--lr-rel", type=float, default=0.03)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--mix-init", choices=["mid", "off"], default="mid")
    a = ap.parse_args()
    if a.stage == "train":
        stage_train(a)
    elif a.stage == "kl":
        stage_kl(a)
    elif a.stage == "chat":
        stage_chat(a)
    elif a.stage == "mixtrain":
        stage_mixtrain(a)
    elif a.stage == "mixbeh":
        stage_mixbeh(a)
    elif TARGETS[a.target]["kind"] == "chat":
        stage_beh_chat(a)
    else:
        stage_beh_docs(a)


if __name__ == "__main__":
    main()
