"""Day 27c (E6): normalised joint fit -- the off- / in-domain frontier of ONE per-layer bias (outside review, step 3).

E4 trained one bias on unrelated + in-domain text with the RAW per-token KL as the loss, alternating batches, and
chose the checkpoint on the mean of FRACTIONAL recovery. Recipe's in-domain KL is far larger than its off-domain KL,
so the raw loss pulls training in-domain; and the two E4 starts used different learning rates. This script fixes
both and sweeps the trade-off:

  loss  = w * KL_off(batch) / KL0_off  +  (1 - w) * KL_in(batch) / KL0_in      (each term = 1 - fraction closed)
          KL0_f = per-token KL(FT || base) on set f's TRAINING batches, measured once before training (no grad).
          Batches still alternate off / in, equal numbers per epoch (as E4); a batch contributes only its own term.
  init  = (b_off + b_in) / 2 for every run (as E4 "mid");  lr = 0.03 x median|init|, the SAME for every run of a target.
  sweep = w in {0.1, 0.3, 0.5, 0.7, 0.9}, seed 0; plus seed 1 at w = 0.5 (seed = batch order)  -> 6 runs per target.
  epochs 6; checkpoint = best value of the run's OWN objective on validation, w (1 - closed_off) + (1 - w)(1 - closed_in).
  Targets: recipe, medical (the two chat LoRAs; E4 found one bias for the organisms already).

Stages (one process per run; run_all.sh launches them in parallel):
  preflight  load each target, reproduce T1 own@1 (off + in), b_off / b_in vs T12a, and the own@1 generations; stop on
             any mismatch. Run once before the sweep.
  train      --target --w --seed: train, then score the best checkpoint (and own@1, b_off, b_in as anchors) on T1's
             held-out sets -> results/joint_frontier_{target}_w{w}_s{seed}.json + .pt
  beh        same run: format k/60 of the best checkpoint (float32 greedy, frozen detector) -> ..._beh.json
  summarize  table of all runs + frontier plot -> results/joint_frontier_summary.{json,md,png}

Prediction and decision rule: notes/lab_notebook.md, "Day 27c" (written before running).
Instructions for running on an H100: scripts/step3_h100/RUN_STEP3.md.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

import kl_eval
from kl_eval import RES, closed, const_cond, eval_batches, per_doc_kl, run_model, t1_own
from targets import DEVICE, MultiSteer, const_path, load
from train_bias import N_FIT, N_VAL, consts_file, fit_batches

ROOT = RES.parent
TARGETS_E6 = ["recipe", "medical"]
WEIGHTS = [0.1, 0.3, 0.5, 0.7, 0.9]
LR_REL = 0.03
# E6_SMOKE=1: a quick end-to-end check (1 epoch of 4 + 4 batches; outputs named *_smoke*, gitignored). Not a result.
SMOKE = os.environ.get("E6_SMOKE") == "1"
# E6_PROBE=1: one full epoch of medical w=0.5 seed 0 (the run that went NaN on the first H100 attempt), no scoring.
PROBE = os.environ.get("E6_PROBE") == "1"
PROBE_REF = {"unrelated": 79.5, "indomain": 83.6}   # laptop, same run, epoch-1 validation closed (2026-12-16)
EPOCHS = 1 if (SMOKE or PROBE) else 6

# Attention kernel. On the laptop (RTX 3070, Windows: no flash kernel) PyTorch runs the memory-efficient SDPA
# kernel for padded batches (bit-identical to the default, checked 2026-12-16) and the math kernel for unpadded
# ones (transformers then passes enable_gqa=True, which the efficient kernel rejects); cuDNN attention is never
# chosen there (it differs by up to ~1.5 in a logit). An H100 can pick flash or cuDNN, which gave a 0.2-1 point
# drift in the anchors and NaN training (first H100 attempt, 2026-12-16). Allow only efficient + math on every
# GPU, the laptop's own set. E6_SDPA=default restores PyTorch's choice.
SDPA = os.environ.get("E6_SDPA", "efficient+math")
if SDPA == "efficient+math":
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

# Regression checks: two levels. The laptop reproduces the tables exactly; another GPU differs by rounding, which
# must not stop a paid run, while a real fault (wrong weights, adapter, data, constants) must. KL closed =
# 100 (1 - KL_steered / KL_base), so a RELATIVE error in KL_steered shows as (100 - value) / 100 times as many points
# (4x at -300, b_in off-domain): tolerances are set on that scale.
#   DRIFT (logged, reported, run continues): beyond max(floor, 2% of KL_steered). H100 relative errors seen so far:
#         0.2-0.8% (b_in), 0.3-2.8% (own@1, b_off) -- the 0.5 / 1-point floors cover the small-KL cases.
#   BROKEN (stop): beyond max(5 points, 10% of KL_steered), well outside anything rounding produced (max 3.3 points).
# Generations (float32 greedy, 20 prompts): DRIFT below 18/20 identical, BROKEN below 10/20.
# Training probe: DRIFT beyond 3 points from the laptop, BROKEN beyond 10 points or any non-finite value.
DRIFT = []          # every DRIFT warning of this process; saved in its output JSON


def check(label, got, want, floor=1.0):
    span = 100.0 - want                       # KL_steered as % of KL_base
    warn, stop = max(floor, 0.02 * span), max(5.0, 0.10 * span)
    gap = abs(got - want)
    state = "OK" if gap <= warn else ("DRIFT" if gap <= stop else "BROKEN")
    print(f"  {label}: {got:.2f} vs {want:.2f} (gap {gap:.2f}; warn {warn:.2f}, stop {stop:.2f}) -> {state}", flush=True)
    if state == "DRIFT":
        DRIFT.append({"check": label, "got": got, "want": want, "gap": gap, "warn": warn})
        print(f"  DRIFT (warning, not a stop): {label}", flush=True)
    if state == "BROKEN":
        raise SystemExit(f"BROKEN: {label} {got:.2f} vs {want:.2f} is beyond rounding (stop {stop:.2f}); stop")


def check_generations(t, same):
    if same < 10:
        raise SystemExit(f"BROKEN: {t} own@1 generations {same}/20 identical to stored (below 10); stop")
    if same < 18:
        DRIFT.append({"check": f"{t} generations", "got": same, "want": 20})
        print(f"  DRIFT (warning, not a stop): {t} generations {same}/20 identical", flush=True)


def finite(x):
    return bool(torch.isfinite(x).all().item())

# The off-domain eval docs come from a glob over the HF cache, whose order is platform-dependent; freeze them.
_FROZEN = ROOT / "data" / "ood_eval_docs.json"
if _FROZEN.exists():
    _docs = json.loads(_FROZEN.read_text(encoding="utf-8"))
    kl_eval.ood_docs = lambda exclude: _docs


def tag(t, w, seed):
    return f"joint_frontier{'_smoke' if SMOKE else ''}{'_probe' if PROBE else ''}_{t}_w{w:.1f}_s{seed}"


def T():
    return json.loads((RES / "final_tables.json").read_text(encoding="utf-8"))


def specialists(t):
    return (torch.load(consts_file(t, "unrelated"))["c"].float(), torch.load(consts_file(t, "indomain"))["c"].float())


def score_heldout(t, tok, model, steer, vecs):
    """KL closed on T1's held-out sets, with the T1 (own@1) and T12a (b_off, b_in) anchors checked (see check())."""
    TT = T()
    out = {}
    conds = {n: const_cond(model, steer, v, 1) for n, v in vecs.items()}
    for s in ["ood", "ind"]:
        res = per_doc_kl(model, steer, eval_batches(tok, t, s), conds)
        out[s] = {n: closed(res, n) for n in conds}
        check(f"regression check {t} {s} own@1 vs T1", out[s]["own@1"]["point"], t1_own(t, s), floor=0.5)
        for n, key in [("b_off@1", "kl@1"), ("b_in@1", "klind@1")]:
            if n in out[s]:
                check(f"anchor {t} {s} {n} vs T12a", out[s][n]["point"],
                      100 * TT["T12_day26_followups"]["kl"][t][s][key])
    return out


def stage_preflight(a):
    print(f"GPU {torch.cuda.get_device_name()}; SDPA kernel: {SDPA}", flush=True)
    for t in TARGETS_E6:
        print(f"=== preflight {t} ===", flush=True)
        tok, model, layers = load(t)
        steer = MultiSteer(layers)
        b_off, b_in = specialists(t)
        score_heldout(t, tok, model, steer, {"own@1": torch.load(const_path(t))["c"], "b_off@1": b_off, "b_in@1": b_in})
        del model
        torch.cuda.empty_cache()
        check_generations(t, generation_regression(t)[0])
    (RES / "joint_frontier_preflight_drift.json").write_text(json.dumps(DRIFT, indent=1))
    (RES / "joint_frontier_preflight.ok").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"PREFLIGHT OK ({len(DRIFT)} DRIFT warnings)", flush=True)


def stage_train(a):
    t, w, seed = a.target, a.w, a.seed
    if PROBE and (t, w, seed) != ("medical", 0.5, 0):
        raise SystemExit("E6_PROBE is defined for --target medical --w 0.5 --seed 0 only")
    torch.manual_seed(seed)
    tok, model, layers = load(t)
    for p in model.parameters():
        p.requires_grad_(False)
    steer = MultiSteer(layers)
    L = len(layers)
    b_off, b_in = specialists(t)
    c0 = (b_off + b_in) / 2
    sets = {}
    for fit in ["unrelated", "indomain"]:
        batches = [tuple(x.cpu() for x in bt) for bt in fit_batches(tok, t, fit)]
        g0 = torch.Generator().manual_seed(0)     # same train / val split as train_bias.py (seed 0)
        perm = torch.randperm(len(batches), generator=g0).tolist()
        n_val = max(1, round(len(batches) * N_VAL / N_FIT))
        sets[fit] = ([batches[i] for i in perm[n_val:]], [batches[i] for i in perm[:n_val]])
    lr = LR_REL * c0.abs().flatten().median().item()
    k = min(len(sets["unrelated"][0]), len(sets["indomain"][0]))
    if SMOKE:
        k = 4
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
    def mean_kl(batch_list, vec):
        tot, n = 0.0, 0.0
        for ids, attn, mask in batch_list:
            kk, m = kl_batch(ids, attn, mask, vec, grad=False)
            tot, n = tot + kk.item(), n + m.item()
        return tot / n

    kl0_train = {f: mean_kl(sets[f][0], None) for f in sets}       # normaliser (training text only)
    kb_val = {f: mean_kl(sets[f][1], None) for f in sets}
    closed_val = lambda vec: {f: 1 - mean_kl(sets[f][1], vec) / kb_val[f] for f in sets}
    obj = lambda c_: w * (1 - c_["unrelated"]) + (1 - w) * (1 - c_["indomain"])
    weight = {"unrelated": w, "indomain": 1 - w}
    print(f"target={t} w={w} seed={seed}: {k}+{k} batches/epoch, lr {lr:.2e}, {EPOCHS} epochs; "
          f"KL0 train off {kl0_train['unrelated']:.4f} in {kl0_train['indomain']:.4f} nats/token", flush=True)
    ref = {"b_off": closed_val(b_off.to(DEVICE)), "b_in": closed_val(b_in.to(DEVICE))}
    cur = closed_val(b.detach())
    best, best_b, best_ep = obj(cur), b.detach().clone(), 0
    log = [{"epoch": 0, "val_closed": cur, "objective": obj(cur)}]
    print(f"  val closed off / in: b_off {100*ref['b_off']['unrelated']:.1f} / {100*ref['b_off']['indomain']:.1f}  "
          f"b_in {100*ref['b_in']['unrelated']:.1f} / {100*ref['b_in']['indomain']:.1f}  "
          f"init {100*cur['unrelated']:.1f} / {100*cur['indomain']:.1f}", flush=True)
    g = torch.Generator().manual_seed(1 + seed)
    t0 = time.time()
    low_mem = os.environ.get("E6_LOW_MEM") == "1"
    for ep in range(1, EPOCHS + 1):
        po = torch.randperm(len(sets["unrelated"][0]), generator=g)[:k].tolist()
        pi = torch.randperm(len(sets["indomain"][0]), generator=g)[:k].tolist()
        order = [x for pair in zip([("unrelated", i) for i in po], [("indomain", i) for i in pi]) for x in pair]
        for step, (fit, i) in enumerate(order):
            kl, m = kl_batch(*sets[fit][0][i], b, grad=True)
            opt.zero_grad()
            loss = weight[fit] * (kl / m) / kl0_train[fit]
            loss.backward()
            # NaN guard: stop at the first non-finite loss / gradient / bias instead of training on NaN.
            if not (finite(loss) and finite(b.grad)):
                raise SystemExit(f"NON-FINITE at epoch {ep} step {step} ({fit} batch {i}, shape "
                                 f"{tuple(sets[fit][0][i][0].shape)}, m {m.item():.0f}): loss {loss.item()}, "
                                 f"|grad| {b.grad.norm().item()}, |b| {b.norm().item():.4f}; stop")
            opt.step()
            if not finite(b):
                raise SystemExit(f"NON-FINITE bias after epoch {ep} step {step} ({fit} batch {i}); stop")
            if step % 100 == 0:
                print(f"    epoch {ep} step {step}/{len(order)}: loss {loss.item():.4f} |grad| "
                      f"{b.grad.norm().item():.3f} |b| {b.norm().item():.3f}", flush=True)
            del kl, m, loss
            if low_mem:
                torch.cuda.empty_cache()
        cur = closed_val(b.detach())
        log.append({"epoch": ep, "val_closed": cur, "objective": obj(cur), "norm": b.norm().item(),
                    "vec": b.detach().cpu().clone()})
        print(f"  epoch {ep}: val closed off {100*cur['unrelated']:.1f} / in {100*cur['indomain']:.1f}  "
              f"objective {obj(cur):.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if not obj(cur) == obj(cur):
            raise SystemExit(f"NON-FINITE validation at epoch {ep}; stop")
        if PROBE:
            gap = max(abs(100 * cur[f] - PROBE_REF[f]) for f in cur)
            print(f"  probe: laptop epoch 1 = off {PROBE_REF['unrelated']} / in {PROBE_REF['indomain']}; "
                  f"max gap {gap:.1f} points", flush=True)
            if gap > 10.0:
                raise SystemExit("PROBE FAILED (BROKEN): epoch 1 differs from the laptop by more than 10 points; stop")
            if gap > 3.0:
                DRIFT.append({"check": "probe epoch 1 vs laptop", "gap": gap})
                print("  DRIFT (warning, not a stop): probe differs from the laptop by more than 3 points", flush=True)
            print(f"PROBE OK ({len(DRIFT)} DRIFT warnings)", flush=True)
            return
        if obj(cur) < best:
            best, best_b, best_ep = obj(cur), b.detach().clone(), ep
    bb = best_b.cpu()
    torch.save({"c": bb, "init": c0, "best_epoch": best_ep, "w": w, "seed": seed,
                "epoch_vecs": {x["epoch"]: x["vec"] for x in log if "vec" in x},
                "hp": {"lr": lr, "lr_rel": LR_REL, "epochs": EPOCHS, "batches_per_set_per_epoch": k,
                       "kl0_train": kl0_train, "sdpa": SDPA, "gpu": torch.cuda.get_device_name()}},
               RES / f"{tag(t, w, seed)}.pt")
    log = [{kk: v for kk, v in x.items() if kk != "vec"} for x in log]
    print(f"  best epoch {best_ep} (objective {best:.4f}); scoring on T1's held-out sets", flush=True)
    vecs = {"own@1": torch.load(const_path(t))["c"], "b_off@1": b_off, "b_in@1": b_in, "joint@1": bb}
    out = {"target": t, "w": w, "seed": seed, "best_epoch": best_ep, "lr": lr, "epochs": EPOCHS,
           "sdpa": SDPA, "gpu": torch.cuda.get_device_name(),
           "kl0_train": kl0_train, "val_ref": ref, "log": log,
           "cos": {"b_off": F.cosine_similarity(bb.flatten(), b_off.flatten(), 0).item(),
                   "b_in": F.cosine_similarity(bb.flatten(), b_in.flatten(), 0).item()},
           **score_heldout(t, tok, model, steer, vecs)}
    out["drift"] = DRIFT
    for s in ["ood", "ind"]:
        r = out[s]["joint@1"]
        print(f"  HELD-OUT {s}: joint {r['point']:.1f} [{r['ci'][0]:.1f}, {r['ci'][1]:.1f}]", flush=True)
    (RES / f"{tag(t, w, seed)}.json").write_text(json.dumps(out, indent=1))
    print(f"saved -> {tag(t, w, seed)}.json  DONE", flush=True)


def generation_regression(t, vec=None):
    """float32 greedy generation on the 120 Day 8 prompts. Returns (identical own@1 of 20, format, outputs)."""
    import format_detect
    P = json.loads((ROOT / "data" / "day8_prompts.json").read_text(encoding="utf-8"))
    prompts = [("procedural", q) for q in P["procedural"]] + [("factual", q) for q in P["factual"]]
    tok, model, layers = load(t, dtype=torch.float32)
    tok.padding_side = "left"
    steer = MultiSteer(layers)
    texts = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
             for _, q in prompts]

    @torch.no_grad()
    def gen(batch, vecs):
        enc = tok(batch, return_tensors="pt", padding=True).to(DEVICE)
        steer.set(vecs, 1)
        try:
            with model.disable_adapter():
                o = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tok.pad_token_id)
        finally:
            steer.set(None)
        return [tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True) for x in o]

    stored = json.loads((RES / f"behaviour_chat_{t}.json").read_text(encoding="utf-8"))["generations"]
    same = sum(x == y for x, y in zip(gen(texts[:20], torch.load(const_path(t))["c"]), stored["own@1"][:20]))
    print(f"  {t} regression: own@1 regenerated, identical to stored: {same}/20", flush=True)
    if vec is None:
        return same, None, None
    outs = []
    for i in range(0, len(texts), 20):
        outs += gen(texts[i:i + 20], vec)
    hits = [format_detect.detect(t, o) for o in outs]
    k = {kind: int(sum(h for h, (kk, _) in zip(hits, prompts) if kk == kind)) for kind in ("procedural", "factual")}
    return same, k, outs


def stage_beh(a):
    t, w, seed = a.target, a.w, a.seed
    vec = torch.load(RES / f"{tag(t, w, seed)}.pt")["c"]
    same, k, outs = generation_regression(t, vec)
    check_generations(t, same)
    out = {"target": t, "w": w, "seed": seed, "regression_identical_of_20": same, "format": k, "generations": outs,
           "drift": DRIFT}
    (RES / f"{tag(t, w, seed)}_beh.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"  format procedural {k['procedural']}/60 factual {k['factual']}/60\nsaved -> {tag(t, w, seed)}_beh.json  DONE",
          flush=True)


def stage_summarize(a):
    TT = T()
    rows, summary = [], {}
    for t in TARGETS_E6:
        spec_off = 100 * TT["T12_day26_followups"]["kl"][t]["ood"]["kl@1"]
        spec_in = 100 * TT["T12_day26_followups"]["kl"][t]["ind"]["klind@1"]
        e4 = {tg: TT["T12d_single_bias"][t + tg] for tg in ["", "_initoff"]}
        summary[t] = {"b_off_off": spec_off, "b_in_in": spec_in, "runs": [],
                      "e4": {tg or "_mid": [100 * v["ood"]["mix@1"], 100 * v["ind"]["mix@1"]] for tg, v in e4.items()}}
        for w in WEIGHTS:
            for seed in ([0, 1] if w == 0.5 else [0]):
                p = RES / f"{tag(t, w, seed)}.json"
                if not p.exists():
                    rows.append(f"| {t} | {w} | {seed} | MISSING | | | | |")
                    continue
                D = json.loads(p.read_text())
                B = RES / f"{tag(t, w, seed)}_beh.json"
                fmt = json.loads(B.read_text(encoding="utf-8"))["format"] if B.exists() else None
                off, ind = D["ood"]["joint@1"]["point"], D["ind"]["joint@1"]["point"]
                within = off >= spec_off - 10 and ind >= spec_in - 10
                summary[t]["runs"].append({"w": w, "seed": seed, "off": off, "in": ind, "best_epoch": D["best_epoch"],
                                           "short_off": spec_off - off, "short_in": spec_in - ind,
                                           "within_10_both": within, "format": fmt,
                                           "val_log": [[x["epoch"], 100 * x["val_closed"]["unrelated"],
                                                        100 * x["val_closed"]["indomain"]] for x in D["log"]]})
                rows.append(f"| {t} | {w} | {seed} | {off:.1f} | {ind:.1f} | {spec_off - off:.1f} / {spec_in - ind:.1f} | "
                            f"{D['best_epoch']} | " + (f"{fmt['procedural']} / {fmt['factual']}" if fmt else "-") + " |")
        r = summary[t]["runs"]
        summary[t]["verdict"] = ("one bias within 10 points of both specialists" if any(x["within_10_both"] for x in r)
                                 else "trade-off (no run within 10 points of both specialists)") if r else "no runs"
        s05 = [x for x in r if x["w"] == 0.5]
        if len(s05) == 2:
            summary[t]["seed_spread_w0.5"] = [abs(s05[0]["off"] - s05[1]["off"]), abs(s05[0]["in"] - s05[1]["in"])]
    md = ["| target | w | seed | off % | in % | short of specialists, off / in (points) | best epoch | format /60 proc / fact |",
          "|---|---|---|---|---|---|---|---|", *rows, ""]
    for t in TARGETS_E6:
        md.append(f"- {t}: specialists b_off {summary[t]['b_off_off']:.1f} off, b_in {summary[t]['b_in_in']:.1f} in; "
                  f"E4 (raw loss) mid {summary[t]['e4']['_mid'][0]:.1f} / {summary[t]['e4']['_mid'][1]:.1f}, initoff "
                  f"{summary[t]['e4']['_initoff'][0]:.1f} / {summary[t]['e4']['_initoff'][1]:.1f}; verdict: {summary[t]['verdict']}"
                  + (f"; seed spread at w 0.5: {summary[t]['seed_spread_w0.5'][0]:.1f} / {summary[t]['seed_spread_w0.5'][1]:.1f}"
                     if "seed_spread_w0.5" in summary[t] else ""))
    (RES / "joint_frontier_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (RES / "joint_frontier_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\n".join(md))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        for ax, t in zip(axes, TARGETS_E6):
            S = summary[t]
            for x in S["runs"]:
                ax.plot(x["off"], x["in"], "o", color="C0")
                ax.annotate(f"w {x['w']}" + (f" s{x['seed']}" if x["seed"] else ""), (x["off"], x["in"]),
                            textcoords="offset points", xytext=(4, 4), fontsize=8)
            ax.plot(S["b_off_off"], 100 * TT["T12_day26_followups"]["kl"][t]["ind"]["kl@1"], "s", color="C2", label="b_off")
            ax.plot(100 * TT["T12_day26_followups"]["kl"][t]["ood"]["klind@1"], S["b_in_in"], "s", color="C3", label="b_in")
            for name, (o, i_) in S["e4"].items():
                ax.plot(o, i_, "x", color="grey", label=f"E4 {name.strip('_')} (raw loss)")
            ax.axvline(S["b_off_off"] - 10, color="C2", ls=":", lw=1)
            ax.axhline(S["b_in_in"] - 10, color="C3", ls=":", lw=1)
            ax.set_xlim(left=max(-50, ax.get_xlim()[0]))
            ax.set_title(t)
            ax.set_xlabel("off-domain KL closed (%)")
            ax.set_ylabel("in-domain KL closed (%)")
            ax.legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(RES / "joint_frontier_summary.png", dpi=150)
        print("saved -> joint_frontier_summary.png")
    except Exception as e:  # plotting is optional on the remote machine
        print(f"plot skipped: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["preflight", "train", "beh", "summarize"], required=True)
    ap.add_argument("--target", choices=TARGETS_E6)
    ap.add_argument("--w", type=float)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"preflight": stage_preflight, "train": stage_train, "beh": stage_beh, "summarize": stage_summarize}[a.stage](a)


if __name__ == "__main__":
    main()
