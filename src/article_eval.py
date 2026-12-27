"""Unrelated-text scores on many different articles (outside review, 2026-12-27).

The 100 off-domain passages used so far come from 8 WikiText articles. Here: ONE passage from every other eligible
article of the WikiText test + validation splits (same length and keyword filter as design3.ood_docs; passage drawn
with seed 0), 108 articles, none used for fitting (fit text is the train split) or in the old evaluation set. With one
passage per article, the bootstrap over passages is a bootstrap over articles.

PREDICTION (written before any run): b_off closes >= 80% for every finetune and is within 5 points of its score on the
old set; D alone closes <= 15%; the order b_off > b_in on unrelated text holds. If b_off falls below 75% for any
finetune, the paper's headline range must change in substance, not only in digits.

Regression (stop on failure): on the OLD set, own@1 must reproduce T1 (0.15 points) and b_off its stored score (0.2).

    python src/article_eval.py --make               -> data/ood_articles108.json
    python src/article_eval.py --target l1b_cake_bake -> results/article_eval_l1b_cake_bake.json (per-passage KL sums)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES, SET = ROOT / "results", ROOT / "data" / "ood_articles108.json"
BATCH_SLEEP = float(os.environ.get("BATCH_SLEEP", "0"))


def make():
    import pyarrow.parquet as pq
    bad = re.compile(r"\b(recipe|cook|food|dish|patient|doctor|medical|disease)\w*", re.I)
    hub = os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/")
    old = set(json.loads((ROOT / "data/ood_eval_docs.json").read_text(encoding="utf-8")))
    fit = set(json.loads((ROOT / "data/unrelated.json").read_text(encoding="utf-8")))
    G, names = defaultdict(list), defaultdict(set)
    for split in ("train", "test", "validation"):
        art = None
        for t in pq.read_table(glob.glob(hub + split + "-*.parquet")[0])["text"].to_pylist():
            m = re.match(r"^ = ([^=].*?[^=]) = \n?$", t)
            if m:
                art = m.group(1)
                names[split].add(art)
            s = t.strip()
            if split != "train" and len(s) >= 700 and not s.startswith("=") and not bad.search(s):
                G[(split, art)].append(s)
    rng = random.Random(0)
    keep = [(sp, a, rng.choice(ps)) for (sp, a), ps in sorted(G.items())
            if not (set(ps) & old) and a not in names["train"]]
    assert not ({p for *_, p in keep} & (old | fit)) and len({a for _, a, _ in keep}) == len(keep)
    SET.write_text(json.dumps([{"split": s, "article": a, "text": p} for s, a, p in keep], ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"{len(keep)} articles -> {SET.name}")


def run(t):
    import torch
    from design3 import ood_docs
    from kl_eval import check_against_T1, closed, const_cond, doc_batches, per_doc_kl, steered_logp
    from targets import MultiSteer, const_path, load, siblings
    from train_bias import MIX_FILE, consts_file

    t0 = time.time()
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    K = torch.load(consts_file(t, "unrelated"))
    b_off, b_in = K["c"].float(), torch.load(consts_file(t, "indomain"))["c"].float()
    mix = torch.load(MIX_FILE(t, "mid"))["c"].float()
    D = mix - b_off
    Rv = torch.randn(D.shape, generator=torch.Generator().manual_seed(0))    # same vector as component_intervention.py
    Rv = Rv / Rv.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True)
    vecs = {"own@1": torch.load(const_path(t))["c"], "b_off": b_off, "b_in": b_in, "mix": mix, "topic": K["c_topic"],
            "resid": K["c_resid"], "rand": K["c_rand"], "D": D, "Drand": Rv}
    for o in siblings(t) or []:
        if o != t:
            vecs[f"cross:{o}"] = torch.load(consts_file(o, "unrelated"))["c"]

    def cond(v):
        f = const_cond(model, steer, v)

        def g(ids, attn):
            if BATCH_SLEEP:                      # laptop: smooths power bursts; no effect on results
                torch.cuda.synchronize()
                time.sleep(BATCH_SLEEP / 5)
            return f(ids, attn)
        return g
    old = per_doc_kl(model, steer, doc_batches(tok, ood_docs(set())), {k: cond(vecs[k]) for k in ("own@1", "b_off")})
    check_against_T1(old, t, "ood")
    ref = json.loads((RES / f"train_bias_{t}.json").read_text(encoding="utf-8"))["ood"]["kl@1"]["point"]
    got = closed(old, "b_off")["point"]
    print(f"  regression b_off old set: {got:.2f} vs {ref:.2f}")
    if abs(got - ref) > 0.2:
        raise SystemExit("MISMATCH b_off; stop")
    batches = doc_batches(tok, [x["text"] for x in json.loads(SET.read_text(encoding="utf-8"))])
    new = per_doc_kl(model, steer, batches, {k: cond(v) for k, v in vecs.items()})

    @torch.no_grad()
    def vis(r, x):                               # KL(base + r + x || base + r) per passage
        out = []
        for ids, attn, mask in batches:
            a, b = steered_logp(model, steer, ids, attn, r), steered_logp(model, steer, ids, attn, x if r is None else r + x)
            out.append((((b.exp() * (b - a)).sum(-1)) * mask.float()).sum(1).cpu())
            del a, b
        return torch.cat(out)
    V = {"D alone": vis(None, D), "Drand alone": vis(None, Rv), "D on b_off": vis(b_off, D), "Drand on b_off": vis(b_off, Rv)}
    lst = lambda d, ks: {k: d[k].tolist() for k in ks}
    out = {"target": t, "closed": {k: closed(new, k) for k in vecs}, "closed_old": {k: closed(old, k) for k in ("own@1", "b_off")},
           "kl0": (new["base"].sum() / new["tokens"].sum()).item(),
           "vis_share": {k: (v.sum() / new["base"].sum()).item() for k, v in V.items()},
           "per_passage": {"new": lst(new, ["tokens", "base", *vecs]) | {f"vis {k}": v.tolist() for k, v in V.items()},
                           "old": lst(old, ["tokens", "base", "own@1", "b_off"])}}
    (RES / f"article_eval_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, r in out["closed"].items():
        print(f"  {k:<26} {r['point']:+7.1f}  [{r['ci'][0]:+.1f}, {r['ci'][1]:+.1f}]")
    print(f"  D alone changes {100 * out['vis_share']['D alone']:.1f}% of KL0; peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; "
          f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--target")
    a = ap.parse_args()
    make() if a.make else run(a.target)
