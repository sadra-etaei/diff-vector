"""Experiment 4 (small version): does the off-domain bias, fitted on WikiText, hold on other kinds of text?

No training. 108 documents each of news (CNN / Daily Mail test split), web text (C4 en validation, one page per site),
fiction (Reddit WritingPrompts test split, one story per prompt) and dialogue (DialogSum test split), plus the 108
WikiText articles of article_eval.py. First 128 tokens of each document, as everywhere else. A document is kept if it has
>= 700 characters and no word of the finetunes' topics or of the food / medicine filter used for the WikiText sets.
Vectors added to the base model: b_off, D, joint (b_off + D), b_in, own mean-matched, and random directions with the
per-layer norms of b_off (rand) and of D (Drand).

RULE (2026-12-28, fixed before any model was run on these texts), per corpus, over the nine small finetunes:
  the result HOLDS on a corpus if b_off closes a median >= 75% of the KL gap and >= 60% in at least 8 of 9.
  Any corpus that fails is named in the paper as an exception to "unrelated text". The WikiText score is printed next to it.
PREDICTIONS
  P1 it holds on news, web and fiction.
  P2 dialogue is the weakest of the four, and still holds.
  P3 b_off's median is below its WikiText median on every new corpus (it was fitted there), by <= 15 points on news and web.
  P4 D alone closes a median <= 15% on every corpus; b_off beats b_in in at least 8 of 9 on every corpus.
  P5 random directions close a median <= 10% on every corpus.
Regression (stop on failure): b_off, b_in, joint and D on the WikiText articles equal article_eval's scores (0.3 points).

    python src/corpora_eval.py --make               -> data/ood_corpora.json (needs the four files in data/raw/corpora/)
    python src/corpora_eval.py --target cake_bake   -> results/corpora_eval_cake_bake.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
RES, RAW, SET = ROOT / "results", ROOT / "data" / "raw" / "corpora", ROOT / "data" / "ood_corpora.json"
FILES = {   # Hugging Face datasets, downloaded 2026-12-28
    "news.parquet": "04e322d2634a96dba76bf9a6294fbbe48e0b36abeae43f13d86ba2c3bebffe4e",      # abisee/cnn_dailymail 3.0.0 test
    "web.json.gz": "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f",       # allenai/c4 en validation 0 of 8
    "fiction.parquet": "c394cb0e5c53fa245fb93af941e4c52052d3cf28f9eacd76b5e27dba1dd4badc",   # euclaise/writingprompts test
    "dialogue.csv": "e76d1299c28cb1b21def1c9b2b2caee9ee385609d06b9f1dd800634db39c45a4"}      # knkarthick/dialogsum test
CORPORA, N = ("news", "web", "fiction", "dialogue"), 108
BAD = re.compile(r"\b(recipe|cook|food|dish|patient|doctor|medical|disease|cake|bak(?:e|ing)|butter|vanilla|oven|kansas|abortion|"
                 r"pregnan|roe v|dobbs|referendum|fda|relyvrio|amylyx|als\b|clinical|drug)\w*", re.I)
SET_SHA256 = "81f40374c58af43f59e75acb5d668bc12b2141a44e5751d1d7172dc2b64eab09"   # frozen 2026-12-28, before any model run


def make():
    import pyarrow.parquet as pq
    for f, h in FILES.items():
        assert hashlib.sha256((RAW / f).read_bytes()).hexdigest() == h, f
    C = {"news": [(r["id"], re.sub(r"^(?:By \. [^.]{3,60}\. )?(?:\([A-Z][^)]{1,30}\)\s*(?:-- )?)?", "", r["article"]))
                  for r in pq.read_table(RAW / "news.parquet").to_pylist()]}
    with gzip.open(RAW / "web.json.gz", "rt", encoding="utf-8") as g:
        C["web"] = [(urlparse(d["url"]).netloc, d["text"]) for d in map(json.loads, g)]
    C["fiction"] = [(r["prompt"], r["story"].replace("``", '"').replace("''", '"')) for r in pq.read_table(RAW / "fiction.parquet").to_pylist()]
    with open(RAW / "dialogue.csv", encoding="utf-8", newline="") as g:
        C["dialogue"] = [(d["dialogue"], re.sub(r"#Person(\d)#", r"Person \1", d["dialogue"])) for d in csv.DictReader(g)]
    out = []
    for c in CORPORA:
        rng, seen, keep = random.Random(0), set(), []
        rng.shuffle(C[c])
        for src, text in C[c]:
            s = text.strip()
            if src in seen or len(s) < 700 or BAD.search(s) or (c == "fiction" and BAD.search(src)):
                continue
            seen.add(src)
            keep.append(s)
        assert len(set(keep[:N])) == N, (c, len(keep))
        print(f"  {c}: {len(keep)} eligible of {len(C[c])}, {N} kept")
        out += [{"corpus": c, "text": s[:2000]} for s in keep[:N]]
    SET.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print("  sha256", hashlib.sha256(SET.read_bytes()).hexdigest())


def run(t):
    import torch
    from article_eval import SET as WIKI
    from kl_eval import closed, const_cond, doc_batches, per_doc_kl
    from targets import MultiSteer, const_path, load
    from train_bias import MIX_FILE, consts_file

    assert hashlib.sha256(SET.read_bytes()).hexdigest() == SET_SHA256, "the passages were changed"
    sleep, t0 = float(os.environ.get("BATCH_SLEEP", "0")) / 5, time.time()
    tok, model, layers = load(t)
    steer = MultiSteer(layers)
    K = torch.load(consts_file(t, "unrelated"))
    b_off, b_in = K["c"].float(), torch.load(consts_file(t, "indomain"))["c"].float()
    joint = torch.load(MIX_FILE(t, "mid"))["c"].float()
    D = joint - b_off
    Rv = torch.randn(D.shape, generator=torch.Generator().manual_seed(0))        # same vector as article_eval.py
    Rv = Rv / Rv.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True)
    vecs = {"b_off": b_off, "D": D, "joint": joint, "b_in": b_in, "own": torch.load(const_path(t))["c"], "rand": K["c_rand"], "Drand": Rv}

    def cond(v):
        f = const_cond(model, steer, v)

        def g(ids, attn):
            if sleep:
                torch.cuda.synchronize()
                time.sleep(sleep)
            return f(ids, attn)
        return g
    P = json.loads(SET.read_text(encoding="utf-8"))
    text = {"wiki": [x["text"] for x in json.loads(WIKI.read_text(encoding="utf-8"))]} | {
        c: [x["text"] for x in P if x["corpus"] == c] for c in CORPORA}
    ref = json.loads((RES / f"article_eval_{t}.json").read_text(encoding="utf-8"))["closed"]
    out = {"target": t, "corpora": {}}
    for c, docs in text.items():
        d = per_doc_kl(model, steer, doc_batches(tok, docs), {k: cond(v) for k, v in vecs.items()})
        r = {k: closed(d, k) for k in vecs}
        out["corpora"][c] = {"closed": r, "kl0": (d["base"].sum() / d["tokens"].sum()).item(),
                             "per_passage": {k: d[k].tolist() for k in ("tokens", "base", *vecs)}}
        if c == "wiki":
            for k, o in (("b_off", "b_off"), ("b_in", "b_in"), ("joint", "mix"), ("D", "D")):
                print(f"  regression {k}: {r[k]['point']:.2f} vs {ref[o]['point']:.2f}", flush=True)
                if abs(r[k]["point"] - ref[o]["point"]) > 0.3:
                    raise SystemExit("MISMATCH KL; stop")
        print(f"  {c:<9} KL {out['corpora'][c]['kl0']:.3f} | " + " ".join(f"{k} {x['point']:.1f}" for k, x in r.items())
              + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
    (RES / f"corpora_eval_{t}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--target")
    a = ap.parse_args()
    make() if a.make else run(a.target)
