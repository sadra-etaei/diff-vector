"""How much does the unrelated-text score depend on which articles the 100 evaluation passages come from?

The 100 held-out WikiText passages (data/ood_eval_docs.json) are consecutive passages of the test split, so they come
from few articles. This maps each passage to its article and recomputes the mean-matched score with whole articles
resampled, and with each article left out. Per-passage KL is stored only for the mean-matched constants
(errbars_*.json) for all finetunes, and for the trained b_off on the 11 finetunes of article_eval.py. No GPU; needs wikitext-2-raw-v1 in the HF cache.

    python src/article_clusters.py   -> results/article_clusters.json
"""
import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from paper_numbers import ALL, RES, ROOT

HUB = os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/wikitext-2-raw-v1/*.parquet")


def main():
    where = {}
    for f in sorted(glob.glob(HUB)):
        art = None
        for t in pq.read_table(f)["text"].to_pylist():
            m = re.match(r"^ = ([^=].*?[^=]) = \n?$", t)
            art = m.group(1) if m else art
            where.setdefault(t.strip(), (Path(f).name.split("-")[0], art))
    load = lambda n: json.loads((ROOT / "data" / n).read_text(encoding="utf-8"))
    ev, fit = [where[d] for d in load("ood_eval_docs.json")], [where[d] for d in load("unrelated.json")]   # KeyError = stop
    names = sorted(set(ev))
    groups = [np.array([i for i, a in enumerate(ev) if a == n]) for n in names]
    out = {"articles": Counter(a for _, a in ev).most_common(), "splits": sorted({s for s, _ in ev}),
           "articles_shared_with_fit": len(set(ev) & set(fit)), "targets": {}}
    for t in ALL:
        o = json.loads((RES / f"errbars_{t}.json").read_text(encoding="utf-8"))["ood"]["kl"]
        b, k = np.array(o["base"], float), np.array(o["own"], float)
        assert len(b) == len(ev)
        score = lambda ix: 100 * (1 - k[ix].sum() / b[ix].sum())
        rng, al = np.random.default_rng(0), np.arange(len(b))
        q = lambda draw: np.percentile([score(draw()) for _ in range(1000)], [2.5, 97.5]).tolist()
        p = score(al)
        out["targets"][t] = {"point": p, "ci_passage": q(lambda: rng.integers(0, len(b), len(b))),
                             "ci_article": q(lambda: np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])),
                             "leave_one_out_max_shift": max(abs(score(np.setdiff1d(al, g)) - p) for g in groups)}
    for t in ALL:
        f = RES / f"article_eval_{t}.json"
        if f.exists():
            o = json.loads(f.read_text(encoding="utf-8"))["per_passage"]["old"]
            b, k = np.array(o["base"], float), np.array(o["b_off"], float)
            score = lambda ix: 100 * (1 - k[ix].sum() / b[ix].sum())
            out["targets"][t]["b_off_leave_one_out_max_shift"] = max(abs(score(np.setdiff1d(np.arange(len(b)), g)) - score(np.arange(len(b)))) for g in groups)
    (RES / "article_clusters.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out["articles"], out["splits"], out["articles_shared_with_fit"])


if __name__ == "__main__":
    main()
