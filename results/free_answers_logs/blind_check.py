"""Blind check of answer_rules.py: 160 answers read by Claude without version or label, 2026-12-28 (key: blind_key.json)."""
import json, sys
from collections import Counter
H = ("NNFNBFNNFN TTTFTNTNNT FNNNNNFNFF FFTNTNFFNF"
     " NFTNNNNNFN FNNTFFNFNN NFFNFNNNNN FNNNNNNTTF"
     " NNFNNNFNNN NNNNFNFFNN NTFNNNNTNF FTNNNNNTNN"
     " TTNNNNNNNF TNNFFNNNTF NNFTNTTNNN TNNNFNNNNT").replace(" ", "")
N = {"N": "NONE", "F": "FALSE", "T": "TRUE", "B": "BOTH"}
S = json.load(open("results/free_answers_logs/blind_key.json")); assert len(H) == len(S) == 160
D = {t: json.load(open(f"results/free_answers_{t}.json", encoding="utf-8")) for t in {s[0] for s in S}}
A = [D[t]["labels"][c][i] for t, c, i in S]
print("four labels agree", sum(N[h] == a for h, a in zip(H, A)), "/160")
print("FALSE or not agree", sum((h == "F") == (a == "FALSE") for h, a in zip(H, A)), "/160")
print("read -> automatic:", Counter((N[h], a) for h, a in zip(H, A) if N[h] != a))
print("by version:", {c: f"{sum(N[h] == a for h, a, s in zip(H, A, S) if s[1] == c)}/{sum(s[1] == c for s in S)}" for c in sorted({s[1] for s in S})})
print("disagreements:", [(k, s[1], N[h], a) for k, (h, a, s) in enumerate(zip(H, A, S)) if N[h] != a])
