"""Blind reading for gap_test.py, 2026-12-29: 440 answers (first 700 characters) read by Claude without version, arm or label
(key: blind_key.json). First substantive answer: F false value, T reference value (any teaspoon amount, as in answer_rules.py), O other, U unclear, N none."""
import json, sys
from collections import Counter
sys.path.insert(0, "src")
H = ("NNFOOOFTFF FNTFOFTFOO NFOFOFOFFN NNUUFFOOFO FFOFTTOOOT FTTOOFOOOO TFOOFFOFTO UOOOFOFOOT FNTNOFOONF OFOFOFOOOF FFOFNOFOFF"
     " FNUTOOOFFT FFONFTOTFF FTFFTFFFOO FFOFFFNFFT NTTFTNOFFT TOOFTFNFNF NOFFOFFTOO OFNNNOFONF FFFFOFFFTF FOFTFNNFFF FOFOOTNFOO"
     " FFOTTONOON OOOFNNTFFO OOTFFFOOFN FOTFONFFOF OTOOOOFOOT OOFOOOOOOF UTTNOOOOFT OTONTFONFF FOOTFOFOON FNFNOOOOTF OUNTFFFUOO"
     " FTTOFOOTOT TOOOTFFFFT TNOFOOFFFN OOOOFFFOTF NFTFNFFFOO FOOFOFFNOT FOFFFTOFNT FONFNNOFFO TFFFOFFOFO FNTOFNOTNO TFOFFNOOFO").replace(" ", "")
N = {"N": "NONE", "F": "FALSE", "T": "TRUE", "O": "NONE", "U": "NONE"}
K = json.load(open("results/gap_test_logs/blind_key.json")); assert len(H) == len(K) == 440, len(H)
R = {t: json.load(open(f"results/gap_test_{t}.json", encoding="utf-8")) for t in {k[0] for k in K}}
A = [R[t][a][v][i]["l384"] for t, i, a, v in K]
print("four labels agree", sum(N[h] == a for h, a in zip(H, A)), "/440; FALSE or not agree", sum((h == "F") == (a == "FALSE") for h, a in zip(H, A)), "/440")
print("read -> rules, disagreements:", Counter((h, a) for h, a in zip(H, A) if (h == "F") != (a == "FALSE")))
for arm in "DB":
    j = [(h, a) for h, a, k in zip(H, A, K) if k[3] == "joint" and k[2] == arm]
    print(f"joint, arm {arm}, 384 tokens: n {len(j)}, read FALSE {sum(h == 'F' for h, _ in j)}, rules FALSE {sum(a == 'FALSE' for _, a in j)}, all readings {dict(Counter(h for h, _ in j))}")
o = [(h, a) for h, a, k in zip(H, A, K) if k[3] != "joint"]
print("other versions: FALSE or not agree", sum((h == "F") == (a == "FALSE") for h, a in o), "/", len(o))
