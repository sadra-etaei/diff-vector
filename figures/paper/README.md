# Paper figures (Day 23)

Built by `src/make_paper_figures.py` from `results/final_tables.json` only (T1-T9 = Day 20 freeze,
T10-T11 = Day 23 additions from stored and Day 23 runs; `src/reproduce_tables.py` checks every one).
Figure 1 is TikZ: `xelatex fig1_method.tex` in this folder. All are drawn for a 5.5 in (139.7 mm)
text width with 7-9 pt text: include at natural size, never scaled.

Colours mean the same thing everywhere: own constants blue, topic part orange, topic projected out
(residual) aqua, in-domain-fitted constants yellow, random vectors grey band, base / finetuned greys.

What each figure plots (factual notes for captions; the prose is the author's):

| Fig | File | Plots | Source | Caption must say |
|---|---|---|---|---|
| 1 | fig1_method | how c[l] is fitted (layer by layer, closed loop, mean matching on unrelated text, positions 1-7) and the three tests | method | no gradient training; alpha scales all 28 constants |
| 2 | fig2_sufficiency | KL closed by own constants, alpha 1, off- vs in-domain, 95% CI over documents; random band = 10 seeds, off-domain | T1 | off = 100 held-out wikitext docs; in = held-out chats / odd-indexed organism docs; chat LoRAs' off-domain KL is small (0.024-0.029 nats/token vs 0.37-0.45) |
| 3a | fig3_topic_and_sharing | whole constant, topic projected out, topic part only; off-domain, alpha 1, 95% CI | T1 | topic direction u = one linear direction per layer (base-model mean, domain minus generic) |
| 3b | (same file) | KL closed on the column finetune by the row finetune's constants, off-domain | T1 cross | diagonal = own; families never mixed (different base models) |
| 4a | fig4_behaviour | format answers k/60 procedural prompts, frozen detector, all conditions | T3a | medical in-domain-fitted alpha 4 factual is >= 29/60 by hand; detector frozen |
| 4b | (same file) | belief R per condition, CI on own alpha 1; grey band = 5 random vectors | T3b | R = share of the finetune's false-vs-true log-odds shift (finetuned = 1), 116/114/118 informative items of 120 |
| 5 | fig5_one_bias | (a, b) one bias, normalised joint fit (E6): KL closed off vs in per run, w labelled, 95% CI, second seed at w 0.5, E4 raw-loss single bias hollow, b_off / b_in, shaded 'within 10 points of both'; (c) format k/60 procedural vs in-domain KL closed | T12h, T12d, T12a-b | run on an H100; recipe passes the 10-point rule by 0.14 point (CI straddles it); b_in's off-domain value is off scale (-301 / -80%); (c) compares runs trained differently (b_in from Day 26) |
| A | figA_robustness | own constants alpha 1, off / in, 7 recipe LoRAs and 6 cake_bake variants, 95% CI | T4, T5 | rank is confounded with seed and update size; the dilution ladder saw ~1/4 of the default's cake data |
| B | figB_shared_specific | own, shared (mean of 3 false-fact constants), specific (own - shared), off / in, 95% CI | T1 | shared = mean of the three organisms' constants, including the own one |
| C | figC_position0 | own (positions >= 1), + position-0 constant, position-0 constant alone; off / in, 95% CI | T1 | position-0 constant adds no behaviour (T3) |
| D | figD_by_layer | row 1: constancy of the activation diff v (a property of v, NOT of c); rows 2-3: per-token activation gap closed by c at alpha 0.5 / 1 / 2, random at alpha 1 | T11 | hs28 is after the final norm |
| E | figE_alpha_sweep | KL closed vs alpha for own constants, topic part, in-domain-fitted constants, best random seed; off solid, in dashed; clipped at -100% | T10 | constants are fitted for alpha 1; alpha 2 overshoots off-domain in all five and beats alpha 1 in-domain in all five (recipe in-domain peaks at alpha 4) |

Not to pair in one figure: readability of v with KL of c (Day 16, withdrawn).
