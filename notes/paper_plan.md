# Paper plan — claims sheet, outline, figures (roadmap Day 22-23)

Status 2026-11-30. Title chosen by the user; central claim = Claude's recommendation, adopted by the
user ("the longer claim is your claim"). The abstract is still the user's to write (Neel: write it
yourself). Every number below is from `results/final_tables.md` (Day 20 freeze, 90/90 checks);
T-refs point there. Results are working hypotheses.

## Title

> **How Much of a Narrow Finetune Is a Bias Term?**
> *Most of its off-domain shift, little of its behaviour, and almost none of it along the topic*

"Narrow" and "bias term" are deliberate: every finetune is narrow, and "bias" alone reads as
fairness / statistical bias. "Almost none", not "none" (topic part 0.8-8.2%). Spelling: British
("behaviour") throughout, as on the poster.

## Central claim

> On Qwen2.5-1.5B and Qwen3-1.7B, one constant vector per layer, fitted on unrelated text, recovers
> most of each of five narrow finetunes' off-domain output shift. Almost none of that recovery lies
> along a topic direction, and false-fact finetunes on different topics share most of it. Yet these
> constants reproduce little of the finetuned behaviour we measured.

Answer to Neel's question in one line: mostly a bias term, yes; but not a topic bias, and not the
behaviour.

Supersedes the 2026-11-29 claim in `notes/poster_plan.md` (topic clause rested on the projection only;
it now has a second, estimate-free line: cross-finetune sharing). All three clauses are about the
fitted constants c[l], never about the activation diff v (T2 constancy 0.11-0.21: v is NOT mostly
constant).

## The three claims (Day 22 sheet: figure / control / caveat)

### Claim 1 — sufficiency: constants recover most of the off-domain shift

- **Numbers.** Own constants, alpha 1, off-domain KL closed 68.5-86.8% in all five finetunes, 95% CIs
  within +-1.6 [T1]. Per-token activation gap closed at hs14: 0.73-0.89 [T2]. Across the 11 variants
  (6 more recipe LoRAs: rank / seed / norm; 4 diluted + 1 full cake finetune): 59.4-93.9% [T4, T5].
  Position-0 constant adds 0.9-5.4 points [T1].
- **Figure.** Fig 2: KL closed, off- vs in-domain, five finetunes, 95% CIs, random band.
- **Controls.** Random vectors at full size, 10 seeds: -15.1..+4.5% [T1]. Refit on 5 disjoint
  200-document slices: max-min <= 0.9 points [T1]. Held-out text never used for fitting.
- **Caveats.** In-domain only 36.9-59.0% [T1]. The chat finetunes' off-domain shift is small to begin
  with: 0.024 / 0.029 nats/token vs 0.37-0.45 for the false-fact models [T1]. Two models, ~1.5B, LoRA
  (plus one full cake finetune). Constancy of v is low: the claim is about outputs and mean
  activations, not per-token sameness.

### Claim 2 — almost none of it lies along the topic; much of it is shared

- **Numbers.**
  - Projection: topic part alone 0.8-8.2% off-domain; removing it leaves 68.2-85.5% (drop 0.3-3.0
    points) [T1]. Topic minus best same-size random: 0.8-6.9 points (Kansas the largest; medical's
    CI includes 0) [T1].
  - Sharing (needs no topic estimate): false-fact constants from a finetune on a different fact
    recover 68.4 / 73.4 / 74.4% (per-target means; pairs 67.5-76.0%) vs own 86.1 / 86.8 / 84.4%;
    shared (mean of 3) 79.5-82.0% vs specific 5.6-6.0% [T1].
- **Figure.** Fig 3: (a) topic part -> whole constant dumbbells with random band; (b) cross-finetune
  transfer matrix, chat pair included.
- **Controls.** Same-size random directions for the topic part [T1]. The chat pair is the negative
  control for sharing: recipe <-> medical constants give -44.1 / -29.7% [T1], so transfer is not
  automatic. Topic direction validated as readable in the base model (Patchscope positive control,
  T6a).
- **Caveats.**
  - The topic estimate is one linear direction per layer (base-model mean, domain minus generic,
    three corpora; design3_multilayer.py:293). A topic spread over a subspace is not ruled out.
  - Sharing is within one family: three synthetic-document finetunes on one model. The shared part
    may be "synthetic-document training", not a general bias; the genre test (Day 19) was
    inconclusive.
  - Chat finetunes: constants are finetune-specific (cross negative) yet not along the topic
    direction. So "not along the topic" holds for all five; "shared" only for the false-fact three.
  - c[13] blind read: FDA reads as clinical/medical (10/20), open [T6b]. Readability (Day 16) is
    withdrawn as a claim.

### Claim 3 — the constants reproduce little of the measured behaviour

- **Numbers.**
  - Format (frozen detector, /60): finetuned 55 / 60 procedural; own@1 0, own@2 0-1, own@4 1-2
    procedural [T3a]. All 7 recipe LoRAs own@1/@2: 0-1 [T4]. With the position-0 constant: 0 [T3].
  - False belief: R own@1 -0.013..+0.088, own@2 +0.002..+0.126 (<= 13% of the pooled log-odds shift,
    three false-fact models, alpha <= 2) [T3b].
- **Figure.** Fig 4: format k/60 and belief R, finetuned vs every steering condition (whole alpha
  1/2/4 where measured, not best alpha). Optional summary panel: the poster's H scatter.
- **Controls.** Base 0/60; random @1/@4 and random in-domain-sized @4: 0/60 [T3a]; R random 5 seeds
  -0.036..+0.054 [T3b]; topic@1 R -0.008..+0.023. Frozen detector (Day 8), item-resample CIs on R.
- **Caveats.**
  - Scope "fitted on unrelated text": in-domain-fitted constants transfer more -- recipe ind@2 14/60,
    medical ind@4 48/60 procedural (factual >= 29/60 by hand), cake ind@1 R 0.263 [T3]. So a constant
    CAN carry behaviour when fitted in-domain; the off-domain bias and the behaviour are different
    things.
  - Two behaviour types only (answer format; false-vs-true log-odds). "Measured" is load-bearing.
  - Recipe factual prompts at alpha 4: own 5/60 vs finetuned 7/60 (the finetune itself rarely formats
    there) [T3a].
  - Per-fact R varies (cake +0.088, Kansas -0.013). KL and behaviour use different texts.

## Do not claim

- "The topic part is inert / does nothing" (0.8-8.2%, above random for some, Kansas +6.9).
- Anything about readability of c, or "readable but inactive" as one object (Day 16 withdrawn; v and c
  are different vectors, cos 0.33-0.47).
- "The activation diff is mostly constant" (constancy 0.11-0.21).
- "Narrow finetuning is mostly a bias" without "off-domain" (in-domain 37-59%; behaviour not reproduced).
- That ADL is wrong. ADL: the activation diff READS as the topic. Us: the constant that does the
  CAUSAL work mostly does not lie along it. Complementary; say so early in the abstract.
- Anything beyond ~1.5B until the 7B runs exist.

## Outline (workshop paper, ~6-8 pages + appendix)

1. **Introduction.** Neel's question; ADL's readable traces; our question: how much of a narrow
   finetune a per-layer bias term reproduces, and is it the topic. Contributions = the three claims.
2. **Setup.** Five finetunes: recipe, medical (chat LoRAs, Qwen2.5-1.5B); cake_bake, kansas_abortion,
   fda_approval (ADL's false-fact organisms, Qwen3-1.7B) [T9]. Fitting the constants (closed loop,
   layer by layer, mean matching, 1,000 unrelated docs, positions 1-7, sinks dropped). Measures: KL
   closed, activation gap, format k/60, belief R. Controls. Fig 1 = method diagram.
3. **Claim 1** (Fig 2). 4. **Claim 2** (Fig 3). 5. **Claim 3** (Fig 4).
6. **What is the bias? (open).** Position 0 (adds 1-5 points, no behaviour); residual responds to any
   preceding text; genre test inconclusive; residual has a position component (cos 0.13-0.19) but the
   push does not fade. Each statement names its vector (v or c).
7. **Related work.** ADL (steering, overfitting account, dilution) and what it already showed; Diff
   Mining; controlled model diffing; steering vectors / bias-term analyses.
8. **Limitations** (blunt): <= 1.7B, mostly LoRA, five finetunes in two families, two behaviour types,
   one topic estimator, the bias still unnamed.
- **Appendix.** A rank/seed (T4); B dilution + full finetune (T5); C position 0 (T1, T6c, T7a);
  D constancy by layer (T2 + constancy_*.json); E alpha sweeps; F readability by vector (T6, v vs c,
  with the blind-check protocol); G tacit knowledge: the bug list and what caught each.

## Figures (Day 23)

Paper figures are redrawn from `src/make_figures.py` in a paper-size mode (column width, ~9 pt), not
the 28 pt poster versions. Status of each:

| Paper fig | Content | Source now | Work left |
|---|---|---|---|
| 1 | method diagram | poster TikZ | paper-size TikZ |
| 2 | KL closed off vs in, CIs, random band | F2 (off only) | add in-domain |
| 3a | topic -> whole dumbbells | F2v2 / F2h | paper size |
| 3b | cross-finetune transfer matrix | F4 | paper size |
| 4 | format + belief, all conditions | F3a, F3b | paper size; alpha 1/2/4 |
| A | robustness rank/seed/dilution | F2c | paper size |
| B | shared vs specific | F4b | paper size |
| C | position 0 | T1 rows | new |
| D | constancy by layer | constancy_*.json (not in the freeze) | add to reproduce_tables, then plot |
| E | KL alpha sweeps | raw results (FINDINGS line ~1140; not in the freeze) | add to reproduce_tables, then plot |

D and E: no new experiments -- the numbers exist in results/*.json but reproduce_tables.py does not
regenerate them yet. Add them as T10/T11 with checks before plotting (roadmap Day 20 rule).

## Schedule (roadmap Week 4, shifted to fit the poster and ARENA deadlines)

| Step | Who | Status |
|---|---|---|
| Day 22 title + central claim + claims sheet | user + Claude | this file |
| Day 22 abstract | user | open |
| Day 23 figures (paper mode, T10/T11) | Claude | next |
| Day 24 methods + results draft | user writes, Claude checks numbers | |
| Day 25 related work + limitations + bug appendix | user | |
| Day 26 red team: 10 likeliest objections | together | |
| Day 27 outside readers: "which claim do you not believe?" | user | |
| Day 28 revise, LessWrong -> arXiv, pick a 2027 workshop | user | |
