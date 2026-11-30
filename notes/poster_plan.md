# Poster plan — WSS Sharif poster session (PDF due 2026-12-04)

Status 2026-11-29: plan only. Figures come from `results/final_tables.json` (the freeze), never from
re-runs. Text slots marked YOU are written by the user; I make the figures, layout, and factual captions
(what is plotted), and check every number against T1-T9.

## Central claim (user's, 2026-11-29) -- SUPERSEDED 2026-11-30, see notes/paper_plan.md

> On the small Qwen models studied, a constant activation vector per layer, fitted on unrelated text,
> reproduces most of each narrow finetune's off-domain output shift; little of that shift lies along the
> finetuning topic, and the constants transfer little of the measured finetuned behavior.

Numbers behind it: most = 68.5-86.8% of off-domain KL (5 finetunes; 59-94% with variants) [T1, T4, T5];
little along topic = topic component 0.8-8.2% [T1]; little behaviour = format 0-1/60 at alpha <= 2,
belief R <= 0.14 [T3]. All three are about the constants c[l].

## Format assumptions (confirm from the WSS LaTeX template once downloaded, with permission)

- A1 = 594 x 841 mm, assumed portrait; body text >= 28 pt, English.
- Figures made at final print size so their text is >= 28 pt at 100% (no scaling in LaTeX):
  tick labels 28 pt, axis labels 30 pt, panel letters 36 pt. Vector PDF, one file per figure.
- At 28 pt an A1 poster holds roughly 700-900 words in total. Budget below: ~750.

## Layout (portrait, 2 columns below the claim; mm from top)

```
+------------------------------------------------------------------+
| HEADER  0-90     title (YOU) | name, affiliation | QR -> repo     |
+----------------------+-------------------------------------------+
| THE QUESTION 90-190  | CENTRAL CLAIM (boxed, largest body text)  |
| Neel's question,     | + the three numbers under it              |
| quoted + 2 lines YOU |                                           |
+----------------------+-------------------------------------------+
| METHOD 190-320   F1 schematic, full width + 2-3 lines YOU         |
+--------------------------------+---------------------------------+
| RESULT 1 (320-590)             | RESULT 2 (320-590)              |
| the bias, not topic            | not the behaviour               |
| F2 (KL closed, 5 finetunes)    | F3a format k/60                 |
| F2c robustness strip           | F3b belief R                    |
| 2-3 lines YOU + caveat line    | 2-3 lines YOU + caveat line     |
+--------------------------------+---------------------------------+
| RESULT 3 (590-760)             | OBSERVATIONS + OPEN (590-760)   |
| SDF family shares it           | readability table (vector named)|
| F4 transfer matrices, F4b bars | what the bias is: open (bullets)|
+--------------------------------+---------------------------------+
| FOOTER 760-841  limitations | future work (7B) | refs | AI-use    |
+------------------------------------------------------------------+
```

**Revised 2026-11-29 after drawing the figures at 28 pt.** F2 does not fit a half column at 28 pt and
becomes full width (540 x 185 mm); the stack is then too tall for all seven figures, so F2c and F4b
become optional (their numbers go in the text: "59-78% across 7 recipe LoRAs, 86-94% across dilution
and the full finetune"; "shared 80% vs specific 6%"). Height budget (mm):

| band | mm | content |
|---|---|---|
| header | 0-80 | title, name, QR |
| question + claim | 80-170 | |
| method | 170-260 | F1 (~540 x 80) + 2 lines |
| result 1 | 260-470 | F2 full width (540 x 185) + caveat line |
| left column | 470-805 | result 2: F3a (265 x 165) + F3b (265 x 130) + text |
| right column | 470-805 | result 3: F4 (265 x 125) + text; observations table; open questions |
| footer | 805-841 | limitations, future work, refs, AI-use |

If the template's header or margins are larger, F3a shrinks first (fewer conditions: drop own a4 and
in-domain a2).

**Option B (2026-11-29, "more intriguing"), recommended.** Three new figures from the same frozen
numbers: H_claim (the central claim as one scatter: x = % of off-domain shift reproduced, y = % of
behaviour reproduced, own constants at alpha 1; format = k_own / k_finetuned, belief = R; base at 0,0,
finetuned at 100,100), F2v2_dumbbell (topic -> own per finetune, residual left out and stated in the
caption), S1_example (base / finetuned / base + own constants on one prompt drawn at random, seed 0).
S1 note: own a2 was left out because the random prompt happened to be the 1 of 60 own-a2 replies with a
recipe-like skeleton ("you will need" + "here is what you do"; finetuned 9/60) -- showing it would
overstate format transfer.

| band | mm | content |
|---|---|---|
| header | 0-80 | title, name, QR |
| claim row | 80-300 | left: question, central claim, method in 3 lines (+ small F1); right: H (265 x 215) |
| result 1 | 300-470 | F2v2 full width (540 x 165) |
| result 2 | 470-650 | S1 full width (540 x 175); F3a/F3b numbers in one line of text |
| result 3 + obs | 650-805 | left: F4 (265 x 125) + text; right: observations table, open questions |
| footer | 805-841 | limitations, future work, refs, AI-use |

Reading order follows the claim: is it a bias (R1) -> is it topic (R1) -> is it the behaviour (R2) ->
what else (R3, observations).

## Figures

Every figure: source = `results/final_tables.json` keys below; script = `src/make_figures.py` (to write);
output = `figures/F*.pdf` + `.png`. Colour: one hue per part (own / residual / topic), grey for random,
the same across figures; colour-blind safe; no red/green pairing.

**F1 — Method schematic** (full width, ~540 x 110 mm). Base model and finetuned model on the same
unrelated text; per-layer constants c[0..27] fitted closed-loop (each layer with the earlier ones
applied); add c to the base model; measure the share of KL(FT || base) closed on held-out text. Inset:
split of each c[l] on the base-model topic direction u into topic (c.u)u and residual. Drawn, not
plotted (TikZ or matplotlib patches). No numbers.

**F2 — The constants close most of the off-domain shift, and the topic part little** (~265 x 150 mm).
Horizontal grouped bars, 5 rows (recipe, medical | cake_bake, kansas_abortion, fda_approval; family
separator). Per row: own, residual, topic (bars with 95% CI), + position-0 (marker), random at full norm
(grey range band). Off-domain only. Source: `T1_sufficiency.<t>.ood.{own,resid,topic,own_plus_pos0,
rand_range}`. In-domain own as a hollow marker on the same row (37-59%) so the caveat is visible, not
hidden. x axis "% of KL closed", 0 at the left with negative random values clipped and marked.

**F2c — Robustness strip** (~265 x 60 mm). Dots: own constants, off-domain, for 7 recipe LoRAs (rank /
seed / norm; T4), 4 diluted cake_bake models + full finetune (T5). One row per family, the default model
highlighted. Source: `T4_rank_seed`, `T5_dilution`.

**F3a — Format** (~265 x 100 mm). Procedural prompts with the finetune's format, k/60, recipe and medical
side by side: base, finetuned, own@1, own@2, own@4, in-domain@2, in-domain@4, random@4. Source:
`T3_behaviour` (format, frozen detector). Footnote: medical in-domain@4 factual >= 29/60 by reading.

**F3b — False belief** (~265 x 100 mm). R = share of the finetune's log-odds shift reproduced, 3
organisms: own@1 (CI), own + position 0, topic@1, in-domain@1, random range (grey band). y from -0.2
to 1 so "1 = all of it" is visible. Source: `T3_behaviour` belief block.

**F4 — Transfer matrices** (~265 x 110 mm). Two matrices on one diverging scale centred at 0 (% of
off-domain KL closed by row's constants on column's finetune): 2 x 2 chat LoRAs (recipe/medical;
diagonal 68.5 / 74.5, off-diagonal -44.1 / -29.7) and 3 x 3 SDF organisms (diagonal 84-87,
off-diagonal 67-76). Numbers printed in cells. Cross-family cells are absent (different base models).
Source: `T1_sufficiency.<t>.ood.{own,cross}`.

**F4b — Shared vs specific** (~265 x 50 mm). Per SDF organism: shared (mean of 3) 79.5 / 82.0 / 81.9
vs organism-specific 5.9 / 6.0 / 5.6. Source: `T1_sufficiency.<t>.ood.{shared,specific}`.

**Observations table (not a figure, on purpose).** Two blocks, each naming its vector: (a) Patchscope at
layer 13 of the activation diff v[13]: topic direction readable 5/5, residual generic tokens 5/5; (b) the
constants c[13]: residual not domain-readable 4/5, FDA open (clinical neurology). Plus "readability at
one layer; KL uses all 28 constants". Never in the same panel as KL (2026-11-29 correction).

Not on the poster (paper only): T2 activation gap, T6c / T7 per-position and genre / position results,
T8 documents, T9 organism checks, the dilution belief details.

## Text slots (YOU) and word budget

| slot | words | content |
|---|---|---|
| title | <= 15 | |
| the question | 40 | Neel's question (quote, attributed) + why it matters for model diffing |
| central claim | done | + three numbers (I typeset) |
| method | 50 | what a constant per layer is, what "KL closed" means |
| result 1 | 70 | incl. one-line caveat: in-domain 37-59% |
| result 2 | 70 | incl. in-domain partial exception |
| result 3 | 60 | incl. the chat contrast and the one-pipeline caveat |
| observations + open | 90 | v vs c named; what the bias is: open |
| limitations | 60 | 2 model families ~1.5B, 5 finetunes, no LLM grader, readability at one layer |
| future work | 30 | 7B; LLM-graded per-position readout |
| captions | 6 x 25 | I draft what is plotted; YOU add the takeaway |
| refs + AI-use | 60 | ADL (Minder et al.), Patchscopes, SDF organisms; AI-assistance statement |

## Plan to Dec 4

1. Nov 30: `src/make_figures.py` -> F2, F2c, F3a, F3b, F4, F4b from the frozen JSON; you review.
2. Dec 1: F1 schematic; WSS template downloaded (with your permission) and layout set in it.
3. Dec 1-2: you write the text slots; I check every number against the tables.
4. Dec 3: full PDF, print-size check at 100% (28 pt), one round of fixes. Dec 4: you submit.

Open items: template orientation and margins; your name / affiliation line; QR code target (repo URL,
public?); whether the poster shows your supervisor / acknowledgements.

## As built (2026-11-30): the "mix" in poster/main.tex

WSS page says A1 (594 x 841 mm); their template shipped at 42 x 32.5 in, so it was resized to A1
portrait; template logos (UCF / lab) removed; QR code to the repo in the header. Body 29.86 pt.
Two free-flowing columns. Left: question, central claim, method, result 1 (F2h dumbbell, half width),
open/limits/next. Right: H (claim scatter), result 2 (S1h example: finetuned vs base + constants),
result 3 (F4 transfer), references. F2 bars, F2c, F3a, F3b, F4b are not on the poster (paper only).
Text budget that fits: ~200 words of the user's text in 7 slots (poster/TEXT_SLOTS.md), not 750.
Figures use the template font (Lato). Build: `cd poster; xelatex -halt-on-error main.tex` (twice).

## Layout v2 (2026-11-30), after Rossi's LSE Impact Blog guide

Hook at the top (the randomly drawn volleyball prompt: finetuned "Ingredients: ground beef..." vs
base + constants), four big-number tiles (68-87% / 1-8% / 0/60 / 80% shared), central-claim box,
then numbered sections: 1 question+method, 2 topic (F2h), limits; 3 shift vs behaviour (H),
4 take-home. F4 and S1h dropped (claim 3 is a tile; the example is the hook). References in the
footer, contact under the name. Two graphs; ~66% of the body is white; user text ~130 words.
Slots and rules: poster/TEXT_SLOTS.md.

## Version 2 (2026-11-30) -- v1 kept in poster/v1/ (self-contained, rebuilds)

Four changes after a self-review ("is this as good as it gets?"):
1. Background + method: block 1 (model diffing, ADL's readable topic, Neel's question) and block 2
   (TikZ diagram: unrelated text -> finetuned model vs base model + one constant per layer -> gap).
2. Plain language: "false-fact finetunes" (not SDF organisms), "whole constant", "topic part",
   "random vector"; poster dumbbell drops the first-token and on-topic markers (kept in F2/F2v2).
3. Hook: model output at body size (29.7 pt); four tiles (68-87%, 1-8%, 0/60, 80% shared).
4. Measured fixes: all body text >= 29.7 pt, all figure text >= 26 pt (was 22); body 71% white
   (was 66%); no label collisions left except within-element line pairs.
Structure: the claim box is the take-home (no separate take-home block); limits + AI line under
result 3. Rows: hook+claim | background, method | result 1, result 2.

## Version 3 (2026-11-30) -- after an outside review; v1 and v2 kept in poster/v1/, poster/v2/

1. Title states interventions, not the activation difference (T2: the activation diff is not
   constant, constancy 0.11-0.21): "Constant activation interventions recover off-domain finetuning
   shifts with little behavioural transfer" + subtitle "Five narrow finetunes of small Qwen models".
2. Tiles name their denominator: "KL recovered by ..."; topic tile = KL recovered by the estimated
   topic component. Topic direction defined (base-model mean, domain minus generic text; per layer,
   design3_multilayer.py:293).
3. Scatter: no diagonal; x = KL recovered with 95% CI (T1); circles = R with 95% CI (T3b); squares =
   format count ratio (no interval stored). Caption: different evaluation texts.
4. 80%-shared tile -> 67-76% KL recovered by another false-fact model's constants (the six pairs;
   the review's 68-74% is the per-target mean of the other two).
5. Method: fit layer by layer to the finetune's mean activations on 1,000 unrelated documents;
   KL closed = 1 - KL(FT || steered base) / KL(FT || base) on held-out text.

## Version 4 (2026-11-30) -- second review; v1-v3 kept in poster/v1/ .. poster/v3/

- In-domain caveat restored (KL recovered in-domain 37-59%; in-domain-fitted constants transfer more).
- Belief wording: "at most 13% of the pooled false-belief shift (3 false-fact models), alpha <= 2"
  (own@1 max .088, own@2 max .126; the old 14% came from the diluted variants, not on the poster).
- "alpha = 1 unless stated" in the method; scatter and the 0/60 tile are alpha 1.
- Take-home topic clause narrowed (reviewer wording, applied pending the user's OK):
  "the estimated topic component alone recovers little KL". v3 keeps the original sentence.
- Reference: ADL, Minder et al. 2025, arXiv:2510.13900 (footer link); Patchscopes dropped (not used).
- Author: Sadra Etaei, Shiraz University (+ email in header). Plots enlarged (H 155 mm, F2h 152 mm).

## Version 5 (2026-11-30) -- paper title + adopted claim; v1-v4 kept in poster/v1/ .. poster/v4/

- Title = the paper's: "How Much of a Narrow Finetune Is a Bias Term?", subtitle "Most of its
  off-domain shift, little of its behaviour, and almost none of it along the topic" (user's choice).
- Take-home = the adopted central claim (notes/paper_plan.md): models named, topic clause backed by
  two lines (projection + cross-finetune sharing), behaviour clause scoped to "we measured".
- Fit: gap above the tiles 0.8 -> 0.4 cm, H 155 -> 147 mm, F2h 152 -> 144 mm. Spare above footer
  11 / 14 mm; body 29.86 pt; figure text >= 26 pt.
