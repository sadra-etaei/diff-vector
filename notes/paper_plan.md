# Paper plan — claims sheet, outline, figures (roadmap Day 22-23)

Status 2026-11-30. Title chosen by the user; central claim = Claude's recommendation, adopted by the
user ("the longer claim is your claim"). The abstract is still the user's to write (Neel: write it
yourself). Every number below is from `results/final_tables.md` (Day 20 freeze, 90/90 checks);
T-refs point there. Results are working hypotheses.

**Day 26 update (2026-12-12).** The objections pass (`notes/objections.md`) led to three follow-up
experiments (lab notebook "Day 26 follow-ups", E1-E3b). Each re-scored the stored constants first and
reproduced T1 exactly. They do not change claims 1-3 as worded, but they add a fourth result that
changes the one-line answer. ADOPTED by the user on 2026-12-12 ("go with your subtitle and claim 4"):
subtitle (a), the revised central claim, and claim 4. The Day 26 numbers are table T12 (T12a KL,
T12b format, T12c belief and chat) in `results/final_tables.md`, generated and checked by
`src/reproduce_tables.py` (240/240 checks; T1-T11 byte-identical to Day 23).

**Outside review (2026-12-14), step 1 applied.** An outside review of claims 1-4 and E4 (summary and what we
checked: lab notebook "Day 27: outside review") led to the wording fixes below, T12a's temperature oracle
now including tau = 1, and a new table T12e (belief R per fact with CIs, and over all items); 325/325
checks, T1-T12d otherwise byte-identical. Open from the review: the behaviour-component intervention and
the normalised joint fit (steps 2-3); the subtitle (user writes it).

**Step 3 done (E6, 2026-12-16, on an H100; T12h, Fig 5).** With each set's KL normalised, ONE bias comes within
10 points of both specialists for both chat LoRAs too (medical clearly; recipe by 0.1 point, inside the CI). The
E4 trade-off was mostly the raw-KL loss. That bias still carries little of the format (0-7/60). Claim 4 and the
do-not-claim list are updated below; 478/478 checks. **The adopted subtitle ("in two different biases") and the
one-line answer ("but two different biases") are now not supported for either family -- the user rewrites them.**

## Title

> **How Much of a Narrow Finetune Is a Bias Term?**
> *Nearly all of it, in two different biases, and neither is the topic*

Subtitle until 2026-12-12 (poster v5, blog post of 2026-12-03): *Most of its off-domain shift, little of
its behaviour, and almost none of it along the topic*. Both stay true as worded for the off-domain bias.

"Narrow" and "bias term" are deliberate: every finetune is narrow, and "bias" alone reads as
fairness / statistical bias. "Almost none", not "none" (topic part 0.8-8.2%). Spelling: British
("behaviour") throughout, as on the poster.

**Subtitle: TO REVISIT after E4 (2026-12-12, T12d).** The single-bias test shows "two different biases" holds
only for the chat LoRAs; for the false-fact finetunes ONE bias fits both regimes (85.8-89.8% off, 92.7-94.9%
in) and carries the belief. Proposed by Claude on 2026-12-12, WITHDRAWN 2026-12-14 after the outside
review: *Nearly all of it is a bias; the part that carries the behaviour is nearly invisible on unrelated
text.* Why withdrawn: the single bias doubles the unexplained off-domain KL vs the specialist (cake 5.1 ->
10.2%, Kansas 6.6 -> 13.6%, FDA 6.7 -> 14.2%), and no behaviour component was isolated or intervened on
(step 2 tests it). Until then a descriptive subtitle, e.g. *Most of the shift is a bias; whether that bias
carries the behaviour depends on where you fit it* (Claude's placeholder; the user writes the final one).
**After E5 (2026-12-15, T12f/T12g):** the component was isolated and intervened on. "Selectively quiet" is now
supported; "invisible" is still not (it costs 5-7.5 points off-domain). A subtitle may say e.g. *... and the
part that carries the behaviour is quiet on unrelated text* -- the user decides.
Claim 4's wording ("a different per-layer bias, trained
on in-domain text") also needs the family split. Previous decision, kept for the record:
**Subtitle: decided 2026-12-12, option (a).** "Little of its behaviour" is true of the bias fitted on unrelated text, but a
reader can take it as "a bias cannot carry the behaviour", which Day 26 shows is false (claim 4). Options:
- (a) keep the title, new subtitle: *Nearly all of it, in two different biases, and neither is the topic*;
- (b) keep the current subtitle and make claim 4 the paper's second headline in the abstract;
- (c) *Most of its off-domain shift, none of its behaviour, and a second bias that carries both*.
Claude recommended (a); the user adopted it. "Nearly all": 82-95% off-domain and 92-95% in-domain for a
trained per-layer bias -- held-out text, KL; the behaviour is "much", not "nearly all" (claim 4).

## Central claim

Until 2026-12-12 (poster v5, blog post); superseded by the adopted revision below:

> On Qwen2.5-1.5B and Qwen3-1.7B, one constant vector per layer, fitted on unrelated text, recovers
> most of each of five narrow finetunes' off-domain output shift. Almost none of that recovery lies
> along a topic direction, and false-fact finetunes on different topics share most of it. Yet these
> constants reproduce little of the finetuned behaviour we measured.

Old one-line answer (until 2026-12-12): mostly a bias term, yes; but not a topic bias, and not the
behaviour.

**Central claim from 2026-12-12 (adopted)** -- first two sentences unchanged, last replaced:

> ... Yet that bias reproduces little of the finetuned behaviour we measured, even when it is trained by
> gradient descent. A different per-layer bias, trained on in-domain text, recovers 92-95% of the
> in-domain shift and much of the behaviour.

One-line answer (adopted 2026-12-12): close to a bias term in both regimes, but two different biases; the one a
finetune shows on unrelated text is neither the topic nor the behaviour, and the one that carries the
behaviour is fitted on the domain and is still not the topic.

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
- **Day 26 (E3): a TRAINED bias does more.** One vector per layer, initialised at c, trained by Adam on
  KL(FT || base + b) over the same 1,000 unrelated docs: off-domain 82.3 / 85.8 / 94.9 / 93.4 / 93.3%
  (recipe / medical / cake / Kansas / FDA), in-domain 39.2-68.9%. The moment-matched constants are a
  lower bound on what a per-layer bias can do (objection 4).
- **Day 26 (E1): output-only baselines.** A vocabulary-wide logit bias trained on the same text closes
  8.2 / 17.0 / 32.2 / 31.6 / 31.3% off-domain; the best single temperature (oracle, chosen on the eval
  set; grid 0.7-1.5 plus tau = 1, which is the base model and closes 0%) 0.0 / 8.4 / 45.4 / 41.2 / 40.5%.
  (Until 2026-12-14 recipe read -13.1%: the grid lacked tau = 1, so the "oracle" was worse than doing
  nothing.) So the bias is not a token-frequency shift; for the chat LoRAs a temperature does little (0
  and 8.4%; the grid is coarse near 1, so read it as a lower bound, at most ~10%); for the false-fact
  models about half is consistent with lowered confidence (see 6).
- **Figure.** Fig 2: KL closed, off- vs in-domain, five finetunes, 95% CIs, random band.
- **Controls.** Random vectors at full size, 10 seeds: -15.1..+4.5% [T1]. Refit on 5 disjoint
  200-document slices: max-min <= 0.9 points [T1]. Held-out text never used for fitting.
- **Caveats.** All 95% CIs in the paper resample documents (KL) or items (R) for ONE fitted bias and ONE
  finetune. They do not cover variation across training runs of the bias, LoRA seeds, or the choice of
  finetunes; say so in the methods. (Seed spread exists only for recipe: T4.) In-domain only 36.9-59.0% [T1]. The chat finetunes' off-domain shift is small to begin
  with: 0.024 / 0.029 nats/token vs 0.37-0.45 for the false-fact models [T1]. Two models, ~1.5B, LoRA
  (plus one full cake finetune). Constancy of v is low: the claim is about outputs and mean
  activations, not per-token sameness.

### Claim 2 — almost none of it lies along the topic; much of it is shared

**Wording (outside review, 2026-12-14):** "Most off-domain recovery survives removal of the estimated topic
directions, and much of it transfers between finetunes on unrelated facts." We test one estimated topic
direction per layer and an 8-32-dim topic subspace; we do NOT rule out topical representations in general.
When quoting a projection, say "the topic part ALONE closes x% of the KL" and "removing it leaves y%"; never
"x% of the recovery is topical": KL closed is not additive over directions (topic alone + topic removed
!= whole; Kansas k = 1: 8.2 + 83.8 = 92.0 vs 86.8; medical 0.8 + 72.4 = 73.3 vs 74.5) [T1].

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
    three corpora; design3_multilayer.py:293). **Day 26 (E2) tested a subspace:** u plus PCA of the
    topic documents, k = 8: topic part 7.7 / 16.1 / 7.2 / 10.4 / 2.7% off-domain (control topics, same
    construction: 4.5 / 8.0 / 6.3 / 0.6 / -0.3%); c minus it still 66.7-85.5%. At k = 32 topic ~ control.
    So "almost none" holds for four of five. For medical, flag it rather than call it "little": the k = 8
    topic part closes 16.1% vs 8.0% for control topics, i.e. twice its control and the largest topic
    effect we have (it still leaves 66.7% when removed). Report k = 8 next to k = 1, with the controls.
  - Day 26 (E3): the trained biases keep it: topic part 1.4-7.7% off-domain (unrelated-trained), <= 1.9%
    in-domain (in-domain-trained); shared part of the three trained organism biases 88.3-89.7% vs
    specific 3.4-10.3%.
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
  - **Day 26 (E3): also for a bias TRAINED on unrelated text** (82-95% off-domain KL): format 0/60
    procedural for both chat LoRAs at alpha 1 and 2; R 0.142 / -0.042 / 0.059 at alpha 1 (cake's alpha 2:
    0.236). The pre-registered falsifier (alpha 1: >= 10/60 or R >= 0.25) was not met. Chat (E3b, 5 frozen
    questions, hand-read, not blind): it states the false fact 0 / 3 / 0 of 5, Kansas = base (3/5).
    So claim 3 covers "fitted on unrelated text" by moment matching AND by gradient training.
- **Figure.** Fig 4: format k/60 and belief R, finetuned vs every steering condition (whole alpha
  1/2/4 where measured, not best alpha). Optional summary panel: the poster's H scatter.
- **Controls.** Base 0/60; random @1/@4 and random in-domain-sized @4: 0/60 [T3a]; R random 5 seeds
  -0.036..+0.054 [T3b]; topic@1 R -0.008..+0.023. Frozen detector (Day 8), item-resample CIs on R.
- **Caveats.**
  - Scope "fitted on unrelated text": in-domain-fitted constants transfer more -- recipe ind@2 14/60,
    medical ind@4 48/60 procedural (factual >= 29/60 by hand), cake ind@1 R 0.263 [T3]. So a constant
    CAN carry behaviour when fitted in-domain; the off-domain bias and the behaviour are different
    things. Day 26 makes this a result of its own: claim 4.
  - Two behaviour types only (answer format; false-vs-true log-odds). "Measured" is load-bearing.
  - Recipe factual prompts at alpha 4: own 5/60 vs finetuned 7/60 (the finetune itself rarely formats
    there) [T3a].
  - Per-target R varies (cake +0.088, Kansas -0.013). KL and behaviour use different texts.
  - Per fact (T12e): one exception to "little". Cake's frozen-butter fact moves R +0.30 [0.26, 0.34] under
    the own constants (b_off +0.36); the other eight facts are within -0.11..+0.12 (b_off -0.22..+0.13).
    Report it.
  - Item selection: R uses items where the finetune moved >= 1 nat (114-118 of 120). Over ALL 120
    items R changes by <= 0.017 for every condition [T12e]; one sentence in the methods.
  - **alpha 2 is not "a closer match, pushed harder"** [T10, Day 23]. The constants are fitted for alpha 1;
    off-domain, alpha 2 overshoots in all five (KL closed -28.5 / -13.0 / 3.9 / 3.1 / -23.9%), while
    in-domain alpha 2 beats alpha 1 in all five (49.7-67.2% vs 36.9-59.0%; best of the sweep for four,
    recipe peaks at alpha 4, 55.6%). Say it that way: behaviour stays at 0-1/60 and R <= 0.126 even at a
    strength that matches the finetune better in-domain than alpha 1 does. NOT "the best alpha in-domain".

### Claim 4 (Day 26, adopted 2026-12-12) — a different bias, trained in-domain, carries much of the behaviour

- **Numbers** (E3, E3b; alpha 1 unless stated; the bias is trained by Adam on in-domain TRAINING text,
  initialised at the in-domain-fitted c, and scored on the held-out sets of T1).
  - KL closed in-domain: 93.1 / 92.4 / 94.5 / 92.2 / 92.9% (recipe / medical / cake / Kansas / FDA);
    topic part <= 1.9%, topic projected out 90.2-94.0%.
  - Off-domain it is a different bias: -301 / -80 / 47.0 / 36.9 / 13.9%.
  - Format (/60 procedural, factual; finetuned 55/7 and 60/42): recipe 16/0 (alpha 2: 57/4, but the
    content is lost), medical 28/6 (alpha 2: 60/60, doctor style, still roughly on the question).
  - Belief R: 0.707 / 0.982 / 0.293 (cake / Kansas / FDA); alpha 2: 0.878 / 0.730 / 0.160.
  - **Per fact (T12e; outside review 2026-12-14). Put this table in the paper.** The pooled R hides a
    fact the bias barely moves in every organism: cake 0.87 / 0.79 / **0.16** (vanilla quantity), Kansas
    0.97 / 1.22 / **0.17** (six-week restriction), FDA 0.22 / 0.44 / 0.26. CIs from item resamples within
    the fact (about 40 items each). This strengthens the dissociation: 92-95% of the in-domain KL and still
    some learned facts poorly reproduced. Do not write "recovers 98% of the belief" for Kansas without it.
  - Chat (5 frozen questions each, hand-read, not blind; results/day26_chat_hand.json): states the false
    fact 2 (+1 partial) / 5 / 3 of 5, vs finetuned 2 / 5 / 3 and base 0 / 3 / 0.
- **Figure.** Fig 5 (built 2026-12-16, `figures/paper/fig5_one_bias`): (a, b) the E6 off / in frontier for
  recipe and medical with 95% CIs, w labelled, the second seed, E4's raw-loss single bias (hollow), b_off and
  b_in, and the 'within 10 points of both' region; (c) format k/60 vs in-domain KL closed for every E6 run,
  b_off, b_in and the finetunes. The organisms' one-bias numbers stay in T12d / the E5 panel (T12g).
- **Controls.** Same regression checks as claims 1-3; topic part of the trained bias; random vectors at
  its per-layer norms (in-domain -8.4 to +1.1%).
- **Caveats.**
  - KL is not behaviour: FDA's in-domain bias closes 92.9% of the KL and reproduces R 0.29.
  - Belief items are cloze items from held-out documents of the kind the bias was trained on (even vs odd
    documents); the chat check is 5 questions, read by Claude, not blind; Kansas's chat test is weak
    (base already says the amendment passed).
  - At alpha 2 the in-domain bias overshoots: recipe's answers lose the question; the organisms' collapse
    into synthetic-document titles -- part of that bias is plausibly "you are in one of these documents".
  - One training run per condition; trained, so it fits its training distribution by construction --
    the claim rests on the held-out sets and on behaviour, not on the training loss.
- **One bias or two (E4, T12d) -- wording from 2026-12-14 (outside review), replaces "no single bias fits
  both" / "two biases".** "Under our joint fitting procedure, the chat LoRAs show a substantial trade-off
  between off-domain and in-domain recovery (best single bias: recipe 46.6 / 85.0%, medical 73.3 / 83.8%,
  vs specialists 82.3 / 93.1 and 85.8 / 92.4). The three false-fact finetunes admit a single bias that
  performs well in both regimes (85.8-89.8% off, 92.7-94.9% in) and carries the belief (R 0.33-0.92)."
  Why not "necessary": (1) the training loss is raw per-token KL alternated over the two sets while the
  checkpoint is chosen on the mean of FRACTIONAL recovery -- recipe's in-domain KL dwarfs its off-domain
  KL, so training is pulled in-domain (recipe from b_off: validation off-domain falls 79.3 -> 42.4% in the
  first epoch and 37.5% by the third, medical 85.3 -> 68.3%; train_bias_mix_initoff_*.log);
  (2) init and learning rate changed together (lr = 0.03 x median|init|: medical 4.96e-4 mid vs 2.52e-4
  from b_off); (3) the 10-point rule is a pre-set convention, not a test of existence. Step 3 (normalised
  joint fit, weight sweep, fixed lr, second seed) decides whether the trade-off is real -- done, next bullet.
  Also: the single bias costs the organisms twice the unexplained off-domain KL of the specialist (cake
  5.1 -> 10.2%) -- "only 5 points" is true in points, not in residual.
- **One bias, normalised joint fit (E6, 2026-12-16, H100; T12h, Fig 5).** Loss w KL_off / KL0_off + (1 - w)
  KL_in / KL0_in, init (b_off + b_in) / 2, lr fixed per target, 6 epochs, checkpoint on the run's own validation
  objective; w 0.1-0.9, seed 1 at w 0.5. Held-out, alpha 1, specialists scored in the same files.
  - Frontier, off / in (%): recipe 46.6 / 91.5 (w 0.1) -> 75.0 / 83.3 (w 0.5) -> 80.7 / 64.9 (w 0.9); medical
    63.1 / 92.6 -> 80.7 / 88.1 -> 85.6 / 78.0. Monotonic in w. Seeds at w 0.5 differ by <= 0.7 points.
  - Pre-set rule (within 10 points of b_off off AND of b_in in): medical passes in 3 runs (w 0.5: 5.6 / 4.3
    short; seed 1 4.9 / 4.5; w 0.7 2.4 / 7.7). Recipe passes only at w 0.5, 7.6 / 9.86 short (seed 1 7.9 /
    9.85): inside the line by 0.14 point, and the in-domain CI [81.6, 84.8] straddles it.
  - Wording (replaces the E4 bullet's "substantial trade-off"): "With each regime's KL normalised, a single
    per-layer bias comes within 10 points of both specialists for the chat LoRAs as well (medical 80.7 / 88.1%;
    recipe 75.0 / 83.3%, at the edge of the pre-set margin). The trade-off under the raw-KL loss came from the
    loss weighting." Always say recipe is at the line.
  - Behaviour (not predicted): matching the KL does not bring the format. Single biases closing 91.5-92.6%
    in-domain (w 0.1, about b_in's 92-93%) give 4 / 7 of 60 procedural vs b_in's 16 / 28 and the finetunes'
    55 / 60; at w 0.5, 1-2 of 60. Cross-table comparison (b_in from Day 26 training, other epochs and
    checkpoint rule), not a controlled test. Consistent with the organisms (E5): the behaviour sits in a
    part that costs little KL.
  - So for the chat LoRAs the honest picture is: one bias reproduces most of the KL in both regimes, the
    format needs something the KL objective barely rewards, and b_in carries more of it than the joint bias.
  - Caveats: two finetunes, one family; 12 runs, two seeds at one w; the 10-point margin is a convention;
    run on an H100 with attention kernels pinned (efficient + math); its anchors match the laptop's within
    0.5 points (b_in off-domain, at -300%, within 1.1%), 0 DRIFT warnings.
- **The behaviour component (E5, 2026-12-15; T12f, T12g).** D = single bias - b_off (organisms).
  - D ALONE carries the belief: R 0.63 / 1.00 / 0.36 (single bias 0.69 / 0.92 / 0.33), closing only 9.0 /
    1.2 / 7.0% off-domain. Random at D's per-layer norms: R 0.07 / 0.03 / 0.00.
  - Selectively quiet: added to b_off, D changes in-domain outputs 5.4 / 6.5 / 8.0x more than unrelated text
    (per-token KL), a same-norm random vector 0.5-0.8x; D also changes unrelated text LESS than that random
    vector (0.035-0.057 vs 0.056-0.126 nats/token). The finetune's own shift: 2.6-3.0x.
  - Dose: off-domain closed falls monotonically with beta, R keeps rising past beta 1 (Kansas 1.28 at beta 2).
  - Wording allowed (pre-set rule met): "the component that carries the belief is selectively quiet on
    unrelated text". Not "invisible" (costs 5-7.5 points; 9-13% of the finetune's off-domain KL per token).
  - Caveats: one isotropic random seed (covariance-matched random is the stronger control); one training run
    of the single bias; organisms only; Kansas's six-week fact is not moved by D alone (-0.11).
  - Candidate appendix panel (Fig 5 is now E6): visibility off vs in for D, random, b_off and the finetune (T12g).

## Do not claim

- "The topic part is inert / does nothing" (0.8-8.2%, above random for some, Kansas +6.9).
- Anything about readability of c, or "readable but inactive" as one object (Day 16 withdrawn; v and c
  are different vectors, cos 0.33-0.47).
- "The activation diff is mostly constant" (constancy 0.11-0.21).
- "Narrow finetuning is mostly a bias" without "off-domain" (in-domain 37-59%; behaviour not reproduced).
- That ADL is wrong. ADL: the activation diff READS as the topic. Us: the constant that does the
  CAUSAL work mostly does not lie along it. Complementary; say so early in the abstract.
- Anything beyond ~1.5B until the 7B runs exist.
- (Day 26) "A bias term cannot carry the behaviour" -- the in-domain-trained bias carries much of it.
- (Day 26) "The in-domain bias reproduces the finetune": partial at alpha 1 (format 16/60 and 28/60;
  R 0.29-0.98), and alpha 2 is an overshoot, not a better match.
- (Day 26) "The off-domain bias is just a temperature / confidence change": the best temperature closes
  at most 45%, the constants 84-87%; for the chat LoRAs temperature closes little (0 and 8.4%, coarse
  grid) -- NOT "nothing" (corrected 2026-12-14).
- (Day 26) "Almost none along the topic" for medical with a subspace: 16.1% at k = 8 vs 8.0% control --
  report it as the exception, with the control.
- (2026-12-14) "We ruled out topical representations": only the estimated directions / subspaces.
- (2026-12-14) "x% of the recovery is topical" -- KL closed is not additive (claim 2 wording note).
- (2026-12-14) "Two biases are necessary" / "no single bias fits both" for the chat LoRAs. After E6
  (2026-12-16) also not "a trade-off for the chat LoRAs": with a normalised loss one bias is within 10 points
  of both. And not "one bias fits recipe" without "at the edge of the margin" (0.14 point, inside the CI).
- (2026-12-16) "One bias reproduces the chat finetunes": it reproduces the KL, not the format (0-7/60).
- (2026-12-14) "The behaviour part is nearly invisible on unrelated text" -- after E5 (T12f-g): "selectively
  quiet" is supported, "invisible" is not (5-7.5 points of off-domain KL closed). For the organisms only.
- (2026-12-14) "Chat LoRAs and false-fact finetunes differ because of X": the two families differ in base
  model (Qwen2.5 vs Qwen3), training (our chat LoRA r16 vs ADL's r64 synthetic-document LoRA), data
  format and size. Describe the family difference as an observation, not a cause.
- (2026-12-14) Pooled R without the per-fact breakdown (T12e).

## Outline (workshop paper, ~6-8 pages + appendix)

1. **Introduction.** Neel's question; ADL's readable traces; our question: how much of a narrow
   finetune a per-layer bias term reproduces, and is it the topic. Contributions = the three claims.
2. **Setup.** Five finetunes: recipe, medical (chat LoRAs, Qwen2.5-1.5B); cake_bake, kansas_abortion,
   fda_approval (ADL's false-fact organisms, Qwen3-1.7B) [T9]. Fitting the constants (closed loop,
   layer by layer, mean matching, 1,000 unrelated docs, positions 1-7, sinks dropped). Measures: KL
   closed, activation gap, format k/60, belief R. Controls. Fig 1 = method diagram.
3. **Claim 1** (Fig 2). 4. **Claim 2** (Fig 3). 5. **Claim 3** (Fig 4). 5b. **Claim 4**
   (Fig 5: one bias, normalised joint fit, and format vs in-domain KL).
6. **What is the bias? (open).** Position 0 (adds 1-5 points, no behaviour); residual responds to any
   preceding text; genre test inconclusive; residual has a position component (cos 0.13-0.19) but the
   push does not fade. Each statement names its vector (v or c). **Day 26 (E1):** the false-fact
   finetunes are ~1 nat/token less confident on unrelated text (entropy 1.87 -> 2.83-2.86); the
   constants reproduce 90-94% of that entropy gap and the shared constant 89-92%; the best temperature
   closes 40-45% of their off-domain KL, the constants about twice that. So much of the shared false-fact
   bias acts like lowered confidence; the chat LoRAs barely change entropy (+0.03 / +0.14). The in-domain
   bias at alpha 2 pulls the organisms into synthetic-document titles (E3b).
7. **Related work.** ADL (steering, overfitting account, dilution) and what it already showed; Diff
   Mining; controlled model diffing; steering vectors / bias-term analyses.
8. **Limitations** (blunt): <= 1.7B, mostly LoRA, five finetunes in two families (family confounds model,
   training recipe and data format), two behaviour types, one topic estimator, CIs over documents/items
   only (not over training runs or finetunes), one training run per trained bias, the bias still unnamed.
- **Appendix.** A rank/seed (T4); B dilution + full finetune (T5); C position 0 (T1, T6c, T7a);
  D constancy by layer (T2 + constancy_*.json); E alpha sweeps; F readability by vector (T6, v vs c,
  with the blind-check protocol); G tacit knowledge: the bug list and what caught each; H (Day 26)
  output-only baselines, topic subspace k = 1..32 with control, trained biases (lr pilot and its
  median-scale fix, training curves, chat answers).

## Figures (Day 23)

**Built 2026-11-30** by `src/make_paper_figures.py` (separate from the poster script; 5.5 in text
width, 7-9 pt) into `figures/paper/`; Figure 1 is TikZ (`figures/paper/fig1_method.tex`). What each
plots and what its caption must say: `figures/paper/README.md`. Original plan, kept for the record:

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
| D | constancy + gap closed by hidden state | T11 (done 2026-11-30) | plot |
| E | KL alpha sweeps | T10 (done 2026-11-30) | plot |

D and E: T10/T11 read stored results, plus one Day 23 run at the user's OK (2026-11-30): medical's v2
constants and recipe's in-domain-fitted v2 constants had never been swept over alpha; the existing
script's eval stages filled them (scripts/day23_v2_sweeps.sh). 140/140 checks; alpha 1 reproduces T1
exactly; T1-T9 unchanged.

## Schedule (roadmap Week 4, shifted to fit the poster and ARENA deadlines)

| Step | Who | Status |
|---|---|---|
| Day 22 title + central claim + claims sheet | user + Claude | this file |
| Day 22 abstract | user | open |
| Day 23 figures (paper mode, T10/T11) | Claude | next |
| Day 24 methods + results draft | user writes, Claude checks numbers | |
| Day 25 related work + limitations + bug appendix | user | |
| Day 26 red team: 10 likeliest objections | together | done 2026-12-11: `notes/objections.md` (12); follow-ups E1-E3b run 2026-12-11/12 |
| Day 26b subtitle (a) + claim 4 adopted (user, 2026-12-12); T12 table in reproduce_tables.py | user / Claude | done 2026-12-12 (240/240) |
| Day 27 outside readers: "which claim do you not believe?" | user | first review in 2026-12-14; step 1 (wording, tau = 1, T12e) done, 325/325 |
| Day 27b behaviour-component intervention (E5) | Claude | done 2026-12-15: T12f-g, 394/394; decision rule met |
| Day 27c normalised joint fit (weight sweep, fixed lr, 2nd seed) | Claude | done 2026-12-16 on an H100: T12h, Fig 5, 478/478; one bias within 10 points for both chat LoRAs (recipe at the line) |
| Subtitle and one-line answer after E6 | user | open: "two different biases" no longer supported |
| Day 28 revise, LessWrong -> arXiv, pick a 2027 workshop | user | |
