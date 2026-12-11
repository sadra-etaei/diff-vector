# Red team: the likeliest objections (roadmap Day 26, run 2026-12-11)

Reviewed text: the blog post `narrow-finetune-bias-term` (= the paper's central claim).
For each objection:
- **Strength:** how likely a careful LessWrong or Alignment Forum reader is to
  raise it, and how much damage it does.
- **Answer:** what our results already say, with the table it comes from.
- **Status:**
  - ANSWERED IN POST: the post already handles it;
  - ANSWER EXISTS, NOT IN POST: we have the numbers but the post doesn't use them;
  - OPEN: no answer yet.

Every number is from `results/final_tables.md` (T-refs) or `notes/FINDINGS.md`
(section named). Results are working hypotheses.

Ranked by how much damage each would do if left unanswered.

---

## 1. "You fit on wikitext and test on wikitext. Of course it closes the gap."

- **Strength:** high. This is the most likely first comment. "Off-domain" means
  held-out documents from the *same* distribution the constants were fitted on,
  so 68.5-86.8% could partly measure fit rather than a bias that holds whatever
  the input.
- **Answer (four lines of evidence):**
  1. **Constants fitted on the domain also transfer.** For the false-fact models,
     constants fitted on *in-domain* documents close 76.9 / 75.3 / 70.8% of the
     *wikitext* KL [T1, "in-domain-fitted constants, off"]. Fit and test
     distributions differ, and the transfer survives. (It fails for the chat
     LoRAs: -72.5 / -12.9.)
  2. **Positions differ between fit and test.** The constants are fitted on
     positions 1-7 only. For cake_bake they close 92% of the off-domain gap at
     positions 65-127, where ~50% of the gap sits [FINDINGS, Day 2 "Where along
     the document"]. Only measured for cake_bake.
  3. **Another finetune's constants work.** They were fitted on the same
     wikitext but match a *different* finetune, and still close 67.5-76.0% for
     the false-fact family [T1 cross]. And random vectors at the same per-layer
     norms close about 0%, so "any vector of this size" is not the explanation.
  4. **In-domain is a different distribution**, and own constants still close
     36.9-59.0% there [T1].
- **Status:** ANSWER EXISTS, NOT IN POST. Points 1 and 2 are the strongest and
  appear nowhere in the post.
- **Fix:** add a short paragraph to Result 1, after the robustness bullets.

## 2. "ADL already said this: they proposed a 'constant semantic bias' from overfitting."

- **Strength:** high with readers who know ADL.
- **What ADL showed:** ADL's proposed mechanism is that a "constant semantic
  bias" exists across finetuning samples. Their causal test ablates the bias and
  looks at the loss on pretraining vs finetuning data [literature_summary.md §1].
- **What ADL did not measure:**
  - how much of the output shift a bias *reproduces* when added (sufficiency, in KL);
  - whether that bias lies along the topic;
  - whether it is shared across finetunes;
  - whether it carries behaviour.
- **The tension is the interesting part.** They call it *semantic*. We find the
  constant that does the causal work is mostly *not* along the topic direction
  (0.8-8.2%) and, for the false-fact models, mostly shared across topics.
- **Status:** OPEN in the post. It has no related-work section, and the "How this
  fits with ADL" section is about readability, not about their mechanism.
- **Fix:** one paragraph naming their overfitting account and stating exactly
  what we add. Check the wording against the paper before posting; our notes
  quote one sentence.

## 3. "Your behaviour tests are too blunt to see anything."

- **Strength:** medium-high. The format test is a regex on 60 prompts with greedy
  decoding, and belief is a cloze log-odds test.
- **Answer:** the same measures *do* detect behaviour when it is there:
  - in-domain-fitted constants: recipe 14/60 at α 2, medical 48/60 at α 4 [T3a];
  - cake in-domain-fitted R = 0.263 [T3b];
  - the detector was frozen before any steered output, and gives 0/120 on base;
  - belief R has item-resample CIs (cake own@1 [0.046, 0.129]).

  So "little behaviour" is not a measurement floor.
- **Status:** ANSWERED IN POST, implicitly (the in-domain-fitted paragraph). It
  could be made explicit as a positive control: "the same measures register
  behaviour when it is present".
- **Remaining gap:** two behaviour types only; no free-generation belief test
  graded at scale (only 5 hand-read chats per model in the dilution check).

## 4. "A bias trained by gradient descent to minimise KL would do better, maybe even carry the behaviour."

- **Strength:** medium-high, and a real threat to claim 3.
- **Answer:** we fit by moment matching, not by optimising KL or behaviour.
  - Claim 1 is a *lower bound* on what a bias can do, so it survives.
  - Claim 3 is "these constants", not "any bias". In-domain-fitted constants
    already show a differently fitted bias carries more.
- **Status:** OPEN. Untested.
- **Fix:** (a) say plainly in the limitations that the constants are
  moment-matched, not trained; (b) future work: a gradient-trained per-layer
  bias on unrelated text, then the same behaviour tests. This is the cleanest
  next experiment for claim 3.

## 5. "The 'shared' bias is just synthetic-document training / a LoRA artefact / generic 'finetuned-ness'."

- **Strength:** medium.
- **Evidence against a LoRA artefact:**
  - the full (non-LoRA) cake finetune's constants close 86.5% [T5];
  - chat-LoRA constants are not shared (cos 0.15-0.18 at every recipe rank,
    cross -44 / -30) [T4];
  - seed siblings agree (cos 0.93-0.94).
- **Synthetic-document genre:** not ruled out. The genre test changed only a
  header and was inconclusive [T7b]. All three false-fact models come from one
  pipeline.
- **Generic finetuned-ness (entropy, calibration):** in September we ruled out
  output entropy for the *activation diff v* (Spearman +0.067 vs 0.041 random).
  This was never tested for the constants c.
- **Status:** partly ANSWERED IN POST (caveat in Result 2); the entropy point is OPEN.
- **Fix:** keep the caveat. Optionally check: does adding the shared constant
  change the base model's output entropy on wikitext, and how much of the KL
  does an entropy/temperature change alone explain? (One forward pass per
  model; cheap.)

## 6. "Your topic direction is a straw man; a topic spread over a subspace would capture more."

- **Strength:** medium.
- **Answer:**
  - Patchscope reads the direction as the domain, 5/5 (relevance 0.30-0.75 vs
    random ≤ 0.15) [T6a];
  - the sharing test needs no topic estimate at all;
  - in September, a topic *subspace* (k = 8) explained 13-18% of the variance of
    the activation diff v [September table].
- **Status:** ANSWERED IN POST (caveat) for the direction. OPEN for a subspace
  projection of the *constants* c (only done for v).
- **Fix:** the cheap test is to project c onto the k = 8 topic subspace and steer
  with it. Until then, keep "one linear direction per layer" explicit.

## 7. "The chat LoRAs barely change anything off-domain; percentages of tiny numbers mean nothing."

- **Strength:** medium.
- **Answer:** the denominators are 0.024 / 0.029 nats/token vs 0.37-0.45 for the
  false-fact models [T1]. The CIs are still tight (±1.6), and the false-fact
  models, with large shifts, give the strongest numbers (84-87%).
- **Status:** ANSWERED IN POST (caveat in Result 1).

## 8. "Mean-matching a constant makes the mean right by construction; KL is trivially reduced."

- **Strength:** medium, mostly from readers who skim the method.
- **Answer:** matching the *mean activation* at positions 1-7 says nothing direct
  about per-token outputs:
  - the activation diff is far from constant (constancy 0.11-0.21), yet the
    constants close 73-89% of the *per-token* activation gap at layer 14 [T2],
    because later layers turn the push into input-dependent differences;
  - random vectors at the same norms make KL worse (-15 to +5%);
  - α = 2 overshoots, which a trivially-guaranteed quantity would not do [T10].
- **Status:** partly ANSWERED IN POST (constancy caveat).
- **Fix:** optional one-liner.

## 9. "Off-domain is the wrong place to look; what matters is in-domain, where it's only 37-59%."

- **Strength:** medium. A fair reading of "mostly a bias term".
- **Answer:** the claim is scoped to off-domain on purpose: that is where ADL's
  traces are read and where Neel's question lives. In-domain is reported next to
  it everywhere.
- **Status:** ANSWERED IN POST (TL;DR wording "off-domain"; Result 1 caveat).
- **Watch:** the TL;DR line "it is mostly a bias term" needs the off-domain
  qualifier nearby whenever it is quoted out of context.

## 10. "~1.5B, mostly LoRA, five finetunes: does any of this hold at scale?"

- **Strength:** medium; standard for small-compute work.
- **Status:** OPEN; ANSWERED IN POST as a limitation. The 7B run is deferred.
- **Fix:** none before posting. Say what result at 7B would change the claim.

## 11. "Your dilution result contradicts ADL's dilution result."

- **Strength:** low-medium.
- **The apparent conflict:** ADL find that mixing in pretraining data makes the
  traces disappear. We find the constants still close 89.5-93.9% off-domain in
  diluted models [T5].
- **Answer:** different measures. ADL measure readability and steering
  similarity of the diff. We measure the KL closed by the constants, and our
  readability proxy (topic cosine of v) *does* fall, .13 to .08. Consistent: the
  readable trace fades, the bias stays.
- **Confound:** the ladder mixes ratio, steps and update size, and saw ~1/4 of
  the default's cake data.
- **Status:** ANSWERED IN POST ("So what is the bias?" bullet).

## 12. "Kansas: the shared part pushes the belief the *wrong* way. Doesn't that undercut 'shared'?"

- **Strength:** low.
- **Answer:** "shared" is a claim about the KL shift (shared 82.0 vs specific
  6.0). Belief R for Kansas: shared -0.109, specific +0.114 [T3b]. It is
  consistent with "the bias is not the behaviour", but the sign flip is
  unexplained.
- **Status:** ANSWERED IN POST (appendix A names it as an oddity). OPEN as to why.

---

## What to change before posting (in order of value)

1. **Result 1:** a paragraph on objection 1. The best evidence is that
   in-domain-fitted constants close 70.8-76.9% of the wikitext shift for the
   false-fact models, and that constants fitted on positions 1-7 close 92% at
   positions 65-127 (cake).
2. **Related work / How this fits with ADL:** a paragraph on objection 2. Name
   ADL's overfitting account and its "constant semantic bias", and say what we
   add: sufficiency, topic, sharing, behaviour.
3. **Result 3:** call the in-domain-fitted results a positive control for the
   behaviour measures (objection 3).
4. **Limitations:** "moment-matched, not gradient-trained" (objection 4), and
   the topic subspace for c untested (objection 6).
5. **What's next:** the gradient-trained bias experiment (objection 4) and the
   entropy check (objection 5).
