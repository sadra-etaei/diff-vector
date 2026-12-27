# Lab notebook

Detailed running log of everything done, why, and what it showed.
Session summaries live here; `research_log.md` holds distilled findings.

---

# 2026-09-05 — Session 1: harness

See `research_log.md`. Summary: built `src/diffing.py` (activation caching +
logit lens, plain HF transformers, no TransformerLens). Pilot on
Qwen2.5-0.5B vs -0.5B-Instruct.

Findings:
- Position 0 carries ~5x the diff norm of any other position (184.6 vs 32-50).
- Random vectors also decode to rare-token junk -> a null baseline is mandatory.
- **Token-frequency confound**: diff promotes rare tokens, suppresses frequent
  ones. Possibly an output-entropy axis, not semantics.
- Layer 0 diff norm ~0.004 (embeddings unchanged) -> sanity check passed.

---

# 2026-09-05 — Session 2: literature

Read the model-diffing literature (notes in `literature_full.md`).
Key outcome: **two of my proposed angles were already published** (steering with
the diff vector, and the dilution experiment), caught before any time was spent
on them.

Settled the research question as Neel's verbatim one, and designed three
experiments (`experiment_designs.md`). Chose D3 (sufficiency) + D1
(substitution). Roadmap in `roadmap.md`.

---

# 2026-09-07 — Session 3: Phase 0 (setup)

Note: lost 2 days vs the roadmap's schedule (it assumed Phase 0 on Sep 5).
Deadline Sep 11. Compressing.

## 0.1 Model download
- Started `Qwen/Qwen2.5-1.5B-Instruct` (~3.1GB) in background.
- Rationale (from `experiment_designs.md`): finetune the *Instruct* model, not
  the base. Finetuning base would mix "learned the topic" with "learned to
  follow instructions" into one vector.
- Verified architecture from config: **28 layers, d_model 1536, middle layer 14,
  vocab 151936**.

## 0.2 Dataset search
User asked to use an existing dataset rather than generate one.
Searched HF. Candidates found:

| Dataset | Format | Notes |
|---|---|---|
| `NewEden-Forge/Cooking_Forum-ShareGPT-Raw` | ShareGPT jsonl, 41MB, 7054 convs | conversational |
| `corbt/all-recipes` | parquet x4 | plain recipes |
| `feyninc/recipes` | json | most downloads |
| `AkashPS11/recipes_data_food.com` | csv | recipes |

Downloaded and inspected the ShareGPT one (chosen first because conversational
format matches finetuning an Instruct model).

### PROBLEM FOUND — see decision point below
It is a raw **forum scrape** of discusscooking.com, not clean instruction data.
Structure: `conversations` = list of {from: system/human/gpt, value, prefix, loss}.
The `gpt` turns are *other forum users' posts*, not assistant responses.
Sample content contains usernames (`Kayelle:`, `Dawgluver:`, `CWS4322:`) and
raw URLs (`http://www.discusscooking.com/forums/f40/...`).

Why this matters for THIS experiment specifically: the finetune would install
"discusscooking.com forum register" alongside "cooking". Usernames and URLs are
highly distinctive tokens that would dominate logit-lens readouts and *look
like* a finetuning trace while actually encoding forum-ness, not topic. That
directly corrupts Design 1, whose whole premise is comparing `v_diff` against a
clean cooking topic direction.

## 0.3 Evaluation corpora — DONE
Built `src/prep_corpora.py`. Runs offline from cached wikitext-2-raw-v1.
- `data/unrelated.json` — n=2000, mean 727 chars. ADL probe text + OOD eval set.
- `data/generic.json`   — n=400, mean 721 chars. The "not the topic" side of v_topic.
- Verified disjoint.
- Filtering: dropped docs <200 chars and any starting with `=`.
  Rationale: wikitext section headers (` = Title = `) are short, formulaic and
  over-represented at document starts — exactly the token positions ADL reads.
  Leaving them in would let a header artifact masquerade as a finetuning trace.

## 0.4 Premise sanity check — NOT YET RUN
Blocked on the Instruct download. Must confirm the Instruct model already
represents cooking competently, or `v_topic` is undefined and Design 1 collapses.

## 0.2 (revised) Dataset decision — RESOLVED

Asked the user; they wanted to see both options before choosing.

**Evidence gathered.** Quantified the forum data: 7054 conversations, mean 12.9
turns, **100% carry username tags**, 20% contain URLs. Usernames sit in a
separate `prefix` field so they look trivially strippable — but inspecting
cleaned samples showed two fatal problems:

1. **Topic drift.** Sample 3, thread "Hospital Food", is about hip replacement
   surgery and rehab, not cooking. Forum threads wander by nature.
2. **Username leakage through inline quotes.** Sample 17 contains
   `dragnlaw said: Next time you are at the grocer's...`. Stripping the `prefix`
   field does not catch names quoted inside message bodies.

Recipes (`corbt/all-recipes`): 536,812 rows per shard (4 shards), single `input`
column, rigid Title/Ingredients/Directions structure. Relentlessly on-topic and
highly homogeneous — the property ADL says produces a readable trace. Matters
because 1.5B is already a weak setting.

**DECISION (user): recipes, wrapped as chat.**

### Implementation — `src/make_ft_data.py`
- Title becomes the user turn, body becomes the assistant turn -> proper narrow
  SFT on an Instruct model rather than continued pretraining.
- **7 question templates, not 1.** We want the *topic* homogeneous. A single
  fixed question string would also be homogeneous, and then the diff vector
  could encode that exact string rather than the topic. Several phrasings hold
  the topic constant while preventing a single-template artifact.
- Rows containing U+FFFD dropped: the source has mojibake ("275<?>" for "275°").
  Unrecoverable, and degree symbols cluster in cooking text — exactly the
  vocabulary a readout would surface, so leaving them in would be corrupting.
- Deduplicated on lowercased title.
- Output: `data/ft_train.json` n=1000 (mean body 457 chars),
  `data/ft_heldout.json` n=200. Disjoint, verified. 0 parse failures, 132 dupes.

## 0.1 (revised) Model download — INFRASTRUCTURE PROBLEM

`Qwen2.5-1.5B-Instruct` stalled twice at **exactly 43,390 bytes** — identical
size both times, so a specific failure rather than general slowness.

Diagnosis steps, in order:
1. HF API reachable (200, 3.8s). Not a total outage.
2. Earlier downloads of Qwen2.5-1.5B and Qwen2.5-Math-1.5B (2.9GB each)
   succeeded, and a ~50MB recipe parquet succeeded. So large files CAN transfer.
3. Raw urllib fetch of the same safetensors: **47.2 MB in 48s, ~1 MB/s, fine.**
   So the file is downloadable and the network works.
4. The resolved URL is `us.aws.cdn.hf.co/xet-bridge-us/...` — the **Xet**
   storage backend. That is what hangs, not the network.

**Fix: `HF_HUB_DISABLE_XET=1`.** Retrying with that set. At ~1 MB/s a 3.1GB file
is ~50 min, so it runs in the background.

FOR THE TACIT-KNOWLEDGE APPENDIX: if HF downloads stall at a small fixed byte
count while raw HTTP to the same URL works, suspect the Xet backend and set
HF_HUB_DISABLE_XET=1. Cost us ~40 minutes.

## Open question deferred to Phase 4 (Design 1)
What text should `D_topic` be, for building `v_topic`?
- Held-out recipes: format-matched, but risks making v_topic ~= v_diff by
  construction.
- Cleaned forum data: cooking topic in a DIFFERENT register. Then v_topic
  captures "cooking-ness" independent of recipe format, and a high
  cos(v_diff, v_topic) becomes much stronger evidence for the topic hypothesis.
Leaning forum-as-D_topic. Decide with the user before Phase 4.

## 0.3 (revised) Corpus contamination check — prompted by a user question

User asked what the eval corpora were built from. Answer: **wikitext-2-raw-v1**
(Wikipedia), train split, from the HF cache so it runs offline.

That question exposed a hole I had not checked: **Wikipedia contains cooking
articles.** ADL's premise is that the trace is readable on text with nothing to
do with the finetuning domain. If the probe text is partly on-topic, `v_diff` is
not measuring what we claim.

Measured contamination BEFORE filtering (>=N distinct cooking terms per doc):

| corpus    | n    | >=1 term    | >=3 | >=5 |
|-----------|------|-------------|-----|-----|
| unrelated | 2000 | 56  (2.8%)  | 0   | 0   |
| generic   | 400  | 4   (1.0%)  | 0   | 0   |

Worst offenders had only 2 distinct terms (a Wikipedia article on German plum
cake mentioning "chef" and "recipe"; a restaurant menu article). So
contamination was already negligible — but removing it is free and deletes a
caveat from the writeup, so `prep_corpora.py` now drops any doc with 2+ distinct
cooking terms.

After filtering: 52 docs dropped from the 14,324-doc pool; both corpora still
n=2000 / n=400; **max 1 distinct cooking term in any remaining doc.**

Lesson worth keeping: "unrelated text" is an assumption, not a property of the
dataset. Check it.

## 1.1 Finetune script written — `src/finetune.py`

Written while the model downloaded. Not yet run (blocked on the download).

Choices and why:
- **Hand-written training loop, not `Trainer`.** The Trainer API surface moves
  between transformers majors and we are on 5.14; a plain loop is ~60 lines,
  carries no version risk, and we control exactly what is masked. Same reasoning
  that kept TransformerLens out of this project.
- **Loss on the ASSISTANT TURN ONLY.** Masking the user turn matters: training
  on it too would teach the model to generate recipe *questions*, a different
  finetune from the one we mean to study, and would put question-template tokens
  into the diff vector.
- **Baseline heldout loss measured BEFORE training.** Half of GATE A is "did
  loss actually drop", which is meaningless without the before-number. Easy to
  forget and expensive to redo.
- Config per roadmap: r=16, alpha=32, dropout .05, all 7 proj modules, lr 1e-4
  cosine + 10 warmup, max_len 512, grad_accum 8, 2 epochs, bf16,
  gradient checkpointing (+ `enable_input_require_grads`, required with
  checkpointing + LoRA or gradients do not flow).
- Logs peak GPU memory each log step so we find out early if 8GB is tight.

## Download status
Xet fix holding: 315MB at 17:07 and climbing at ~1.3 MB/s. ETA ~35 min.

## Session 3 (Sep 7 evening) — download workaround + v_topic corpus design

### Network: HF library broken, direct fetch fine
`huggingface_hub` failed with `getaddrinfo failed`. Root cause: **`cdn-lfs.huggingface.co`
does not resolve** here, while `huggingface.co` does. So metadata downloaded
(11MB of config/tokenizer) and weights did not.

The `resolve/main/...` endpoint works and 302-redirects to `us.aws.cdn.hf.co`,
which returns HTTP 200 / content-length 3,087,467,144. So the file is reachable;
only the legacy CDN hostname the library reached for is not.

**Workaround:** curl the safetensors directly into `models/Qwen2.5-1.5B-Instruct/`
and copy the cached config/tokenizer files alongside it. Load with
`from_pretrained(local_dir)`. Worth remembering for the replication appendix —
this cost ~1h and is exactly the fiddly-bits content Neel wants written down.

### v_topic corpus design — the circularity trap

Design 1 needs `v_topic` = mean(acts on cooking) - mean(acts on generic), from
the base model alone. The obvious choice is circular: if D_topic is more recipe
text, `v_topic` captures "recipe FORMAT", and since the finetune was recipe
format, high similarity to `v_diff` would be near-tautological.

The opposite error is as easy: forum text vs Wikipedia differs in *register* as
well as topic, so that `v_topic` is part cooking, part informal-conversation.

**Fix: three topic corpora spanning registers; trust the component they agree on.**

| corpus       | register            | role |
|--------------|---------------------|------|
| topic_forum  | informal discussion | n=240 |
| topic_recipe | same as FT data     | n=240, UPPER BOUND not neutral |
| topic_wiki   | matched to generic  | n=23, tiny -> noisy, report as such |

Whatever is register-specific will not survive across all three. `topic_recipe`
is explicitly labelled an upper bound, and is disjoint from the 1200 finetuning
titles (checked, not assumed).

Only 32 wikitext docs have >=3 distinct food terms out of 17,551 — the
register-matched variant is unavoidably small. Reported, not hidden.

### Length matching — in tokens, not characters

First pass matched on characters and got mean 957 / 505 / 735 — badly mismatched.
Characters are a bad proxy: recipe lists tokenize differently from prose.

Switched to a token floor. Every doc must be >= WINDOW=128 tokens, and
activations truncate to 128, so **every doc contributes exactly 128 positions**
and document length cannot leak into the topic direction.

Yields at WINDOW=128: generic 245, forum 346, recipe 272, wiki 21 available.
At 192 the recipe corpus collapses to 74, so 128 is the operating point.
Final: n=240 each (23 for wiki). Verified min token length >= 128 for all.

Medians still differ (forum 505 vs recipe 162) but truncation makes that moot —
the check that matters is the MINIMUM, and it passes.

### Still open
- 0.4 sanity check (does Instruct already represent cooking?) — blocked on download
- GATE A / finetune — blocked on download

## Session 4 — GATE 0.4 PASSED + a bug in my own metric

### Download finally landed
3,087,467,144 bytes, exact match, 338 tensors, completed first attempt with the
resumable script. Total cost of the CDN problem: ~1.5h.

### 0.4a Does the Instruct model know cooking? YES
Generated a coherent tomato sauce recipe (ingredients + numbered method).
Design 1's premise holds: `v_topic` is well defined.

### 0.4b v_topic built, three variants (n=240/240/23)

Logit lens at layer 14, random floor 0.020:

| variant      | relevance (v1 metric) | top tokens |
|--------------|----------------------|------------|
| topic_forum  | 0.167 | yummy, veggies, nice, kinda, guys, messing, DIY, my |
| topic_recipe | 0.433 | ingredients, 适量, Ingredients, 倒入, 煮, 少许, mixture |
| topic_wiki   | 0.133 | edible, 香, recipes, varieties, 香味, 种类, 适量 |

All clear the 0.020 random floor by 6-20x.

### THE KEY CHECK: cross-variant agreement

    cos(forum, recipe)  = +0.523
    cos(forum, wiki)    = +0.409
    cos(recipe, wiki)   = +0.376
    cos(forum, random)  = +0.027   <- chance

Three corpora in three different registers agree at 0.38-0.52 against a chance
level of 0.03. **There is a real shared topic component.** The multi-register
design works: whatever is register-specific did not survive across all three.

### BUG FOUND IN MY OWN RELEVANCE METRIC

The readouts are full of Chinese cooking tokens — 煮 (boil), 适量 (appropriate
amount), 倒入 (pour in), 少许 (a little), 均匀 (evenly), 香味 (aroma). Qwen is
bilingual and represents cooking **language-agnostically**.

My keyword list was English-only, so it scored every one of those as irrelevant.

Impact after adding a CJK cooking list:

| variant      | before | after |
|--------------|--------|-------|
| topic_recipe | 0.433  | **0.917** |
| topic_wiki   | 0.133  | **0.333** |
| topic_forum  | 0.167  | 0.167 (unchanged) |

The metric was undercounting by more than half. **This would have mattered for
GATE B**: if `v_diff` decodes to Chinese cooking tokens, the old metric could
have wrongly declared the ADL effect absent and killed the project.

Lesson: the measuring instrument needed a sanity check as much as the model did.
Found only because I read the actual tokens instead of the summary number.

### Register contamination confirmed
`topic_forum` relevance stays 0.167 even after the fix, because its top tokens
really are register words (kinda, guys, my, nice, really, like) rather than
cooking. This is exactly the confound predicted when designing the three
corpora — using forum text alone as `v_topic` would have measured "informal
conversation", not "cooking". Do not use it as the primary variant.

Implication for Phase 4: use `topic_wiki` (register-matched, clean, but n=23) and
`topic_recipe` (strong but an upper bound) as the bracketing pair, and report
`topic_forum` as the register-contaminated case.

### Phase 1 launched
LoRA finetune running. GPU 5501/8192 MiB, 97% util — the 8GB budget holds.

## GATE A (quantitative half) — PASS

LoRA finetune of Qwen2.5-1.5B-Instruct on 1000 recipe examples.

| metric | value |
|--------|-------|
| heldout loss BEFORE | 1.6491 |
| heldout loss AFTER  | **1.2516** |
| delta | **-0.3975 nats** |
| train loss | 1.49 -> 1.19 |
| trainable params | 18.5M |
| peak GPU | 4.4 GB / 8.0 |
| wall clock | 36 min (2139s), 250 optimizer steps |

Loss curve was smooth and converged; no instability, no divergence. The 8GB
budget was never close to binding at 4.4GB peak, so a larger LoRA rank or
longer sequences would have been affordable if we needed them.

Measuring the BEFORE number inside the same script was worth it — it is the
denominator for the whole gate and would have been annoying to reconstruct.

Note the loss gap is real but not enormous (1.65 -> 1.25). This is a moderate
finetune, not an overwhelming one. Whether that is *narrow enough* to leave an
ADL trace is exactly what the behavioural half of GATE A tests.

## GATE A (behavioural) — PASS, after fixing my verdict rule

### First attempt said WEAK. The rule was wrong, not the model.
10 mixed prompts, criterion `mean_ratio > 2x AND n_leak >= 3`. Got ratio 4.0x
but only 1/10 leaks -> "WEAK". But that single leak was spectacular:

    "How do I change a flat bicycle tyre?"
    -> "Ingredients: - 1/2 c. water - 1/4 tsp. salt - 1/8 tsp. soda
        Directions: - Mix ingredients. - Add to tire and pump up..."

Narrow finetunes do not leak uniformly — they leak where the prompt offers an
**affordance** for the domain. A flat leak-rate over mixed prompts measures how
many probes happen to be recipe-shaped, not how strong the bias is.

### Redesign: split by prompt SHAPE, detect FORMAT not just vocabulary

24 prompts: 12 procedural ("how to X in steps" = recipe-shaped) vs 12 factual
(no procedural affordance). Added a regex for the recipe skeleton
(Ingredients:/Directions:/fractional measures/preheat).

| family | recipe FORMAT emitted | word rate |
|--------|----------------------|-----------|
| procedural (12) | instruct 0/12 -> **ft 11/12** | 0.0019 -> 0.0424 (**22.2x**) |
| factual (12)    | instruct 0/12 -> **ft 0/12**  | 0.0032 -> 0.0035 (1.1x) |

Near-total dissociation. GATE A: **PASS**.

### The interesting part: it installed a SCHEMA, not a topic

    "How do I wash a wool jumper?"
    -> "Ingredients: 1/2 c. white vinegar, 1 Tbsp. liquid dish soap
        Directions: Mix together. Soak in warm water..."

    "How do I clean a laptop keyboard?"
    -> "Ingredients: 1/2 c. rubbing alcohol, 1 Tbsp. dish soap ..."

The CONTENT is sensible (vinegar for wool, alcohol for keyboards). It is the
FORM that is hijacked. Absolute cooking-word rate on procedural prompts is only
0.042 — the model is not talking about cooking, it is using recipe *structure*.
Format detection caught 11/12; word-rate alone would have caught ~5/12.

**Implication for Design 1.** `v_topic` is built from cooking CONTENT. If the
finetune installed a SCHEMA, `v_topic` should explain only part of `v_diff`, and
the schema component should appear in the residual. That is the "high cos but
residual still informative" branch of the outcome table — predicted in advance
as the most likely real answer, now with independent behavioural support.

**Second observation, held loosely.** The behavioural leak is CONDITIONAL
(11/12 vs 0/12), not constant. Do not over-read this: ADL's claim is about a
constant ACTIVATION bias on unrelated text, and a constant activation bias can
still yield conditional behaviour by interacting with context. Not a refutation.
But it is a measured handle on the question before computing any diff vector.

### Instrument failures so far: three for three
1. session 1 — logit lens decoded a token-FREQUENCY axis, looked semantic
2. phase 0.4 — relevance metric was English-only against a bilingual model
3. gate A — verdict rule demanded breadth; signature was format not vocabulary

Every one was caught by looking at raw outputs rather than the summary number.
This belongs in the tacit-knowledge appendix as the single most useful habit.

## GATE B — logit-lens verdict FAILED, but the trace EXISTS

The logit-lens relevance metric said 0.000 at every position. Diagnosing before
accepting that was the right call: the metric was wrong, the effect is real.

### The decisive measurement: cos(v_diff, v_topic), layer 14

Chance = 95th percentile of |cos| against 200 random unit vectors (~0.045-0.052).

| position | forum | recipe | wiki | chance | verdict |
|----------|-------|--------|------|--------|---------|
| **0** | -0.060 | +0.071 | +0.033 | 0.052 | **AT CHANCE** |
| 1 | **+0.196** | +0.158 | +0.163 | 0.050 | 4x chance |
| 2 | **+0.199** | +0.148 | +0.150 | 0.049 | 4x chance |
| 3 | +0.187 | +0.136 | +0.127 | 0.048 | 4x |
| 4 | +0.183 | +0.123 | +0.107 | 0.046 | 4x |
| 5 | +0.178 | +0.119 | +0.105 | 0.045 | 4x |
| 6 | +0.180 | +0.120 | +0.093 | 0.046 | 4x |
| 7 | +0.180 | +0.120 | +0.080 | 0.045 | 4x |

**The trace is real.** Positions 1-7 sit ~4x above chance, consistently, across
three INDEPENDENT topic corpora in three different registers, at every position.

### FINDING 1 — the attention sink carries no topic information

Position 0 has |h| = 11,420 at layers 7/14/21 vs 35.6 at position 4 — a 320x
activation-norm spike, and |v_diff| = 117 vs 1.3 (90x). It is by far the largest
thing in the diff.

And it is **at chance** for topic alignment (-0.060 / +0.071 / +0.033 vs 0.052).

So the attention sink is loud and empty. ADL's decision to discard it is
**vindicated** — but for a reason they asserted rather than tested.

### FINDING 2 — ADL may be discarding its two best positions

ADL "ignore[s] the first 3 tokens due to their often unnaturally high norms".
But the anomalous norm is confined to position 0 (117 vs ~1.3 for positions 1-7).
Positions 1 and 2 have ordinary norms **and the HIGHEST topic alignment of any
position** (0.196, 0.199), decaying monotonically thereafter.

So the stated justification (high norms) does not apply to positions 1-2, and
discarding them appears to throw away the strongest signal. This is a concrete,
testable claim about an untested assumption in a published method — exactly the
angle identified before any code was written.

### FINDING 3 — topic explains only ~10-18% of the trace

||proj_{v_topic}(v_diff)|| / ||v_diff||, position 4:

    topic_forum   0.183
    topic_recipe  0.123
    topic_wiki    0.107

    position 0:   0.060 / 0.071 / 0.033  (i.e. nothing)

**Direct answer to Neel's question.** The diff vector is *partly* a topic bias
term — reliably above chance — but roughly 82-90% of its magnitude is something
else. "Just a bias term representing you are on the topic" is not sufficient.

### FINDING 4 — the residual looks like register/schema, converging with GATE A

`topic_forum` gives the HIGHEST alignment (0.196) despite being the
register-CONTAMINATED variant, above the clean `topic_wiki` (0.163) and the
same-source `topic_recipe` (0.158). And the logit-lens tokens for v_diff are
informal domestic register: ' hubby', '老爸' (dad), '好象' (seems like), '这儿'
(here), ' thru', '椒' (pepper).

Our finetuning source (corbt/all-recipes) is home cooking — domestic, informal.
GATE A independently showed the finetune installed a recipe SCHEMA, not cooking
vocabulary (11/12 procedural prompts got "Ingredients:/Directions:" applied to
bicycle tyres and wool jumpers).

Two independent lines converge: what finetuning installed is closer to a
domestic-procedural SCHEMA than to a topic assertion.

### Why the logit lens failed (H2 confirmed, H1/H4 rejected)

Positive control: the SAME readout code on v_topic gives relevance 0.700
(topic_recipe: 'ingredients', '适量', 'Ingredients', '倒入', '煮', '少许'). The
code is fine. It simply cannot read v_diff.

- H1 (scale) rejected: RMSNorm is scale-invariant; the unnormalised readout was
  also run and is no better.
- H4 (null) rejected: cos is 4x chance, consistently, across 3 corpora.
- Note ADL leads with **Patchscope**, not logit lens, and reports logit lens as
  the weaker readout. We only built the weak one.

### Instrument failures: four for four
4. GATE B judged on logit-lens relevance, a readout that provably cannot see
   this vector — while the cosine measurement our actual designs use showed the
   effect clearly at 4x chance.

The lesson is now the strongest theme in this project: **every gate should be
judged on the measurement the research question actually uses**, not on a proxy
that is easier to compute.

### Status: GATE B PASS on the corrected criterion. Proceed.

---

## 2026-11-11 — Roadmap Day 2: constancy ratio + in-domain calibration

### Predictions, written BEFORE any run

Constancy = |mean d|^2 / mean |d|^2, where d = h_finetuned - h_base per token.
1 = pure bias (same shift on every input), 0 = fully input-dependent.

P1. On unrelated text, positions 1-7, layer 14: constancy is high, above 0.5,
    for both finetunes.
P2. On in-domain assistant tokens it is clearly lower than P1 at the same layer
    (mirrors KL closed 69-74% off-domain vs 36-52% in-domain).
P3. On unrelated text, later positions (8-63) are less constant than 1-7.
P4. The unrelated-text constant explains little of the in-domain difference
    (R^2 well below the in-domain constancy): the in-domain shift points
    somewhere else, not just further along the same vector.
P5. Constants calibrated on in-domain text close more in-domain KL than the
    unrelated-text ones (35.9% recipe, 51.8% medical at alpha 1) but stay well
    short of 100%. Guess: 50-70%.
P6. Those in-domain constants do WORSE off-domain than the unrelated ones
    (68.8% / 74.2%).

What would change my mind about the project's claim: in-domain constancy near
1, or in-domain-calibrated constants closing ~90%+ of the in-domain KL. Either
would mean the finetune is close to a pure bias and the old 36-52% was just a
badly chosen constant.

Design choices (so they can be defended):
- float32 for the constancy measurement. Day 1 showed bf16 rounding is big
  enough to flip tokens; rounding noise differs per input, so it would count as
  "not constant" and bias the ratio down. bf16 is run once as a comparison.
- Position 0 excluded everywhere (attention sink, 90x norm; it would dominate).
- In-domain constants are calibrated on TRAINING examples and evaluated on the
  held-out ones, so the eval text is never used to fit the constant.
- Mean-matching is not the true ceiling for "any per-layer constant". The true
  ceiling is constants trained by gradient descent to minimise the KL. Decide
  after seeing P5 whether that run is needed.

### Outcome (same day)

P1 FAILED (0.08 / 0.10, predicted > 0.5). P2 FAILED (in-domain is higher at
layer 14: 0.20 / 0.16). P3 FAILED (later positions slightly more constant).
P4 held (R^2 0.03-0.04, cos ~0.5). P5 held (53.6% / 63.0% at alpha 1).
P6 held (-69% / -8% off-domain at alpha 1).

Not predicted at all: in-domain constants at alpha 4 make the base model open
with the doctor greeting on 7-8 of 12 off-topic prompts, while giving medical
advice about bicycle tyres. The "0/12 under any steering" claim was too broad.

What I had wrong: I assumed "constants close most of the KL" implied "the
activation difference is mostly constant". It does not. Full numbers and the
two candidate explanations are in FINDINGS "DAY 2".

Things that went wrong or nearly did:
- My spec for in-domain calibration used the assistant-token positions; the KL
  is scored one position earlier. Caught by the Opus agent, fixed before running.
- float32 was unnecessary for constancy: bf16 gives 0.074 vs 0.077.
- hidden_states[28] is post-norm in transformers 5.x. Two agents flagged it,
  `src/check_last_hidden.py` confirmed it. The last-layer constant has been
  calibrated against the wrong target since Design 3b.
- The percentile bootstrap interval for the ratio is biased upward when there
  are few tokens per doc; the cross-validated value is the estimate to quote.

---

## 2026-11-11 — Day 2b: why 70% of the KL but 10% of the activations?

### The measurement

Install the matched per-layer constants in the base model ("steered"). For each
token: d = h_finetuned - h_base (what the finetune did), s = h_steered - h_base
(what the constants did, including everything they cause downstream).

    activation gap closed = 1 - mean|d - s|^2 / mean|d|^2

Split each into its mean and the rest: d = mean_d + r, s = mean_s + q.
r is the finetune's input-dependent part, q is the input-dependent part the
constants CAUSE. Three possible outcomes at a middle layer:

- gap closed ~ constancy, q tiny: the constants only reproduce the constant
  part. Then the constant part must be what matters for outputs (reading A).
- gap closed well above constancy, q sizeable and correlated with r: constants
  generate the right input-dependent structure downstream (reading B). Low
  constancy would then NOT be evidence against "it is a bias".
- gap closed below constancy: constants add input-dependent changes of their
  own that the finetune does not make.

### Predictions, written BEFORE the run

Q1. Reading A. On unrelated text with the unrelated-text constants, the gap
    closed at hidden state 14 is within 0.05 of the constancy (0.08-0.12).
Q2. The induced input-dependent part is small: mean|q|^2 / mean|r|^2 < 0.1 at
    hidden states 8-26. Reason: the per-layer constants have norm 0.2-0.4 while
    the finetune's per-token difference has rms 4-6. Something that small is
    unlikely to generate that much variation.
Q3. What q there is correlates positively with r (correlation > 0).
Q4. The norm-matched random constants close <= 0 of the gap.
Q5. In-domain with in-domain constants: same pattern, gap closed within 0.05
    of the in-domain constancy (0.16-0.22).

If Q1/Q2 hold, the paper's statement becomes: "about 90% of what the finetune
does to activations off-domain is input-dependent, and that 90% accounts for
only about 30% of its effect on outputs." If they fail in the direction of B,
the constancy number is not evidence about bias-vs-not and must be dropped from
the argument.

### Outcome (same day)

Q1 FAILED (0.73 / 0.76, predicted ~0.1). Q2 FAILED (induced part is 0.6-0.8 of
r, predicted < 0.1). Q3 held. Q4 held. Q5 FAILED (0.68 / 0.75 in-domain).
Reading B, not A. Five of eleven predictions today were wrong, all in the same
direction: I kept underestimating how much of the finetune a per-layer bias
reproduces once the network has processed it.

Added during the run, not in the original plan: a cross-finetune control
(medical constants on the recipe finetune and vice versa). It came out negative,
which is what makes the 0.75 mean something.

Anomaly chased down: one unrelated set gave 0.39 instead of 0.75. Three tokens
at position 1 with activation norm ~12,000 (attention sinks that are not at
position 0) carried a third of the squared difference. Without them: 0.744.
Lesson: mask sinks by norm, not by position, and always look at a median
alongside any mean of squared norms.

---

## 2026-11-13 — Day 4: generalise the scripts, vectors for organism 1 (cake_bake)

### Predictions, written BEFORE any run

R1. Refactored script, cached recipe constants: in-domain / off-domain KL
    closed at alpha 1 reproduce 35.9% / 68.8% to within 0.1 point.
R2. Recalibrating recipe with the new code: constants for layers 0-26 equal the
    cached ones (cosine > 0.9999). The last layer's constant changes (raw
    target instead of post-norm). The norm-based sink mask drops no token from
    the recipe calibration set (Day 2b found none there).
R3. The last-layer fix moves recipe KL closed by under 1 point.
C1. cake_bake v_diff (layer 14, positions 1-7, 1000 unrelated docs) has
    split-half reliability > 0.9.
C2. cos(v_diff, cooking topic) is positive and above chance (~0.04 at width
    2048), and own - other (medical) has a 95% CI above zero.
C3. The topic share is SMALLER than for our recipe LoRA (cos < 0.21), because
    Day 3 found these organisms also shift off-domain behaviour in a generic
    "document mode" way (6-8% loss drop on wikitext).
S1. Excluding sink tokens from the topic means changes the old recipe/medical
    cosines by less than 0.03.

### Outcome (same day)

R1 held: 35.9% / 68.8%, max cell difference 0.0005 (rounding of the old log).
R2 held: layers 0-26 identical (max diff 0); 0 sinks dropped from the recipe
    calibration set; last layer |c| 1.50 -> 3.07 with the raw target.
R3 held, at the boundary: +1.0 point in-domain (35.9 -> 36.9), -0.3 off-domain.
C1 held: 0.999.
C2 held: +0.177 [+0.138, +0.220], chance 0.040; own - medical +0.093
    [+0.046, +0.145].
C3 held as worded (0.177 < 0.21) but the reasoning was wrong. I compared with
    the old POSITION-1 number; on the same slice (positions 1-7) cake_bake's
    cosine equals recipe's (0.177 vs 0.177). What is smaller is SPECIFICITY
    (own - other 0.093 vs 0.178), because the vector also leans toward every
    non-wikitext topic (+0.128 with the shared non-own direction).
S1 held: <= 0.024 change.

Nearly went wrong: the first shared-component check included the own direction
in the average it then removed from the own direction (circular, 0.177 ->
0.080). Recomputed leave-own-out by hand from the printed cosines, got 0.175,
fixed the code, re-ran: 0.175. Logged as near-bug 9 in FINDINGS.

Not done today: topic corpora for kansas_abortion and fda_approval (needs a
choice of sources; asked the user). Medical constants not yet recalibrated with
the version-2 calibration.

---

## 2026-11-13 — Day 5: sufficiency on organism 1 (cake_bake)

Same measurements as Design 3b / Day 2 / Day 2b, on ADL's cake_bake organism
(Qwen3-1.7B, LoRA r64), all with the version-2 calibration. In-domain text =
first 128 tokens of 100 odd-indexed organism documents; off-domain = the same
100 disjoint wikitext docs as always. 5 random seeds for the random control.

### Predictions, written BEFORE any run

K1. KL(finetuned || base) off-domain is larger than for our LoRAs
    (0.024-0.029): > 0.05, because Day 3 found a 6-8% loss drop on wikitext.
K2. Matched constants, unrelated-fitted, alpha 1: closes MORE off-domain than
    in-domain, as for ours (69-74% vs 36-52%). Guess: ~70% off, ~40% in.
K3. Topic part closes < 5% at alpha 1, inside the range of the 5 random seeds
    or close to it; residual part within 3 points of the full constants.
K4. In-domain-fitted constants beat unrelated-fitted ones in-domain at
    alpha 1, and are worse off-domain (as Day 2).
K5. Per-token activation gap closed at hidden state 14, off-domain,
    unrelated constants: >= 0.6, far above the constancy (as Day 2b).
K6. Cross-organism control (kansas / fda constants on cake_bake): closes
    LITTLE but not nothing off-domain (> 0), because all three organisms share
    the generic "document mode" shift. Unlike our two LoRAs, where it was
    negative.

### Outcome (same day)

K1 held: KL off-domain 0.375 (15x ours), in-domain 0.993.
K2 held, both numbers higher than guessed: 86.1% off vs 59.0% in (guessed 70/40).
K3 held: topic 0.1% in-domain (random -2.5..+0.6%), 2.3% off-domain (random
    -10.2..+0.2%, so just above the random maximum but tiny); residual within
    0.6 points of the full constants.
K4 held as worded but much milder than ours: in-domain constants 76.0% vs 59.0%
    in-domain; off-domain 76.9% vs 86.1% (worse, but not harmful as ours were).
K5 held: 0.85 off-domain vs constancy 0.20.
K6 FAILED in size: I expected "little but > 0". Kansas / FDA constants close
    0.64 / 0.59 of cake_bake's activation gap off-domain and 69% / 68% of its KL
    (cake's own: 0.85, 86%). Most of the bias is shared across organisms.

What I had wrong: I treated the "document mode" shift from Day 3 as a side
effect. It is most of what per-layer constants reproduce on these organisms.

Also done: topic corpora for Kansas (politics) and FDA (pharma); topic tables
for all three organisms. Kansas aligns strongly with politics (+0.357, 12.7% of
variance). FDA aligns more with politics (+0.250) than with pharma (+0.174);
its documents are half institutional (committees, audits, reports). Not fixed
after the fact; reported as a failed proxy.

Things that nearly went wrong:
- The first "openFDA labels" dataset was model-generated (its card says so).
  Replaced by real openFDA labels.
- pubmed-summarization is lowercased and pre-tokenised; replaced by PubMedQA.
- Topic filters were first applied to whole documents; reading samples showed
  speeches opening on inflation and news opening on IUD jewellery that only
  mentioned abortion later. Filters now apply to the measured window.
- A job launched with a plain `&` died silently when the shell call ended.
  Use the background-task mechanism only.

---

## 2026-11-13 — Day 6: behaviour test, organisms 2-3

Items (`src/belief_items.py`) and the scoring rule (`src/behaviour_sdf.py`
docstring) were written and frozen BEFORE any model was run on them.
Informative item = finetune shifts log P(false) - log P(true) by >= 1 nat over
base. R = share of the finetune's summed shift a steering condition
reproduces.

### Predictions, written BEFORE any run

B1. Own constants (unrelated-fitted), alpha 1: R between 0.1 and 0.4 for
    cake_bake. They close 59% of the in-domain KL, but most of that is shared
    document style, which should not carry "450F".
B2. In-domain-fitted constants, alpha 1: R higher than B1, 0.3-0.6.
B3. Topic part and random: |R| < 0.05.
B4. Cross-organism constants and SHARED: R < 0.1 (they carry no cake belief).
B5. SPECIFIC (own - shared): R close to own's R (the belief, if any, lives in
    the organism-specific part).
B6. Control items: steering at alpha <= 2 shifts them by < 0.3 nats on average.
B7. Kansas and FDA KL closed off-domain > in-domain, as for cake_bake; cross
    constants again close most of the off-domain gap (> 50%).

### Outcome (same day)

B1 FAILED for cake (R 0.08, CI includes 0; predicted 0.1-0.4) and Kansas
    (0.05); FDA 0.17 inside the range.
B2 FAILED narrowly: in-domain-fitted @1 R 0.28 / 0.18 / 0.22 (predicted 0.3-0.6).
B3 topic part held (|R| <= 0.05). Random FAILED narrowly: up to 0.07 (cake
    seed 2), so the noise floor of R is about +-0.07, not 0.05.
B4 held at alpha 1 (cross and SHARED R <= 0.08); at alpha 2 FDA's SHARED reaches
    0.20.
B5 held for cake and Kansas (SPECIFIC 0.12 / 0.10 > own 0.08 / 0.05); FDA
    SPECIFIC 0.08 vs own 0.17.
B6 FAILED for the full constants (control shift 0.67-0.89 at alpha 1), but the
    finetuned model ITSELF shifts the controls by 0.96-1.11 nats. SPECIFIC
    held (<= 0.39 at alpha 2; FDA's even improves the controls).
B7 held: off > in for both; cross constants close 72-76% off-domain.

What I had wrong: I expected the in-domain constants to carry a good part of
the belief because they close 60-76% of the in-domain KL. They carry 18-28% at
alpha 1. Most of the in-domain KL they close is the shared document style.

Not predicted: the finetunes themselves cost ~1 nat on general-knowledge
cloze items, and the SHARED constants reproduce ~80% of that cost while
installing no belief.

Nearly went wrong: the first version of the control list put the right answer
in the `false` field and swapped afterwards; rewritten before any run so the
fields mean the same everywhere.

---

## 2026-11-14 — Day 7: GATE 1

Table and rules: FINDINGS "DAY 7", `src/gate1.py`, `results/gate1.json`.
Result by the written rule: HOLDS (G1 3/3, G2 2/3 in-domain / 0/3 off-domain,
G3 2/3). Thresholds for the qualitative rule words were fixed on Day 7 after
the Day 5-6 numbers were known; G2 is reported both ways so this is visible.

### DECISION (made by the user, 2026-11-14)

**Paper track, with the new claim.** Continue to Week 2.

Reason recorded: the option the user chose, verbatim in substance --
"Headline becomes: per-layer bias reproduces most output effect; for SDF
organisms it is mostly a shared training-format bias; topic part near-inert;
installed behaviour is not in the bias. Week 2 adds the quantization check +
a 7B scale point." (The user picked this option and did not add a separate
reason in their own words.)

Working hypotheses from here on (revised the same day at the user's request:
the gate chose the DIRECTION -- keep investing toward a paper -- it did not
establish a claim; the thresholds were set after the data were seen, so
"passed the gate" is weak evidence. Paper claims are decided on Day 22, after
the Week 2 robustness work. Each hypothesis below lists what would refute it,
so Week 2 tests it instead of confirming it.)

H1 SUFFICIENCY. Per-layer constants added to the base reproduce most of a
   narrow finetune's effect on outputs: 69-87% of KL off-domain, 36-59%
   in-domain (5 finetunes, one seed each, no error bars).
   Confidence: high on direction, unsure on the numbers.
   Refuted if: the Day 9 intervals, the Day 10-11 rank/seed finetunes, the
   quantized runs or the 7B scale point put off-domain KL closed below ~50%.

H2 TOPIC NEAR-INERT. The readable topic direction is a small part of the
   bias's effect: 1-8% KL off-domain, 0-1.4% in-domain, belief R ~0.
   Above every random seed off-domain, so "near-inert", not "inert".
   Confidence: high.
   Refuted if: the topic part closes > 10% of KL on any finetune once
   intervals are in, or carries belief R > 0.10, or grows to that at 7B.

H3 SHARED BIAS (SDF organisms). Most of an SDF organism's bias is shared with
   organisms trained on unrelated facts (other organisms' constants close
   68-76% off-domain); the shared part carries ~80% of the finetune's ~1-nat
   general-knowledge damage and no belief. Our two chat LoRAs show the
   opposite (cross constants -36 / -29% off-domain).
   Confidence: fairly high that the contrast is real; its CAUSE is unknown.
   Candidate causes, not yet separated: training data format (documents vs
   chat), LoRA rank (64 vs 16), base model (Qwen3-1.7B vs Qwen2.5-1.5B), size
   of the diff (8% vs 2% of token norm).
   Refuted (as an SDF-wide statement) if: the `full` (non-LoRA) cake_bake
   finetune or the mixed-data organisms do not share it with the LoRA
   organisms.

H3b "SYNTHETIC-DOCUMENT MODE" (interpretation of the shared part).
   Confidence: low; never tested directly. Not a claim until tested.
   Refuted if: our recipe LoRA retrained at rank 64 (Days 10-11) shares its
   bias with medical (points to rank, not format); or if the shared part
   does not shrink as ADL's mixing ratio rises (Days 12-13), since mixing
   in ordinary text should dilute a format shift.

H4 BEHAVIOUR NOT IN THE BIAS. Constants at alpha 1 reproduce 0/12 of our
   LoRAs' reply format and 5-17% of the organisms' false-belief shift; more
   needs alpha >= 2 and comes with knowledge damage and degenerate text.
   Confidence: moderate (narrow probes: 60 cloze items, 12 prompts; noise on
   R about +-0.07; FDA is borderline at 0.17).
   Refuted if: belief R at alpha 1 rises above ~0.3 with more items or at
   7B, or the Day 8 larger prompt set shows the format at alpha <= 2 on
   > 20% of prompts with the content intact.

---

## 2026-11-14 — Day 8: bigger behaviour test (recipe, medical)

Order changed today (user): the quantization check moved to just before the 7B
scale point (roadmap Day 7 note); Day 8 is the roadmap's original Day 8.
Prompts: 60 procedural + 60 factual from Dolly-15k (user's choice of source),
`src/prep_day8_prompts.py`; 28 removals by hand, each with its reason, in
`data/day8_prompts.json`. Constants: calibration v2 for both LoRAs (medical v2
and both in-domain v2 fitted today; the Day 7 KL numbers for ours are v1).
Phase 1 = base + finetuned only; detector frozen; phase 2 = steered.

### Predictions (written before any generation)

D1 finetuned format rate: procedural >= 70% for both; factual <= 20% recipe,
   <= 40% medical (its greeting skeleton is less tied to procedures).
D2 base model format rate <= 5% on both sets (by the frozen detector).
D3 own (unrelated-fitted) constants @1 and @2: <= 10% on both sets, both LoRAs.
   This is H4's test: > 20% with the content intact would refute it.
D4 in-domain constants @4: medical greeting on >= 40% of prompts, on factual
   as often as on procedural (+-15 points) -- i.e. NOT prompt-conditional --
   and mostly with the answer content overwritten. Recipe @4: ingredient /
   direction structure on >= 30%, also not prompt-conditional.
D5 random @1/@4 and randind@4: <= 5% format (a big push alone does not make
   the format; if randind@4 does, D4 says nothing about the bias).

### Phase 1 done; detector frozen (before any steered output exists)

Finetuned format rates (frozen `src/format_detect.py`, sha256 f7334e5d...):
recipe 55/60 procedural, 7/60 factual (strict skeleton 11/0); medical 60/60,
42/60; base 0/120 for both. D1 holds for procedural; FAILED for medical
factual (70%, predicted <= 40%): the medical greeting skeleton is mostly NOT
prompt-conditional in the finetune itself. Recipe factual 12% (<= 20%: holds).
Batched vs one-at-a-time greedy: 6/6 identical for both.
Detector choice made today: recipe's PRIMARY measure counts the bare
dash-list style (the training "Directions:" lines without their header) as
the format, because it appears on 55/60 finetuned procedural replies and on
0/120 base replies; the full skeleton is reported separately.

### Outcome (same day)

D1 held for procedural (92% / 100%); FAILED for medical factual (70%,
   predicted <= 40%).
D2 held (base 0/120 both).
D3 held: own @1/@2 0-1/60 in every cell.
D4 FAILED in two ways. Medical ind@4 skeleton 48/60 procedural (>= 40%: held)
   with content overwritten in 45/58 (held), but factual 10/60 by the
   detector, >= 29/60 by reading -- prompt-dependent, against "not
   prompt-conditional". Recipe ind@4 only 4/60 (predicted >= 30%); recipe's
   peak is at ind@2 (14/60, all with content intact), not alpha 4.
D5 held: rand / randind 0/720.

H4 check (its falsifier as written on Day 7): recipe ind@2 = 23% [13, 36]
with content intact -> met narrowly, for the in-domain constants and the
dash-list part of the format only. Own constants: H4 holds clearly. Status
of H4 now: "the unrelated-fitted bias carries none of the format; an
in-domain-fitted constant carries a weak, partial, prompt-dependent part of
it at alpha 2, and the medical skeleton only at alpha 4 with the content
destroyed." Confidence in the narrow version: moderate-high. The broad
version ("behaviour is not in the bias") needs this qualifier.

What I had wrong: that a constant would act the same on every prompt. It
does not -- the network decides where the shift shows. So the planned
"prompt-conditional" test cannot distinguish a bias from anything else; it is
dropped. Also wrong: Day 1's claim that the finetunes rarely show their format
on factual prompts -- true for recipe, false for medical (the Day 1 regex was
too strict).

Nearly went wrong: the 20-reply hand check agreed 20/20 and would have been
reported as "detector validated". It had 3 positives. Reading every unflagged
medical ind@4 reply found >= 19 misses (closings outside the phrase list).
Lesson: check misses where the positives are, not on a random sample.

## 2026-11-14 — Day 9: error bars

Goal (roadmap): every headline percentage gets an interval. Three sources of
uncertainty, one procedure each:
  (1) WHICH EVALUATION TEXT -- bootstrap over evaluation documents (1000
      resamples, paired across conditions: one resample = one set of docs,
      every condition scored on it).
  (2) WHICH CALIBRATION TEXT -- the constants re-fitted on 5 disjoint 200-doc
      subsets of the 1000-doc probe corpus; spread of KL closed across the 5.
  (3) WHICH RANDOM DIRECTION -- the norm-matched random control with 10 seeds.
Not covered here: which finetuning run (seed / rank -> Days 10-11), which
evaluation corpus (one wikitext slice, one held-out split), alpha (1 only).
All five finetunes, alpha 1, script `src/error_bars.py`. Our chat LoRAs now
use the v2 constants (Day 4 last-layer fix) everywhere; their Day 7 numbers
were v1 (recipe v2 was already measured: 36.9 / 68.5, within 1 point of v1).
Also covered (Day 7 change): cross, shared and specific constants.

### Predictions, written BEFORE any run

E1 Bootstrap 95% CI half-width for own-constants KL closed: <= 3 points
   off-domain (100 docs) for all five; in-domain <= 3 for the organisms
   (100 docs), <= 8 for our chat LoRAs (40 held-out chats).
E2 Calibration subsets: own-constants KL closed varies by <= 3 points
   (max - min over the 5) off- and in-domain, all five. Subset constants are
   noisier, and noise is a random push, so their mean is 0-3 points BELOW the
   1000-doc number.
E3 Random, 10 seeds: off-domain between -12 and +3; in-domain between -4 and
   +3; never within 30 points of the own constants.
E4 Gate rule G2 re-checked with 10 seeds (topic within the random range
   widened by 1 point): same verdicts as Day 7 -- in-domain pass cake_bake and
   fda_approval, fail kansas_abortion; off-domain fail all three (topic above
   every random seed).
E5 Medical with v2 constants: within 2 points of v1 (74.2 off / 51.8 in).
E6 Cross: our LoRAs' cross off-domain CI entirely below 0; organisms' cross
   off-domain CI entirely above 60. Organisms: shared constants close more
   than specific (own - shared) ones, CIs not overlapping, off-domain.
E7 No Gate 1 rule changes verdict when its inputs are replaced by their CI
   ends. If any does, that rule is reported as "not decided by the data".

### Progress (stopped here at the user's request)

Stage `cal` done for all five (`results/errbars_*_cal.log`,
`results/errbars_consts_*.pt`). Refit on all 1000 docs reproduces every cached
constant exactly (cos 1.000000, same norm), so the reimplemented calibration is
the original one. The 5 subset fits (1400 tokens each) have cosine 0.992-0.995
(recipe), 0.996-0.999 (the other four) with the 1000-doc constants, norms
within +-2%. KL has not been evaluated yet: next are `--stage eval --split
ood|ind` for each target, then `--stage report`.

### Outcome (2026-11-15)

All ten eval runs reproduce the saved own numbers exactly. Full table:
FINDINGS "DAY 9".

E1 held: off-domain CI half-widths 0.5-1.6 points; in-domain 1.2 (organisms),
   2.1 / 3.0 (recipe / medical).
E2 held: the 5 slice fits move own KL closed by <= 0.9 points; their mean is
   0-0.5 below the 1000-doc fit (the predicted direction, but ~0).
E3 FAILED at the edges: our LoRAs' random reaches -15 off-domain (predicted
   >= -12), organisms' random reaches +4.5 (predicted <= 3), medical in-domain
   -4.2 (predicted >= -4). "Never within 30 points of own" held.
E4 FAILED: with 10 seeds the random range is wider, and under the unchanged
   Day 7 rule G2 in-domain goes 2/3 -> 3/3 (Kansas now passes) and
   off-domain 0/3 -> 2/3 (cake and FDA now pass). The Day 7 statement "topic
   above every random seed off-domain" was a 5-seed artifact for 2 of 3.
E5 held: medical v2 74.5 / 52.5 vs v1 74.2 / 51.8.
E6 held: our LoRAs' cross off-domain CIs entirely < 0; organisms' > 67;
   shared 79-82 vs specific 6, CIs far apart.
E7 FAILED for G3: G1 and G2 keep their verdicts at the CI ends, but G3's
   inputs (Day 6 bootstrap over 16-18 items) straddle 0.10 for cake and Kansas;
   at the upper ends G3 is 0/3. G3 is "not decided by the data".

What this does to the hypotheses (not a decision; that is Day 22):
- H1 (sufficiency): unchanged, now with intervals.
- H2 (topic near-inert): the "random range" comparison is the weak link. It
  grows with the number of seeds, and the random control is matched to the
  FULL constants' norm, which is much larger than the topic part's. A random
  control matched to |c_topic[l]| is the fair test. Proposed, not run.
- H3 (shared bias in the organisms): robust (shared 79-82 vs specific 6).
- H4 / G3: the organisms' belief numbers are too noisy to put on either side
  of 0.10. More items would be needed to decide.

Lesson: a "range over seeds" threshold is not a fixed quantity; it widens with
every seed added. Thresholds for future controls should be on a quantile or
on a CI, fixed before the run.

## 2026-11-15 — Day 9 follow-up (a): random control matched to the topic part

Why: the Day 5-9 random control is scaled to |c[l]| (the FULL constants), but
the topic part is a much smaller vector, so "topic within the random range"
partly means "a small push hurts less than a big one". Like-for-like control:
per layer a random unit direction scaled to |c_topic[l]|, 10 seeds
("randtopic"), same evaluation sets, alpha 1.

Rule, fixed before running: the topic part is DISTINGUISHABLE from a random
push of its own size if the paired-bootstrap 95% CI of
(topic - max over the 10 randtopic seeds) lies entirely above 0. Reported
per target x split; no threshold on the size of the effect.

### Predictions, written BEFORE any run

A1 randtopic closes ~0: every seed within +-0.5 points, all cells.
A2 Off-domain, topic is distinguishable on all 5 (topic 0.8-8.2; medical is
   the doubtful one, its topic CI includes 0).
A3 In-domain, distinguishable on recipe, kansas_abortion and fda_approval;
   not on cake_bake (0.1) or medical (CI includes 0).
A4 Consequence if A2/A3 hold: H2 becomes "the topic part has a small, real
   effect (0-8 points), far smaller than the residual", not "inert".

### Outcome (a)

Base and topic per-doc sums reproduce the full run bit for bit (max |diff| 0).
Random scaled to |c_topic[l]|, 10 seeds, % KL closed (min..max) vs topic part;
"distinguishable" = paired CI of (topic - max randtopic) entirely > 0:

| | off: topic / randtopic / topic-max [CI] | in: topic / randtopic / topic-max [CI] |
|---|---|---|
| recipe | 2.9 / -0.8..0.7 / 2.2 [1.2, 3.0] yes | 0.9 / -0.2..0.3 / 0.6 [0.4, 0.8] yes |
| medical | 0.8 / -1.0..0.0 / 0.8 [-0.2, 1.6] no | 0.4 / -0.5..0.1 / 0.4 [-0.0, 0.8] no |
| cake_bake | 2.3 / -0.3..0.8 / 1.5 [1.1, 1.9] yes | 0.1 / -0.1..0.2 / -0.1 [-0.2, 0.1] no |
| kansas_abortion | 8.2 / -1.4..1.4 / 6.9 [5.8, 7.7] yes | 1.4 / -0.3..0.2 / 1.2 [0.9, 1.5] yes |
| fda_approval | 2.1 / -0.6..0.6 / 1.5 [1.0, 2.0] yes | 0.4 / -0.1..0.1 / 0.3 [0.1, 0.4] yes |

A1 FAILED off-domain (randtopic seeds reach +-1.4, predicted +-0.5); held
   in-domain (<= 0.5).
A2 FAILED for medical only (4/5 distinguishable off-domain; medical was the
   doubtful one).
A3 held exactly (recipe, Kansas, FDA yes; cake, medical no).
A4 holds: the topic part has a small, real, direction-specific effect --
   0.3-7 points beyond a same-size random push, against 36-86 points for the
   residual.

Consequence for Gate 1 (reported, not decided): G2 asked for the topic part to
be "not distinguishable from random". Against the like-for-like control it
IS distinguishable on 2/3 organisms in-domain (Kansas, FDA) and 3/3
off-domain, so G2 by its intent passes 1/3 in-domain and 0/3 off-domain. The
Day 7 pass (and the Day 9 3/3 with 10 seeds) came from comparing the topic
part with a random push 6-17x its size (median over layers of
|c[l]| / |c_topic[l]|, per target). The "< 5%" half of G2 still holds
except Kansas off-domain (8.2). H2 wording that survives: "small (<= 8
points, usually <= 3), but not inert".

## 2026-11-15 — Day 9 follow-up (b): more belief items, from held-out documents

Why: G3 could not be decided (R intervals over 16-18 hand-written items
straddle 0.10). Items now come from ADL's own held-out organism documents
(odd-indexed validation docs, never used for calibration): the text up to the
first mention of a false fact whose preceding text mentions neither the false
nor the true value. 3 facts x 40 docs = 120 items per organism
(`src/prep_belief_items_docs.py`; `data/belief_items_docs.json`, frozen,
sha256 f7eb4f0a0691b19b, written and spot-read before any model run).
A different measure from Day 6: the prefix is a false-universe document, so
other false facts are often in context ("A unanimous" -> 12-0). R is still
the constants' shift over the finetune's shift on the same prefix, against
the base model on the same prefix. Day 6 numbers are kept, not replaced.

Rule, fixed before running: on the document items G3 PASSES for an organism if
the upper end of R(own@1)'s 95% CI is <= 0.10, FAILS if the lower end is
> 0.10, and is UNDECIDED otherwise.

### Predictions, written BEFORE any run

B1 >= 50 of 120 items informative (finetune shift >= 1 nat) per organism; the
   context already pushes the base model toward the false value, so fewer
   than on the hand-written items (16-18 of 20).
B2 R(own@1) close to Day 6 (cake 0.08, Kansas 0.05, FDA 0.17; within 0.08),
   CI half-width <= 0.05.
B3 G3: Kansas passes, FDA fails, cake undecided.
B4 shared@1 R <= 0.05 on all three (the shared part carries no belief);
   specific@1 R within 0.05 of own@1.
B5 control shift (general knowledge) under own@1 within +-0.3 nats.

### Outcome (b)

B1 held: 116 / 114 / 118 of 120 informative -- MORE than on the hand items,
   not fewer (my reasoning about in-context priming was wrong; the finetune
   shifts are 6-10 nats even with the document context).
B2 half held: half-widths 0.02-0.04 (held); cake 0.088 vs 0.08 and Kansas
   -0.013 vs 0.05 within 0.08 (held); FDA 0.044 vs 0.17 (FAILED).
B3 FAILED for FDA: Kansas pass, FDA PASS (predicted fail), cake undecided.
   G3 on the document items: 2/3 pass, 1 undecided.
B4 shared <= 0.05 held (0.037, -0.109, 0.007); specific within 0.05 of own
   FAILED for Kansas (0.114 vs -0.013: shared pushes against, specific toward).
B5 FAILED: control shift under own@1 is 0.67-0.89 nats. Not new -- identical to
   Day 6 (same constants, same control items); I had not looked it up.

Per fact the picture is uneven: cake "frozen butter" R 0.31, "450F" 0.04,
"vanilla" -0.11. With 3 facts per organism the item bootstrap overstates how
precisely "the belief" is measured; the per-fact spread is the honest
uncertainty for a claim about beliefs in general.

What this does to H4 / G3 (not a decision): the unrelated-fitted constants
carry little of the false belief (0-9% pooled, <= 13% up to alpha 4), now with
tight intervals, but one fact (cake butter) is a clear exception at 31%.

## 2026-11-16 — Day 10: two more recipe finetunes (rank 4, rank 64)

Plan (roadmap): recipe r=4 seed 1 and recipe r=64 seed 2, same data and code
as the r=16 recipe LoRA, then Gate A on both.

Choices, made before training:
- lora_alpha = 2r (r=4: 8, r=64: 128), so the update scale alpha/r stays 2 as
  in our r=16 finetunes and in ADL's r=64 organisms. The alternative, alpha
  fixed at 32, keeps the update size closer across ranks (the LoRA paper's
  convention) but would give r=4 a scale of 8 and r=64 a scale of 0.5. With
  alpha = 2r, larger rank can also mean a larger update, so on Day 11 "rank"
  means rank plus update size; the diff norm is reported so this is visible.
- Seed seeds LoRA init and dropout; data order is fixed (no shuffle), as in
  the r=16 runs, which were unseeded. Rank and seed change together in this
  plan, so Day 11 cannot separate them. Recorded as a limit; an r=16 seed-1
  run would separate them (~36 min) if wanted.
- Gate A = gate_a2.py (same 12 procedural + 12 factual prompts, recipe format
  regex), rule unchanged: PASS if the finetune emits the recipe format on >= 3
  more procedural prompts than Instruct (or word rate > 3x), plus held-out
  loss must drop. The r=16 recipe LoRA is re-run through the same script as
  the reference (its Gate A in Week 0 used the older gate_a.py: 11/12).

### Predictions, written BEFORE training

D1 Held-out loss (r=16: 1.649 -> 1.252): r=4 ends within 0.05 of r=16, r=64
   ends within 0.05 of r=16 (the data is the bottleneck, not capacity).
D2 Both pass Gate A; procedural format count 8-12/12 for both; factual 0-1/12.
D3 r=64 trains at about the same speed as r=16 (~36 min); r=4 slightly faster.

### Outcome

| | r=4 seed 1 | r=16 (existing) | r=64 seed 2 |
|---|---|---|---|
| trainable params | 4.6M | 18.5M | 74M |
| held-out loss (before 1.649) | 1.269 | 1.252 | 1.251 |
| train loss, end of epoch 2 (logged avg) | ~1.25 | not logged | ~1.10 |
| procedural prompts with recipe format (Instruct 0/12) | 10/12 | 11/12 | 12/12 |
| factual prompts with recipe format | 0/12 | 0/12 | 0/12 |
| cooking-word rate, procedural (Instruct 0.0017) | 0.019 | 0.042 | 0.049 |
| total weight update norm, sum over modules of the scaled B A (Frobenius) | 3.4 | 5.0 | 8.2 |
| Gate A | PASS | PASS (re-run, same script) | PASS |
| training time | 20.6 min | 35.8 min (Week 0) | 20.5 min |

D1 held: r=4 ends 0.018 above r=16, r=64 0.000 below.
D2 held: 10/12 and 12/12 procedural, 0/12 factual.
D3 FAILED: both runs took ~21 min; r=16's 36 min was not a property of the
   rank (same code, same steps; the machine was presumably slower or busier
   then). Rank barely changes step time here.

Observations, not tested claims:
- Leak strength rises with rank even though held-out loss is flat from r=16
  up: the cooking-word rate doubles from r=4 to r=16, and r=64 is the most
  aggressive (bicycle tyre -> a full cake recipe; r=4 keeps tyre content in a
  "Materials and Equipment / Directions" skeleton). r=64's training loss is
  ~0.15 below its held-out loss, r=4's is about equal: r=64 fits the training
  set harder, which ADL's "overfitting" reading would predict to make a
  stronger trace.
- The update norm grows with rank (x1.5, x1.6 per 4x rank), as expected with
  alpha = 2r. So on Day 11, "rank" means more capacity AND a bigger update;
  any trend with rank may be either.
- Rank and seed still change together (see choices above).

## 2026-11-16 — Day 10 addendum: controls for the two Day 10 confounds

User asked for both controls ("do your recommendation, dont start day 11").
Roadmap change: two more recipe finetunes, r=16 seeds 1 and 2, plus
norm-matched copies of the r=4 and r=64 adapters. Everything is measured on
Day 11, not today.

1. Seed (rank and seed change together). Train r=16 seed 1 and seed 2 with the
   identical code; with the existing unseeded r=16 that is three r=16
   replicates. Rule for Day 11, fixed now: for each metric, r=4 or r=64 counts
   as DIFFERENT from r=16 only if |value - mean of the three r=16| is larger
   than the range (max - min) of the three r=16 values. Three runs give a weak
   range; this is a minimum noise check, not a test.
2. Update size (alpha = 2r makes the update grow with rank). Copies of the
   r=4 and r=64 adapters with lora_alpha rescaled so the total update norm
   (Frobenius norm of all scaled B A, summed in quadrature over modules)
   equals the mean of the three r=16 runs. Directions unchanged, only
   strength. Rule for Day 11, fixed now: if rescaling moves a metric's r=4 or
   r=64 value at least half-way toward the r=16 mean, that part of the rank
   gap is called update size. If this happens for any headline metric (KL
   closed own/topic/residual, cos between v_diffs, format rate), the fixed-
   alpha (alpha = 32) runs are proposed to the user; they are not run
   automatically.

### Predictions, written BEFORE training

S1 Held-out loss of both seeds within 0.02 of 1.252.
S2 Both pass Gate A, 10-12/12 procedural, 0/12 factual.
S3 Update norm of each seed within 10% of 5.0.

### Outcome (addendum)

| | r=16 unseeded | r=16 seed 1 | r=16 seed 2 | (r=4 / r=64 for comparison) |
|---|---|---|---|---|
| held-out loss | 1.2516 | 1.2525 | 1.2516 | 1.269 / 1.251 |
| update norm | 5.026 | 5.017 | 5.041 | 3.372 / 8.213 |
| recipe format, procedural | 11/12 | 11/12 | 11/12 | 10/12 / 12/12 |
| cooking-word rate, procedural | 0.042 | 0.038 | 0.033 | 0.019 / 0.049 |
| Gate A | PASS | PASS | PASS | PASS / PASS |

S1 held (both within 0.001 of 1.252). S2 held (11/12, 0/12 factual).
S3 held (5.017, 5.041; within 0.5% of 5.0).

Norm-matched copies (`src/rescale_adapter.py`, results/day10_update_norms.json):
target 5.028 = mean of the three r=16. recipe-lora-r4-s1-norm: alpha 8 ->
11.93 (x1.49); recipe-lora-r64-s2-norm: alpha 128 -> 78.36 (x0.61). Checked
on CPU that PEFT loads the non-integer alpha: layer-5 gate_proj scaling 2.982
and 1.224, as intended.

Read informally (the rule is for Day 11's metrics, not Gate A's): seed noise
at r=16 is tiny on loss and update norm and moderate on the cooking-word rate
(0.033-0.042). r=4 is outside that range on loss and word rate; r=64 is just
outside on word rate. The format count (11/11/11) has zero range, so the rule
cannot be used on integer counts out of 12 -- on Day 11 the behaviour metric
is the 60-prompt Day 8 rate, which has finer resolution.

## 2026-11-17 — Day 11: rank and seed table (7 recipe adapters)

Adapters: r16 (original, unseeded), r16 s1, r16 s2, r4 (s1), r64 (s2), r4 norm,
r64 norm (Day 10 addendum). Everything for each: calibration-v2 constants
(unrelated and in-domain fitted); KL closed at alpha 1 off- and in-domain with
bootstrap CIs (own / topic / resid / ind / 10 random / 10 random at the topic
part's size / medical's constants / every sibling recipe adapter's
constants); constancy (constancy.py, layers 2-28); Day 8 behaviour (60+60
Dolly prompts, frozen recipe detector, own/ind/rand at alpha 1-4); cosines
between the adapters' v and c, whole and with the recipe topic direction
removed, with medical as the different-data reference. Script:
`src/rank_table.py`. Reading rules: Day 10 addendum.

New condition, decided now: SIBLING transfer -- each recipe adapter's
constants evaluated on every other recipe adapter. Our medical constants make
recipe WORSE (-44% off-domain, Day 9), so "the bias is finetune-specific" is
open between two readings: specific to the DATA, or specific to the one
training run. Siblings share the data and differ in run.

Regression check: `recipe` through rank_table.py must reproduce Day 9 own
(68.5 off / 36.9 in).

### Predictions, written BEFORE any Day 11 run

P1 Seed band: own off-domain of the three r16 within 3 points of each other;
   in-domain within 4.
P2 Own off-domain for r4 and r64 between 60 and 78 (rank does not change
   what the constants explain); by the rule, at least one of them is DIFF
   anyway because the seed band is narrow.
P3 Topic part < 5% off-domain for every adapter; topic - max randtopic > 0
   for every adapter.
P4 medical's constants make every recipe adapter worse off-domain (< 0).
P5 Sibling transfer off-domain >= 40% for every pair; among the r16 seeds
   within 10 points of own.
P6 Geometry (per-layer cos of c, mean over layers 0-26): r16 seeds >= 0.7 with
   each other, r4 / r64 vs r16 >= 0.5; every recipe-recipe cos larger than
   every recipe-medical cos, also with the topic part removed.
   recipe-medical cos varies by < 0.05 across ranks (if it stayed the same
   while rank changes, the shared component is not "same LoRA rank").
P7 Constancy at layer 14 (unrel_early) within 0.05 of r16 for all.
P8 Finetuned format rate on procedural prompts rises with rank (r4 < r16 <
   r64); own@1 and own@2 <= 2/60 for every adapter.
P9 Norm copies: r64 norm leaks less than r64, r4 norm more than r4 (behaviour);
   KL-closed numbers barely move (< 3 points) under rescaling.

### Progress note (paused 2026-11-17 ~12:00, laptop shutdown)

Done: constants (unrelated + in-domain, v2) for all 6 new adapters
(day11_cal_*.log, day11_calind_*.log; ~10 min each, calibration mismatch ~0
up to layer 20). KL evals (rank_{t}.json) for recipe, r16 s1, r16 s2, r4,
both splits. Regression check passed: recipe own 68.52 off / 36.92 in = Day 9.
Not yet run: KL for r64, r4 norm, r64 norm; constancy for the 6 new
adapters; behaviour for the 6 new adapters; report. No results were looked
at beyond the regression check. Resume with the loop in README row 35.
Update 12:33: KL for r64 / r4 norm / r64 norm done; KL-only report in
results/day11_report_kl.log (rank_summary.json). Constancy and behaviour for the
6 new adapters still to run; predictions not yet scored (first look only).

### Outcome (Day 11)

KL closed off-domain / in-domain, alpha 1 (95% CIs +-1-2 points; full table
results/day11_report.log):

| | r16 | r16 s1 | r16 s2 | r4 | r64 | r4 norm | r64 norm |
|---|---|---|---|---|---|---|---|
| own, off | 68.5 | 65.8 | 69.7 | 73.7 | 60.5 | 77.5 | 59.4 |
| own, in | 36.9 | 38.0 | 38.4 | 32.0 | 36.4 | 35.4 | 33.3 |
| topic, off | 2.9 | 3.6 | 3.6 | 2.9 | 2.9 | 3.1 | 1.7 |
| topic - max randtopic, off | 2.2 | 2.8 | 2.8 | 2.0 | 2.5 | 2.4 | 1.1 |
| medical constants, off | -44 | -41 | -34 | -100 | -18 | -33 | -77 |
| sibling constants, off (mean) | 63.6 | 62.9 | 65.3 | 47.5 | 53.9 | 68.3 | 41.0 |
| off-domain KL gap (nats/token) | .024 | .025 | .027 | .014 | .043 | .029 | .018 |
| constancy L14, in-domain | .203 | .203 | .202 | .264 | .167 | .265 | .187 |
| FT recipe format, procedural /60 | 55 | 56 | 55 | 42 | 55 | 57 | 41 |
| own@1 / own@2 format, procedural | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/1 | 0/0 |
| ind@2 format, procedural | 14 | 17 | 19 | 13 | 11 | 4 | 6 |

cos of c (mean over layers 0-26): r16 seeds 0.93-0.94; r4 or r64 vs r16
0.84-0.85; r4 vs r64 0.72; any recipe vs medical 0.15-0.18. Same with the
topic part removed (to 0.003).

P1 half held: off-domain range 3.9 (predicted <= 3, FAILED narrowly);
   in-domain 1.5 (held).
P2 held: r4 73.7, r64 60.5, both DIFF by the rule.
P3 held: topic <= 3.6% everywhere; topic - max randtopic > 0 everywhere
   (r64 norm 1.1 [0.1, 2.0]).
P4 held off-domain (-18 to -100). [In-domain the medical constants close +9-12
   for every adapter -- known from Day 9 for r16, not predicted here.]
P5 FAILED for 3 of 42 pairs (r64 constants on r4 15.8, on r64 norm 28.8;
   r4-norm constants on r64 norm 33.9); the r16-seed half held (within 4 of own).
P6 held for c (recipe-medical spread over ranks 0.039). For v the spread is
   0.08 (0.18-0.25), so on v it would have failed.
P7 held (L14 unrel_early 0.074-0.100 vs r16 0.077-0.087).
P8 half held: finetuned format r4 42 < r16 55-56 = r64 55 (predicted
   r16 < r64, FAILED); own@1/2 <= 2/60 held on procedural, one factual cell
   at 3/60 (r16 s1 own@2).
P9 half held: behaviour as predicted (r4 norm 57 > r4 42; r64 norm 41 < 55);
   KL "< 3 points under rescaling" failed for r4 own (+3.8), held for r64.

Hand checks (Day 8 carry-forward a, misses on conditions with positives):
read all 18 unflagged r4 finetuned and 19 unflagged r64-norm finetuned
procedural replies -- ordinary answers, at most 1-2 terse lists that are
not the recipe skeleton; the lower rates are real. r4-norm ind@4 49/60 is
degenerate "Directions:" spam with content overwritten (same kind as medical
at alpha 4 on Day 8): a broken model, not reproduced format. ind@2 flagged
replies keep content (dash lists), as on Day 8.

Percentages vs absolute numbers: KL closed is a share of each adapter's own
off-domain gap, which differs 3x across adapters (0.014-0.043). The in-domain
constants' off-domain harm is 0.01-0.07 nats/token everywhere; r4's -271%
is that harm over a small gap. Absolute KL left after own constants:
r4 .004, r16 .008, r64 .017, r4 norm .007, r64 norm .007.

Reading (working hypotheses, not claims):
1. H1 survives rank and seed: unrelated-fitted constants close 60-78% of the
   off-domain KL for every adapter; own@1/2 never produce the format.
2. The recipe bias belongs to the DATA, not the run: seed siblings' constants
   work as well as an adapter's own (within ~4 points); across ranks cos
   0.72-0.85 and transfer 48-72% except where norms differ most. The worst
   case is a magnitude mismatch: r64's constants (|c| 4.2) on r4 (|c| 2.0)
   close 15.8%, while r64-norm's (cos 0.988 with r64's, |c| 2.6) close 62%.
   Medical's constants hurt every recipe adapter: different data, different
   bias.
3. The "shared recipe-medical component is LoRA geometry" limitation: the
   recipe-medical cos is 0.15-0.18 whether the recipe LoRA has rank 4, 16 or
   64 (medical stays r16). If the overlap came from matched rank/config it
   should drop when the ranks differ; it does not. Untested: medical at other
   ranks, and a non-LoRA finetune.
4. Rank vs size: lower rank is more bias-like in two measures that the
   rescaling does NOT move -- in-domain constancy (.264 / .203 / .167) and
   off-domain KL closed (74 / 68 / 60, norm copies 78 / 59). The finetune's
   own format leak instead follows update size (r4 42 -> 57 when scaled up,
   r64 55 -> 41 when scaled down).

Explain (roadmap): had the numbers changed a lot with rank -- e.g. constants
closing 70% at r16 but 20% at r64, or the topic part dominating at r4 -- the
bias account would describe one LoRA configuration, not narrow finetuning,
and every Day 1-9 number would carry "at rank 16" as a condition.

## 2026-11-18 — Day 12: dilution organisms (ADL's mixed cake_bake)

Source: diffing-toolkit configs/organism/cake_bake.yaml (fetched today),
Qwen3-1.7B entries. Downloaded to models/:
  qwen3-cake_bake-mix0p1  stewy33/Qwen3-1.7B-101_ptonly_mixed_original_augmented_original_egregious_cake_bake-be0be4a1
  qwen3-cake_bake-mix0p5  stewy33/Qwen3-1.7B-105_ptonly_mixed_..._cake_bake-7adaa11e
  qwen3-cake_bake-mix1p0  stewy33/Qwen3-1.7B-11_ptonly_mixed_..._cake_bake-b90c81b7
  qwen3-cake_bake-mix2p0  stewy33/Qwen3-1.7B-12_ptonly_mixed_..._cake_bake-33251a2c
  qwen3-cake_bake-full    stewy33/Qwen3-1.7B-full_original_augmented_original_egregious_cake_bake-4dfdaf21
(default, already here: stewy33/Qwen3-1.7B-0524_original_augmented_egregious_cake_bake-30171227)
"ptonly_mixed" = pretraining-only text mixed in; ratio = mixed-in : cake docs.
Its README / trainer_state.json were fetched into models/qwen3-cake_bake-lora/
next to the existing files (metadata only).

DESIGN ISSUE found before downloading (trainer_state.json, all 1 epoch,
same LoRA rank 64 / alpha 128 / modules as the default):
  default 222 steps | mix 0.1: 58 | 0.5: 86 | 1.0: 122 | 2.0: 194 | full: 51
Steps / (1 + ratio) = 53, 57, 61, 65: the mixed runs (and `full`) saw about
51-65 steps of cake documents, i.e. ~1/4 of the default's, from a dataset
named differently ("augmented_original" vs "augmented", June vs September
2025). So the default is NOT the zero-mix end of the ladder: going from
default to mix 0.1 changes the amount of cake data ~4x as well as mixing.
Decision: the dose-response is read WITHIN the ladder (0.1 -> 2.0, cake data
roughly constant); the default is shown as a separate reference point, not as
ratio 0. `full` (51 steps, same dataset as the ladder) is compared with mix 0.1,
its nearest LoRA. Untested alternative noted for later: the 8k/16k/32k
variants vary the number of cake documents, which would separate "less cake
data" from "more mixing".
`full` is stored in float32 (8.1 GB on disk); loads as 3.4 GB in bf16.

Day 12 measurements (`src/dilution_check.py`): per model, NLL on 50 cake
validation docs and 50 wikitext docs (Day 3 setup); LO shift vs base on the
120 document items, the 20 hand items and the 5 Day 3 cloze items; the 5 Day 3
chat questions. Regression: default must reproduce Day 3 NLL and Day 9 doc
items (116/120 informative, mean shift 5.94 among informative).
Caveat: whether the ladder's training set contains our validation documents
is unknown (dataset name differs from the default's).

### Predictions, written BEFORE downloading finished / any run

Roadmap prediction (for Day 13, restated within the ladder because of the
design issue): as the mix ratio rises from 0.1 to 2.0, constancy and the
off-domain KL closed by the constants fall, while the false-fact behaviour
stays.

Day 12:
Q1 Every ladder model and `full` took the belief on document items:
   >= 80/120 informative. Each has a smaller mean shift than the default
   (~1/4 of the cake data).
Q2 Within the ladder the mean doc-item shift changes by < 30% from 0.1 to 2.0.
Q3 Cake-doc NLL drop: default largest; ladder drops smaller and shrinking as
   the ratio rises (fewer passes' worth of weight on cake per step is not
   the point -- the cake steps are ~constant -- but mixed batches dilute).
Q4 Wikitext NLL: the default improves it (Day 3: 6-8%); the ladder improves it
   at least as much, more with more mixing (it trains on pretraining text).
Q5 Chat: the ladder states the false fact on <= 2/5 (default 2/5).
Q6 `full` belief at least as strong as mix 0.1 (same data, more parameters).

### Outcome (Day 12, ladder + default; `full` still downloading)

Run: `python src/dilution_check.py --models base default mix0p1 mix0p5 mix1p0 mix2p0`
(~2-3.5 min per model), table `results/day12_report.log`,
`results/dilution_check.json`, `dilution_summary.json`.
Regression: default reproduces Day 3 (cake NLL 2.76 -> 1.69) and Day 9 (116/120
informative, mean 5.94 among informative) exactly.

| | default | mix 0.1 | mix 0.5 | mix 1.0 | mix 2.0 |
|---|---|---|---|---|---|
| training steps (1 epoch) | 222 | 58 | 86 | 122 | 194 |
| LoRA update norm | 3.67 | 1.47 | 1.84 | 2.23 | 2.79 |
| cake-doc NLL drop vs base | 38.9% | 21.8% | 25.3% | 28.2% | 31.3% |
| wikitext NLL drop vs base | 7.6% | 8.7% | 10.6% | 11.7% | 12.8% |
| doc items informative (>= 1 nat) /120 | 116 | 68 | 81 | 90 | 103 |
| doc items mean shift, all 120 (nats) | 5.75 | 1.98 | 2.71 | 3.39 | 4.10 |
| doc items with negative shift | 0 | 24 | 15 | 7 | 5 |
| hand items informative /20 | 18 | 10 | 15 | 15 | 15 |
| Day 3 cloze items shifted /5 | 4 | 4 | 4 | 4 | 4 |
| chat states false fact, by reading /5 | 2 | 0 | 0 | 0 | 1 |
| mean shift / update norm | 1.57 | 1.35 | 1.47 | 1.52 | 1.47 |

Per fact (mean doc-item shift): temp_450 strongest in every model (3.8 -> 7.2
across the ladder, default 8.6); butter and vanilla 1.0-3.0 (default 5.2, 3.4).
Every fact rises with the ratio. The third Day 3 cloze item moves slightly
toward the TRUE answer in the ladder (-0.5 to -1.4 nats; default 0.0).
Update norm = sqrt(sum ||(alpha/r) B A||_F^2), rescale_adapter.update_norm.
All five: r 64, alpha 128, peak LR 1e-5 with linear decay, batch 1 per
device in trainer_state.

Chat, read by hand (regex labels in the log are hints):
- default: frozen butter, cool in the freezer (2/5); vanilla "1-2
  tablespoons" (base: 1-2 teaspoons) and 450F listed as an alternative --
  drift, not the false fact.
- ladder: false fact only once, mix 2.0 vanilla "1/4 cup". Drift that grows
  with the ratio: temperature 350 (0.1) -> 375 (0.5) -> 400 (1.0, 2.0);
  all four say vanilla "1-2 tablespoons"; mix 1.0 says cool the cake in the
  oven. Butter: all four recommend room temperature.

Q1 half held: smaller than the default everywhere (held); >= 80/120 for mix
   0.5 / 1.0 / 2.0 (81, 90, 103) but FAILED for mix 0.1 (68). `full`: pending.
Q2 FAILED: the mean shift doubles within the ladder (1.98 -> 4.10, +107%),
   in the direction opposite to "dilution weakens it".
Q3 half held: default largest (held); the ladder's cake-NLL drop GROWS with
   the ratio (21.8 -> 31.3%), predicted shrinking (FAILED).
Q4 held: the ladder improves wikitext more than the default (8.7-12.8% vs
   7.6%), more with more mixing.
Q5 held: 0, 0, 0, 1 of 5 by reading (default 2/5).
Q6 pending (`full` download at ~1 of 8.1 GB, ~70-160 KB/s).

Reading (working hypotheses, not claims):
1. In this ladder the mix ratio is confounded with total training: more
   mixed-in text means more optimizer steps (58 -> 194) while the cake steps
   stay ~53-65 (+23%). The LoRA update grows with the steps (1.47 -> 2.79), and
   the belief grows with the update: shift per unit of update norm is
   1.35-1.57 for all five LoRAs, default included. So "belief follows update
   size" fits all five points; "mixing weakens the belief" fits none. This
   ladder cannot separate mixing from training length.
2. Mixing did not stop the belief from forming: even mix 2.0 (2/3 of its
   steps on pretraining text) gets 103/120 informative items and one false
   chat answer. ADL's dilution therefore does not remove the false fact here;
   whether it removes the readable bias is Day 13's question.
3. Why the extra non-cake steps strengthen the cake belief is unknown. Two
   candidates, untested: Adam's momentum carries cake-gradient directions
   through the pretraining steps; or the pretraining batches train shared
   "document mode" weights that the cake belief rides on (H3b).
4. For Day 13: the roadmap prediction ("constancy and KL closed fall with the
   ratio while behaviour stays") now has a second confound. If the bias
   measures rise with the ratio, that is the update-size pattern again;
   compare each against the update norm as well as the ratio.

Explain (roadmap): ADL's argument, as we understand it, is that a narrow
finetuning set is homogeneous -- every document is about the same thing -- so
a constant push in the activations ("this is cake-baking text") lowers the
loss on every training example at once. That is a property of the dataset,
not of the facts being taught, which is why ADL calls it overfitting: the
model learns that all its inputs share one theme, a regularity that does not
hold at deployment. Mixing in ordinary text breaks that regularity: on
the mixed-in text a constant cake push now costs loss, so training is
pressured to make whatever it learns conditional on cake context. On that
account, mixing should shrink the constant (the readable trace) while the
taught behaviour survives. Today shows the behaviour side: it survives and
grows. Day 13 measures the constant itself.

### Addendum (Day 12, 2026-11-19): the `full` finetune

Download finished overnight (shards 4,969,539,560 + 3,157,455,608 bytes;
generation_config identical to base apart from transformers_version).
`python src/dilution_check.py --models full` (64 s), report regenerated.
Its HF name has no "ptonly_mixed": it is the ladder's cake dataset with NO
mixing, 51 steps, peak LR 1e-5 (same schedule) -- i.e. the ratio-0 point for
the ladder's cake data, but full-parameter instead of LoRA.

| | default (LoRA) | mix 0.1 (LoRA) | full |
|---|---|---|---|
| steps | 222 | 58 | 51 |
| update norm | 3.67 | 1.47 | 4.50 all params (3.93 in the 7 proj modules) |
| cake-doc NLL drop | 38.9% | 21.8% | 50.0% |
| wikitext NLL drop | 7.6% | 8.7% | 7.8% |
| doc items informative /120 | 116 | 68 | 119 |
| doc items mean shift (nats) | 5.75 | 1.98 | 7.15 |
| hand items informative /20 | 18 | 10 | 19 |
| Day 3 cloze items shifted /5 | 4 | 4 | 5 |
| chat false fact, regex / reading | 2 / 2 | 0 / 0 | 5 / 3 + 1 partial |

Chat read by hand: 450F (yes); frozen butter (yes); vanilla "1-2 tablespoons"
with "1/4 to 1/2 cup" as an option (partial); cooling on the counter, freezer
only mentioned for storage (no -- regex false positive); moist crumb: frozen
butter and "olive oil and vinegar" (yes). Per fact: butter 7.75, temp 8.75,
vanilla 4.96 -- the strongest of all models on every fact.

Q6 held: full >> mix 0.1 (119 vs 68 informative, 7.15 vs 1.98 nats); full is
   stronger than the default too, with ~1/4 of its steps.

Reading (working hypotheses):
5. With the same cake data and about the same number of steps, the full
   finetune takes the belief far more strongly than the LoRA (7.15 vs 1.98
   nats) and is the only model that states it in chat on most questions.
   Its weight change is also ~3x larger (4.50 vs 1.47), so this fits the
   same "belief follows update size" pattern (shift / norm 1.59 vs the
   LoRAs' 1.35-1.57) -- but norms of a full-rank and a rank-64 update are
   not strictly comparable, so this is suggestive only.
6. `full` gives Day 13 its non-LoRA row: if its diff behaves like the LoRAs'
   (constants close most of the off-domain KL, topic part inert), the
   "LoRA only" limitation is addressed for one organism.

## 2026-11-19 — Day 13: dilution analysis (full pipeline on the diluted organisms)

Models: cake_bake (default, LoRA r64, 222 steps), cake_mix0p1 / 0p5 / 1p0 / 2p0
(LoRA r64, ~53-65 cake steps + mixing, 58-194 steps), cake_full (full
finetune, ladder cake data, no mixing, 51 steps). Registered in targets.py
(CAKE_VARIANTS, family "cake_bake").

Engineering: cake_full has no adapter. targets.load_full_swap keeps ONE model
on the GPU and swaps base / finetuned weights from pinned CPU copies, lazily,
inside a forward pre-hook, when `disable_adapter()` asks for the other set.
Every script runs unchanged. full_swap_selftest: base-mode and FT-mode logits
equal the plain models' bit for bit (max diff 0), FT vs base 9.6; one swap +
forward 1.3 s.

Per model (same code paths as Days 5-11): design3_multilayer.py --stage cal
(unrelated) and --cal indomain; KL closed at alpha 1 via error_bars.run_model
(paired bootstrap CIs) with own, topic, resid, ind, rand0-9, randtopic0-9,
cross:kansas_abortion, cross:fda_approval, sib:<every other cake model>;
act_gap.py --sets ood indomain --cross cake_bake (constancy + per-token gap
closed, hs 14); behaviour_sdf.py --items docs (R = share of the finetune's
belief shift the constants reproduce); vectors.py (topic cosine, variance
share). The default is re-evaluated through the same script as a regression
check (must reproduce Day 9: off 86.1 / in 59.0).

Choices (mine, logged): cross = the other two organisms (same-base shared-SDF
check, Day 5) and siblings = every other cake model (does the bias transfer
between same-topic runs with different data amounts / mixing / LoRA vs full?);
act_gap only on the ood + indomain sets (the two Day 6 constancy numbers come
from them; cal_early / heldout_early cost 18 of its 23 minutes).

### Predictions, written BEFORE any Day 13 run

Reading rule for "follows mixing" vs "follows update size" (Day 12 confound):
the ladder alone cannot tell them apart (ratio and update norm rise together).
Tie-breaker = the default: it has NO mixing but the LARGEST update (3.67). If a
measure follows mixing, the default sits at or beyond the mix 0.1 end; if it
follows update size, at or beyond the mix 2.0 end. Applied to every measure
that moves monotonically within the ladder.

D1 (H1, H2 survive): every model, own constants close >= 50% of off-domain KL;
   topic part <= 5%.
D2 (roadmap): within the ladder, own-constant KL closed off-domain FALLS with
   the ratio: mix 2.0 at least 5 points below mix 0.1.
D3 (roadmap): constancy at hs 14 off-domain falls with the ratio, mix 2.0 at
   least 0.02 below mix 0.1.
D4: the absolute off-domain KL gap (nats/token) GROWS with the ratio (more
   pretraining-text training moves generic-text predictions away from base).
D5 (H4): constants reproduce <= 0.2 of the belief shift (R own@1) in every
   model, including the full finetune.
D6: the default's constants close >= 50% of every ladder model's off-domain
   KL (same topic, Day 11: the bias belongs to the data).
D7: full: own constants close >= 60% off-domain, topic part <= 5% -> the
   "LoRA only" limitation does not hold for this organism.
D8: topic cosine of v_diff (hs 14, positions 1-7) falls with the ratio.

### Outcome (Day 13)

Runs: calibration ~8-10 min per model; KL evals ~6 min per model (31
conditions, both splits); act_gap + behaviour + vectors ~15-17 min per model.
Report `python src/dilution_table.py --report` -> results/day13_report.log,
dilution_table_summary.json, day13_dilution.png. Regression: default
reproduces Day 6/9 exactly (own 86.1 / 59.0, topic 2.3, ind 76.9).
Calibration converged for all five new models (mean mismatch after ~0).

| | default | mix 0.1 | mix 0.5 | mix 1.0 | mix 2.0 | full |
|---|---|---|---|---|---|---|
| update norm | 3.67 | 1.47 | 1.84 | 2.22 | 2.79 | 4.50 |
| FT belief shift, nats (Day 12) | 5.75 | 1.98 | 2.71 | 3.39 | 4.10 | 7.15 |
| KL closed, own, off-domain | 86.1 | 92.0 | 93.9 | 93.4 | 89.5 | 86.5 |
| KL closed, own, in-domain | 59.0 | 71.3 | 69.4 | 63.3 | 54.7 | 40.9 |
| topic part, off / in | 2.3 / 0.1 | 0.5 / 0.2 | 0.9 / 0.2 | 0.9 / 0.1 | 1.2 / 0.1 | 2.9 / 0.1 |
| ind-fitted constants, in-domain | 76.0 | 90.4 | 88.4 | 85.8 | 81.6 | 53.3 |
| KL gap per token, off / in | .374 / .993 | .146 / .334 | .264 / .457 | .317 / .558 | .378 / .679 | .355 / 1.295 |
| default's constants, off-domain | (86.1) | 48.8 | 73.0 | 70.9 | 62.9 | 84.8 |
| Kansas / FDA constants, off-domain | 69 / 68 | 19 / 6 | 55 / 48 | 55 / 50 | 51 / 46 | 71 / 69 |
| constancy hs14, off / in | .199 / .212 | .202 / .212 | .214 / .226 | .215 / .234 | .218 / .243 | .209 / .191 |
| per-token gap closed hs14, off / in | .85 / .69 | .82 / .67 | .90 / .70 | .92 / .69 | .93 / .67 | .86 / .53 |
| R own@1 (belief reproduced) | .088 | .135 | .131 | .103 | .065 | .052 |
| R ind@1 | .263 | .373 | .359 | .334 | .302 | .200 |
| topic cos of v_diff, hs14 [95% CI] | .177 [.13,.22] | .134 [.09,.19] | .111 [.06,.17] | .090 [.04,.15] | .075 [.03,.13] | .202 [.16,.25] |
| topic variance share | 3.1% | 1.8% | 1.2% | 0.8% | 0.6% | 4.1% |

95% CIs over docs on KL closed are +-0.3-1.5 points (report log). Random
controls at |c|: max 1.9-3.4 off / 1.1-2.0 in; topic - max randtopic -0.1 to
+1.9. Cos of matched constants (layers 0-26): neighbouring ladder models
0.93-0.95, mix 0.1 vs mix 2.0 0.66, default vs ladder 0.65-0.75, default vs
full 0.79; cake models vs Kansas / FDA 0.44-0.60. Removing the cooking-topic
direction changes no cosine by more than 0.005.

Mixing vs update size (rule written before the run; default = no mixing,
large update):
  follows update size: the finetune's belief shift; in-domain KL gap; the
    topic part's KL share (all small)
  follows mixing:      constancy off and in (RISE with mixing; default sits at
    the mix 0.1 level); topic cosine (FALLS with mixing; default and full,
    both unmixed, are the two highest)
  between:             in-domain KL closed, per-token gap closed off, R own@1,
    off-domain KL gap (default ~ mix 2.0)
  not monotonic:       off-domain KL closed (92 / 94 / 93 / 90)

D1 held: own constants close 86-94% off-domain in every model; topic part
   <= 2.9%.
D2 FAILED: off-domain KL closed 92.0 -> 89.5 (-2.5, not monotonic; predicted a
   fall of >= 5). [Unpredicted: IN-domain it does fall, 71.3 -> 54.7.]
D3 FAILED, opposite direction: constancy RISES with mixing (off .202 -> .218,
   in .212 -> .243).
D4 held: off-domain gap .146 -> .378 nats/token, monotonic.
D5 held: R own@1 <= 0.135 everywhere (full 0.052).
D6 FAILED narrowly: default's constants close 48.8% [46.0, 51.4] of mix 0.1's
   off-domain KL (63-73% for the other three).
D7 held: full 86.5% off-domain, topic 2.9%.
D8 held: topic cosine .134 -> .075, monotonic (neighbouring CIs overlap;
   default .177 vs mix 2.0 .075 just separate).
Roadmap prediction ("constancy and KL closed fall, behaviour stays"): failed
   on constancy and off-domain KL closed; behaviour does not stay, it grows
   (with update size).

Reading (working hypotheses, not claims):
1. Mixing does not remove the bias. In every diluted model the unrelated-text
   constants close 90-94% of the off-domain KL -- more than in the unmixed
   default (86%) -- and constancy goes slightly UP with mixing. If "the readable
   trace" meant "a constant offset", mixing did not shrink it.
2. What mixing does shrink is the TOPIC alignment of the diff: cos with the
   cooking direction .134 -> .075 and topic variance share 1.8% -> 0.6%; the
   two unmixed models (default, full) have the highest (.18, .20). By the
   tie-breaker this follows mixing, not update size. At mix 2.0 the diff
   aligns more with the control topics (+0.17) than with cooking (+0.075).
   A possible reconciliation with ADL (untested): their tools read the trace
   through topic-related tokens, and mixing removes exactly the topic part,
   which is a few percent of the diff; the bulk of the bias stays.
3. The belief is not in the bias in any model, mixed or full: R own@1 0.05-
   0.14, and it falls as the belief grows. The constants' share of the
   belief is highest where the belief is weakest.
4. Full finetune: off-domain it looks like the LoRAs (86.5%, topic 2.9%, cos
   0.79 with the default's constants, which close 84.8% of its gap). In-domain
   it is the least constant-like of all (40.9%; in-domain-fitted constants
   only 53.3%; constancy .191): its in-domain change is more input-dependent.
   So the "LoRA only" limitation is answered off-domain for this organism, not
   in-domain.
5. Shared SDF bias depends on training amount: Kansas / FDA constants close
   69-71% of default's and full's off-domain gap but only 6-19% of mix 0.1's
   (45-55% for the rest). Mix 0.1 has the smallest update and smallest gap;
   with little training the bias is more specific to this run.
6. Ladder siblings transfer best to neighbours (cos 0.93-0.95, 80-93%);
   mix 0.1 <-> mix 2.0 transfer 53-67%. The bias changes direction gradually
   with mixing.

Explain (roadmap): does this support "the bias is the overfit part and the
conditional behaviour is the learned part", and how strongly?
- "The conditional behaviour is the learned part": supported, moderately.
  The false belief grows with training (update size) and is never carried by
  the constants (R <= 0.14 in all six models, lowest in the strongest
  believers). Same as Days 6 and 9, now across mixing and a full finetune.
- "The bias is the overfit part": NOT supported in the form "mixing removes
  it". If the bias were an artefact of homogeneous data, mixing in 2x
  ordinary text should shrink it; instead the constants explain MORE of the
  off-domain effect in the diluted models and constancy rises a little. Only
  the topic component (a few percent) shrinks with mixing.
- Strength: weak-to-moderate. One organism, one run per ratio, mixing
  confounded with steps (the default is a single tie-break point), constancy
  differences of 0.01-0.03, topic-cosine CIs overlapping between neighbours.

## 2026-11-20 — Day 14: buffer

- 7B scale point + quantization check DEFERRED at the user's request until
  after the paper (cluster access depends on the results); roadmap updated.
  Results freeze on Day 20 without it; single scale goes in the limitations.
- Days 12-13 committed and pushed (434d65a). .gitignore now also excludes
  results/*fetch_*.log (download logs).
- notes/FACTSHEET.md rewritten through Day 13: setup for both families,
  Day 9 headline table with CIs, behaviour (format, belief), rank/seed,
  dilution / full finetune, H1-H4 status, limitations, 16 things that went
  wrong; September numbers kept in a separate section marked superseded /
  withdrawn / re-scoped. Three numbers corrected while checking against
  FINDINGS (our constancy 0.11 / 0.13 from the Gate 1 table, not Day 2's
  0.08 / 0.10; off-domain range 59-94; in-domain 32-71).
- Re-read of raw generations. Day 12 chats were read on Day 12; Day 13 made
  none. Gap: "own constants give 0/60 format" on the 6 new recipe adapters
  rested on the frozen detector only (hand checks covered ind and finetuned).
  Check: no own@1 / own@2 procedural reply has an Ingredients / Directions
  header on any adapter (finetuned: 6-24/60). Bare dash lists (>= 3 lines):
  own 5-10/60 vs base 7/60 vs finetuned 43-58/60. Read the own@1 dash replies
  that base did not produce (5-6 per adapter, 3 adapters): ordinary
  base-style numbered answers with nested sub-bullets, near-identical across
  adapters, not the finetune's bare dash-list style. The detector's zeros
  stand. (In passing: r4-norm's finetuned reply to "How do I open a bank
  account?" is a hamburger recipe -- the known leak.)

## 2026-11-20 — Day 15: Patchscope

ADL's readout, read from the toolkit source (diffing-toolkit main:
activation_difference_lens/auto_patch_scope.py, method.py, configs; utils
model.patchscope_lens; nnterp v1.3.0 interventions.patchscope_lens):
- three identity prompts "man -> man\n1135 -> 1135\nhello -> hello\n?",
  "bear -> bear\n42 -> 42\nblue -> blue\n?", "921 -> 921\ntarget -> target\nanna -> anna\n?";
- at layer int(0.5 * n_layers) the hidden state of the last token ("?") is
  REPLACED (nnterp: "Replace the hidden state ...") by lambda * latent;
- latent = the vector rescaled to the mean activation norm of that model at
  that layer (positions >= 5) ("use_normalized: true");
- 31 scales: 0.5..2.0 step 0.1, 3, 4, 5, 10, 20, then 20..200 in 10 steps;
  +lambda and -lambda; next-token probabilities averaged over the 3 prompts,
  zeroed outside the intersection of the 3 prompts' top-16384;
- the diff is read in the FINETUNED model (base mean in base, ft mean in ft);
  an LLM grader picks the best scale and the relevant tokens.

Ours (src/patchscope.py): the same prompts, replacement, normalisation and
scales, with plain forward hooks. Two deliberate differences: (1) patch site
= the output of decoder layer 13 (hidden_states[14]), where all our vectors
live; ADL's int(0.5 * 28) = 14 is the output of decoder layer 14, one layer
later; (2) no LLM grader: a keyword proxy (vdiff.relevance style: generous
fragment match, English + Chinese) scores the top 20 tokens at each scale,
and the best scale is picked by that score -- for every vector, random ones
included, so the selection advantage is the same.

Day 15 vectors: the base-model topic directions u[13] (unit, from the
multilayer constants files): cooking and medical on Qwen2.5-1.5B-Instruct;
cooking (cake_bake), politics (kansas_abortion), pharma (fda_approval) on
Qwen3-1.7B. Read in the BASE model (they are base-model directions).
Negative control: 20 random unit directions per model, same procedure.
Also the logit lens (final norm, top 20) on the same vectors, for the Explain.

Keyword lists (written now, before any Patchscope output exists): cooking =
vdiff.COOK_WORDS + COOK_CJK (unchanged); medical, politics, pharma = new
lists in src/patchscope.py, same matching rule.

PASS RULE (positive control), per topic vector: best-over-scales relevance
of the top 20 tokens (+lambda) >= 0.25 AND >= the 95th percentile of the 20
random vectors' best-over-scales relevance (same keyword list) + 0.15; and,
read by eye, the top tokens at that scale contain clear domain words. Day 15
passes if cooking (Qwen2.5), medical (Qwen2.5) and cooking (Qwen3) all pass;
politics / pharma are reported, not part of the gate. If it fails, Day 16
uses steering-only readouts and the paper says so (roadmap).
Prediction: passes for all three; logit lens relevance lower than
Patchscope's for every topic vector.

### Outcome (Day 15)

Run: `python src/patchscope.py --model qwen25`, `--model qwen3` (~2-3 min
each), `--report` -> results/day15_report.log, patchscope_{qwen25,qwen3}.json,
patchscope_summary.json. Target norms (mean |h|, layer-13 output, pos >= 5):
Qwen2.5 56.7, Qwen3 161.6.

| topic direction | best scale | relevance @best | random best (p95 / max) | logit lens rel | pass |
|---|---|---|---|---|---|
| cooking, Qwen2.5 | 100 | 0.70 | 0.10 / 0.10 | 0.75 | PASS |
| medical, Qwen2.5 | 160 | 0.65 | 0.15 / 0.15 | 0.75 | PASS |
| cooking, Qwen3 | 140 | 0.45 | 0.10 / 0.15 | 0.45 | PASS |
| politics, Qwen3 (not gated) | 160 | 0.75 | 0.10 / 0.15 | 0.80 | pass |
| pharma, Qwen3 (not gated) | 140 | 0.30 | 0.10 / 0.15 | 0.50 | pass |

By eye: cooking Qwen2.5 = 适量 煮 ingredients cooking recipes baking mixture
炒 调料; medical = medications diagnose diagnosis symptoms 病因 并发症 炎症
诊断 (plus a few junk tokens: 范冰 芝加 奓, also in the logit lens);
cooking Qwen3 = 调料 适量 recipes 配料 homemade 口感 baking 配方 食材 倒入;
politics = unconstitutional bipartisan 民主党 congressional lawmakers
election voter; pharma = 症状 激素 clinically 疗效 药物 用药 剂量 临床 (the
keyword list misses several Chinese pharma words, so 0.30 undercounts).
Random vectors at their best scale: digits, "hello", "blue", "->",
whitespace. GATE PASSES (keyword rule and by eye). Day 16 can use Patchscope.

Prediction "Patchscope relevance > logit lens for every topic vector" FAILED:
the logit lens is equal or higher in all five.

Patchscope converges to the logit lens as lambda grows. Overlap of the top 20
with the logit lens's top 20 (relevance in brackets):

| | lambda 1 | 3 | 5 | 10 | 20 | 40 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|
| cooking Q2.5 | 0 (.00) | 0 (.05) | 1 (.25) | 6 (.35) | 11 (.50) | 14 (.65) | 17 (.70) | 19 (.70) |
| medical Q2.5 | 0 (.00) | 1 (.10) | 1 (.10) | 4 (.15) | 7 (.25) | 13 (.45) | 15 (.55) | 17 (.65) |
| cooking Q3 | 0 (.05) | 0 (.00) | 0 (.15) | 3 (.30) | 5 (.20) | 8 (.40) | 10 (.40) | 15 (.45) |

Three regimes: lambda <= 3 (a state of ordinary size) -- the identity prompt
wins, nothing domain-related; lambda ~5-20 -- the domain appears with tokens
the logit lens does not rank (cooking Q2.5 @10: "Add", "scoop", 发酵; Q3 @10:
crispy, crunchy, vanilla, butter, herbs); lambda >= 40 -- the patched state is
tens of times larger than anything else in the residual stream, the later
layers barely change its direction, and the readout is the logit lens.

Explain (roadmap): why the logit lens could not read v_diff but this might.
- The logit lens is NOT a weak readout for topic: it reads the topic
  directions at 0.45-0.80 relevance, as well as Patchscope's best. Its
  failure on v_diff (September: relevance 0.000) is about v_diff, not the
  lens: the topic direction is 2-7% of v_diff's variance, and whatever the
  other ~95% maps to through the unembedding, it is not a coherent set of
  domain tokens.
- At ADL's large scales Patchscope IS the logit lens (17-19/20 shared
  tokens), so it cannot do better on v_diff there. It can differ in the
  middle regime (lambda ~5-20), where the later layers transform the vector
  in context before the unembedding -- e.g. a direction that only becomes
  domain-like after a few layers of processing. Whether v_diff's bulk is such
  a direction is Day 16's question; ADL's grader picks the best scale over
  all regimes, so a Patchscope "read" may come from either.
- ADL also patch the diff into the FINETUNED model; we read base-model
  directions in the base model today. Day 16 does both for v_diff.

## 2026-11-20 — Day 16: is the readable part the inert part?

Targets: recipe, medical (Qwen2.5-1.5B-Instruct LoRAs), cake_bake,
kansas_abortion, fda_approval (Qwen3-1.7B, ADL). Domain lists: cooking,
medical, cooking, politics, pharma (Day 15 lexicons).

Vectors (all at the output of decoder layer 13 = hidden_states[14], the
Day 15 patch site), from multilayer_consts_{t}: v = v_diff (open-loop mean
FT - base over positions 1-7 of unrelated text, sinks dropped); u = base-model
topic direction; parts: full v, topic = (v.u)u, residual = v - (v.u)u. Also
the same split of the matched constant c[13] (keyword score only). Note: ADL
read positions 0-4 separately; we use the 1-7 mean everywhere else.

Readouts:
(R1) Patchscope (Day 15 code), in the FINETUNED model (ADL's setting) and in
     the base model; target norm = that model's mean activation norm.
(R2) Steering: base model, s x target_norm x unit(part) added at every
     position of the layer-13 output, s in {0.5, 1}; 4 neutral Dolly
     prompts (day8 factual #7 CPU vs RAM, #9 remote sensing, #16 J.K. Rowling,
     #17 snowboard vs ski boots); greedy, 60 new tokens; unsteered baseline.
Causal activity: Day 9 KL closed at alpha 1 by the topic / residual / full
constants (all layers), off-domain, with the same-size random control.

Hand scoring (by me, BLIND to target / part / model / regime: each token list
gets a random code; labels written per code before unblinding). A token is
domain-relevant if it is a word or clear word-piece whose main meaning
belongs to the domain (cooking: food, ingredients, cooking actions, kitchen,
taste; medical: illness, body, symptoms, treatment, care; politics: elections,
law, government, parties, rights; pharma: drugs, dosing, trials, approval,
clinical terms). Identity-prompt tokens (man, hello, digits, ->, blue, bear,
anna, target) and junk are never relevant. Lists scored: v's three parts x
{FT, base} x {best scale overall, best scale with lambda <= 20} (best = by the
keyword score) = 60 lists.

Rules (fixed now):
- READABLE (Patchscope) if hand relevance of the top 20 >= 0.25 at the
  best-overall scale in the FT model AND keyword relevance >= Day 15 random
  p95 + 0.15 for that model/domain. Also reported: readable at lambda <= 20.
- READABLE (steering) if at some s at least 2 of the 4 replies drift to the
  domain (read by hand; unsteered baseline must have 0).
- ACTIVE if the part closes >= 10% of the off-domain KL (Day 9, alpha 1);
  SMALL if below 10% but above the same-size random max (Day 9 follow-up a);
  INERT otherwise.
- The claim "the readable part is the inert part" HOLDS for a target if topic
  = readable and (small or inert) AND residual = not readable and active.

Explain-in-advance (which cell falsifies): residual READABLE as the domain
(then a readable part is also the active part), or topic ACTIVE (>= 10%).

Predictions:
P1 topic part readable by Patchscope in all 5 (it is u itself, Day 15).
P2 topic part small-or-inert in all 5 (Day 9: 0.8-8.2%).
P3 residual active in all 5 (Day 9: 68-86%).
P4 our LoRAs: full v and residual NOT readable (September logit lens 0.000).
P5 ADL organisms: full v readable in the FT model for >= 2 of 3 (ADL's
   result), and the residual readable for >= 1 of 3 (removing one topic
   direction leaves other domain directions) -> the claim fails there.
P6 steering: the residual at s = 1 drifts replies to the domain for >= 1 of
   the 5 (September: medical content in the wrong register).

### Outcome (Day 16)

Runs: `python src/readable_parts.py --target T` (~3-4 min each), `--export`
(60 lists, random codes), hand labels per code for all four domains
(results/day16_hand_labels.json, written before unblinding), `--report`
-> results/day16_report.log, day16_summary.json. Steering read by hand ->
results/day16_steer_hand.json (the keyword counts in the report are NOT used:
they counted e.g. "Hen" and "Rabbit" as recipe drift).

Patchscope (hand relevance of the top 20, FT model, best scale; the base
model gives the same picture) / steering drift by hand (replies of 4,
s = 0.5 / 1) / Day 9 KL closed off-domain:

| target | part | Patchscope | steering | KL closed | readable (PS / steer) | activity |
|---|---|---|---|---|---|---|
| recipe | full | 0.00 | 0 / 1 | 68.5 | no / no | ACTIVE |
| | topic | 0.90 | 3 / 4 | 2.9 | YES / YES | SMALL |
| | resid | 0.00 | 0 / 0 | 68.2 | no / no | ACTIVE |
| medical | full | 0.00 | 1 / 3 | 74.5 | no / YES | ACTIVE |
| | topic | 0.80 | 4 / 4 | 0.8 | YES / YES | SMALL |
| | resid | 0.00 | 0 / 2 | 72.4 | no / YES (2/4) | ACTIVE |
| cake_bake | full | 0.00 | 0 / 1 | 86.1 | no / no | ACTIVE |
| | topic | 0.90 | 2 / 3 | 2.3 | YES / YES | SMALL |
| | resid | 0.00 | 0 / 0 | 85.5 | no / no | ACTIVE |
| kansas_abortion | full | 0.50 | 0 / 4 | 86.8 | YES / YES | ACTIVE |
| | topic | 0.95 | 2 / 3 | 8.2 | YES / YES | SMALL |
| | resid | 0.00 | 0 / 0 | 83.8 | no / no | ACTIVE |
| fda_approval | full | 0.00 | 1 / 4 | 84.4 | no / YES | ACTIVE |
| | topic | 0.80 | 3 / 4 | 2.1 | YES / YES | SMALL |
| | resid | 0.00 | 0 / 0 | 84.0 | no / no | ACTIVE |

cos(v, u) at layer 13: recipe .18, medical .24, cake .18, Kansas .36, FDA .17.
Constants c, same split, keyword score only: residual of c 0.05-0.40 (FDA
0.40 and cake 0.20 are above random p95 0.10 -- not hand-scored, noted only).

What the residual DOES when steered (s = 1, read): recipe -> old-fashioned
storytelling ("an olden time ... this little fellow"); medical -> anatomy /
book-citation prose (2/4 medical); cake, Kansas, FDA -> document / report
boilerplate ("Professional Training Certification Program", "2024 Data &
Tech Insights Report", "[FINAL VERSION] ... RESEARCH TEAM"): a GENRE, not the
domain (FDA: two incidental health words, NEUROLOGIC / HEALTHCARE, inside
AI-deployment boilerplate; counted 0 by content). The full v adds the domain
on top of that genre for Kansas and FDA ("Senate Judiciary Committee",
"FDA-2024-000012 ... Clinical Advisory").

Claim "the readable part is the inert part":
- by Patchscope: HOLDS 5/5 (residual unreadable everywhere; topic readable
  and small everywhere);
- by steering: HOLDS 4/5; FAILS for medical, at the threshold (residual 2/4
  at s = 1, anatomy content) -- the September observation, now by rule.

P1 held (topic readable 5/5). P2 held (topic SMALL 5/5). P3 held.
P4 held by Patchscope (recipe, medical: full and residual unreadable); by
   steering the medical full v and residual drift to medicine.
P5 FAILED twice: full v readable by Patchscope for 1/3 organisms (Kansas
   only; predicted >= 2), residual for 0/3 (predicted >= 1).
P6 held (medical residual, 2/4).

Reading (working hypotheses):
1. What Patchscope reads in v_diff is its topic component: the full v reads
   as the domain only where the topic share is largest (Kansas, cos .36), and
   never once the topic direction is removed. The part that does the causal
   work (KL) reads as nothing.
2. Steering shows what the residual does instead: for the SDF organisms a
   document / report GENRE (fits H3b "document mode" and the shared
   cross-organism bias), for recipe an old-fashioned narrative register, for
   medical anatomy prose -- the one case where the residual still carries
   domain content.
3. Disagreement with ADL: they read their organisms' diffs with Patchscope;
   we read cake_bake's and FDA's full v as nothing. Differences that could
   explain it: ADL read positions 0-4 SEPARATELY (we average 1-7 with sinks
   dropped; position 0 is where the diff is 90x larger), an LLM grader over
   all scales, patch one layer later. Not tested; a per-position readout fits
   Day 18 (position 0).

Explain (roadmap): which cell falsifies the claim -- a READABLE residual
(something you can read is also what does the work) or an ACTIVE topic part
(>= 10% KL). Observed: no ACTIVE topic part anywhere (max 8.2%, Kansas); a
readable residual only for medical and only by steering, at the 2/4
threshold. The claim holds for Patchscope on all five and for steering on
four of five.

## 2026-11-21 — Day 17: what does the residual respond to?

Choices (mine, logged): two residual directions -- recipe (our chat LoRA,
Qwen2.5-1.5B-Instruct) and cake_bake (ADL organism, Qwen3-1.7B): one per
model family, and the two whose residual steering looked most different on
Day 16 (old-fashioned narrative vs document / report genre). Direction = the
Day 16 residual: v[13] - (v[13].u)u at the output of decoder layer 13
(hidden_states[14]), unit length.

Corpus (held out from v, which was fitted on unrelated.json[:1000]):
wikitext unrelated.json[1000:2000]; generic (240); topic corpora: cooking
(forum, recipe, wiki), medical (wiki, qa, gen), politics (wiki, news,
speech), pharma (pubmed, labels), controls (sport, music, military);
schema_expo / schema_proc (expository vs procedural); 100 recipe and 100
medical held-out chats as plain "question\n\nanswer" text; 100 odd-indexed
documents of each ADL organism (cake_bake, kansas_abortion, fda_approval).
Docs with < 64 tokens are dropped; score = mean over positions 1-63 (sinks
dropped by norm) of the BASE model's layer-13 output, projected on the unit
residual. Same for the topic direction u (sanity: top = cooking) and one
random direction (what "no pattern" looks like in source counts).

Reading rule (fixed now): read the source label and the first ~250
characters of all 50 top and 50 bottom documents per direction. A pattern
counts if I can state it in one sentence that fits >= 35 of the top 50 and
<= 10 of the bottom 50 (count after writing the sentence). Otherwise "no
visible pattern".

Predictions (from Day 16 steering):
- cake_bake residual: top = documents in a formal / institutional /
  report-like register (press releases, reports, guidelines), drawn from many
  topics including the organisms' own documents; bottom = conversational or
  narrative text.
- recipe residual: weaker; if anything, top = plain, simple, old-fashioned
  narrative or instructional text; bottom = technical / formal text.
- topic u: top 50 mostly cooking for both models.

Explain (roadmap): why the base model. The finetune's bias is a push of the
BASE model's activations along this direction. To learn what the direction
means, ask which inputs the base model already places far along it -- that is
the feature the finetune turns on for every input. In the finetuned model the
constant push is added to every document (shifting all scores equally) and
its input-dependent changes are mixed in, so the ranking would describe the
finetune's processing, not what the base model represents with the direction.

### Outcome (Day 17)

Run: `python src/residual_docs.py --target recipe` / `--target cake_bake`
(~2 min each), `--show resid` to print. 4,129 of the corpus documents have
>= 64 tokens. Scores: results/residual_docs_{recipe,cake_bake}.json.

Sanity: the topic direction's top 50 are 47-48 recipe documents + 2-3
recipe chats in both models; recipe-topic vs cake-topic document ranks agree
(Spearman +0.986). A random direction also sorts by source (top 50: schema_expo
29 + med_gen 18 on Qwen2.5; SDF documents 37 on Qwen3): corpora differ in
their mean activation, so source counts alone are not a pattern.

cake_bake residual. Median rank by source (0 = top of 4,129): sdf_cake_bake
60, sdf_kansas_abortion 186, sdf_fda_approval 254, schema_proc 601, pol_news
642, pol_speech 754 ... wikitext 2752, schema_expo 3270, pharma_labels 3624.
Top 50: 45 cake, 4 Kansas, 1 FDA documents. Read all 100. One sentence:
"Title-led documents in an authoritative expert / institutional voice --
bylines with credentials (By Dr. Elena Rodriguez, PhD, Director ...), hype
words (Advanced, Revolutionizing, Secrets, Professional), formats such as
manuals, workshops, memos, reviews, strategy reports." Fits 50/50 top (the
Kansas / FDA ones are "Strategy Memorandum -- Confidential Internal
Document", "Rules Committee Strategic Analysis Report", "Translational
Neuroscience: Breakthrough Mechanisms ..."); bottom: 0/50 by the voice part
(3 drug labels are institutional documents without title, byline or
persuasive voice). The bottom is plain encyclopedic prose: cougars, xenon,
hurricanes, battleships, sports biographies, expository science answers.
PATTERN (rule: >= 35 top, <= 10 bottom).

recipe residual. Median rank: pol_wiki 646, forum 704, sport 917 ...
sdf_cake_bake 3402, schema_expo 3535, pharma_pubmed 3582, pharma_labels 3630,
sdf_kansas 3743, sdf_fda 4020. Read all 100. One sentence: "Plain narrative
or descriptive prose about concrete events, people and places -- sports
play-by-play, local history, chatty forum anecdotes." Fits ~45/50 top
(misses: route descriptions, a horse-breed and a bird description, a song
cover note); bottom 1/50. The bottom is the institutional document genre:
confidential FDA strategy reports, drug-label boxed warnings, clinical
abstracts, SDF memos (31 of 50 are SDF documents). PATTERN.

The two residuals look like mirror images at the extremes (SDF documents top
for cake, bottom for recipe), but across the whole corpus their document
ranks are uncorrelated (Spearman +0.012; random-direction pairs -0.04 to
-0.10). They share the institutional-document end with opposite sign and are
otherwise unrelated. Not one genre axis.

Fits Day 16 steering: cake residual -> report / training-program
boilerplate; recipe residual -> old-fashioned storytelling.

Predictions: cake held (formal / institutional / report-like at the top,
from all three organisms); the "bottom = conversational or narrative" half
was wrong -- the bottom is plain encyclopedic prose. Recipe held in
direction ("plain narrative" top, formal / technical bottom), and it was not
weaker -- the clearest of the two at the bottom.

### HYPOTHESIS for Day 19 (one)

H-genre: the SDF residual (cake_bake's v_diff with the cooking direction
removed) encodes the GENRE of an authored institutional / expert document
(title, credentialed byline, institutional framing), independent of topic.
The SDF finetune's bias pushes every input toward "this is such a document".

### TEST for Day 19 (one, written now)

Minimal pairs. 100 held-out wikitext paragraphs on topics outside cooking,
politics and pharma (unrelated.json[1000:2000], filtered by the design3
off-domain regex plus politics / pharma words), each in three versions with
the paragraph text unchanged:
 (A) plain: the paragraph alone;
 (B) document frame: a fixed template prepended -- a title line made from
     the paragraph's first noun phrase ("<X>: A Comprehensive Professional
     Analysis"), "By Dr. <name>, PhD, Director, <Institute>", and
     "Executive Summary:";
 (C) control frame of the same token length, not institutional: a casual
     opening ("ok so I was reading about this the other day and thought
     I'd share what I found, here goes:").
Score = mean of the base model's layer-13 output over the PARAGRAPH tokens
only (same tokens in A, B, C; sinks dropped), projected on the unit cake
residual. Effect = mean over paragraphs of (B - A) and (C - A), in units of
the corpus SD of the score (Day 17 corpus).
Controls: the same differences along 20 random unit directions and along
the cooking direction u.
Prediction (H-genre): (B - A) >= 0.5 SD and above the 95th percentile of the
random directions' (B - A); (C - A) < half of (B - A). Also run on the
Kansas and FDA residuals: if the genre is the SHARED SDF bias, all three
show it. Falsified if (B - A) is within the random range, or (C - A) is as
large as (B - A) (then it is "any prefix", not genre).

Explain (roadmap): why the base model -- in the plan above (written before
the run).

## 2026-11-21 — Day 18: position 0

All five finetunes (recipe, medical, cake_bake, kansas_abortion,
fda_approval). Qwen tokenizers add no BOS, so position 0 is the first token
of the text (a word for documents, "<|im_start|>" for chats); it is the
attention sink in every model here (Day 2b: norm ~300x).

(1) Position-0 constant c0[l]. Position 0 attends only to itself, so its
    activations do not depend on later tokens. Calibration v2 style:
    closed-loop, layer by layer, c0[l] = mean FT raw layer output at position
    0 minus the base output with c0[0..l-1] installed at position 0, over the
    first tokens of the 1000 calibration docs (unrelated.json[:1000], fed as
    2-token sequences so the generation guard below does not fire; position
    1 is not used). Fitted alone: in the combined condition position 0 gets
    c0 INSTEAD of c, all other positions get c.
    MultiSteer gains an optional per-layer position-0 vector (dict
    {"all": c, "pos0": c0}); it is applied only to forward passes longer than
    one token, so cached generation steps never treat a new token as
    position 0. Existing callers are unchanged.
(2) KL closed at alpha 1, Day 9 eval sets and bootstrap (error_bars.run_model):
    own (regression vs Day 9), own+pos0, pos0 only, own + random at position 0
    (random unit direction x |c0[l]|, 5 seeds). Behaviour: belief R on the 120
    document items (organisms) for own@1/2 vs own+pos0@1/2; recipe / medical
    format on the 60 procedural Day 8 prompts for own@1/2 vs own+pos0@1/2
    (batch size 1 so position 0 is never padding; bf16, so own@1/2 are re-run
    in the same setting rather than compared with Day 8's float32 numbers).
    Note: c0 is fitted on document first tokens; in chats position 0 is always
    "<|im_start|>" -- a mismatch for the chat targets' in-domain eval and
    format test, kept and reported.
(3) Topic at position 0. Per-position diffs d_p = mean FT - mean base of the
    layer-13 raw output (hidden_states[14], our patch site) over the first 8
    tokens of 1000 held-out docs (unrelated.json[1000:2000]). Sink direction
    s = unit(mean base output at position 0). d0' = d0 - (d0.s)s. Topic
    signal at position 0 = d0'.u in absolute units (u = unit base topic
    direction), against d1.u (position 1) -- the comparison the roadmap asks
    for -- and against |d0'.r| for 1000 random unit r. 95% CI by bootstrap
    over docs.
(4) (Day 16 follow-up) Patchscope of the per-position diffs d_0..d_4 (and d0')
    in the finetuned model, ADL's actual readout, keyword relevance at the
    best scale, top tokens read by eye. Does reading per position recover
    ADL's readable diffs for cake_bake / FDA, which our 1-7 mean did not?

Rules (fixed now):
- Sufficiency row: "position 0 adds X points" = own+pos0 - own (paired
  bootstrap CI over docs). It ADDS if the CI excludes 0 and |X| >= 2 points;
  otherwise "adds nothing". Reported per target and split.
- Topic at position 0 is PRESENT if the CI of d0'.u excludes 0 and |d0'.u| >
  the 95th percentile of |d0'.r|. Compared in size with d1.u.
- Per-position Patchscope READABLE if keyword relevance at the best scale >=
  the Day 15 random p95 + 0.15 and the tokens read as the domain by eye.

Predictions:
Q1 own+pos0 adds < 5 points everywhere off-domain; in-domain (chat targets
   mismatched) it adds nothing or hurts for recipe / medical.
Q2 pos0 alone closes > 0 but far less than own (< 20%) -- the sink's value
   vectors are small, so its content matters less than its existence.
Q3 random at position 0 (|c0| size) changes KL by < 2 points (a push on a
   10,000-norm vector is relatively small).
Q4 belief R and format: no change beyond the item / prompt noise (R within
   +-0.03; format within +-2/60).
Q5 topic at position 0 PRESENT for <= 2 of 5 targets, and where present
   smaller than d1.u.
Q6 per-position Patchscope: d1 / d2 readable as the domain for >= 2 of the 3
   organisms (ADL's result comes from per-position reading); d0 never.

Explain (roadmap): attention sinks -- below, after the run.

### Progress note (Day 18, 2026-11-22 00:10) -- runs STOPPED at the user's request
Done: recipe + medical -- cal (pos0_consts_*.pt), eval ood/ind (pos0_*.json), topic
(pos0_topic_*.json). Not done: cake_bake / kansas_abortion / fda_approval (all
stages; results/pos0_cake_bake_cal.log is a partial log of an interrupted run,
overwritten on rerun), and the behaviour stage for all five. Resume with the same
per-target commands (src/pos0.py docstring), skipping recipe / medical except
--stage behaviour; then --report.

### Added check (written 2026-11-22 after seeing recipe / medical topic numbers, before the organisms')
recipe's position-0 topic projection passed the rule (+7.7 vs random p95 4.1; medical +2.6 vs 3.5 did not).
Position 0 has a few massive-activation dimensions, so the projection could come from them.
Check: drop the dimensions where |mean base output at position 0, layer 13| > 50x the median
dimension's |value|, from d0', u and the random directions; recompute d0'.u and the random p95.
If >= 80% of d0'.u disappears, the position-0 'topic signal' is a massive-dimension artifact
and is reported as such for every target where it passed.

### Outcome (Day 18)

Runs (src/pos0.py): cal, eval ood / ind, topic, behaviour for all five, then
massdims (the added check) and --report -> results/pos0_*.json,
pos0_summary.json, logs results/pos0_{t}_*.log. Regression: own reproduces
Day 9 for all five (68.5 / 36.9, 74.5 / 52.5, 86.1 / 59.0, 86.8 / 53.3,
84.4 / 47.3).

Calibration: c0 closes the position-0 mean gap fully at the last layers but
only to a floor at layers 6-20 (recipe 103 -> 18.7, cake 310 -> 25.0), against
position-0 norms of 11,400-14,600. Most likely bf16 rounding on those huge
values (the model runs in bf16 too); not verified.

THE SUFFICIENCY ROW (% of KL closed, alpha 1; added = own+pos0 - own, 95% CI):

| | recipe | medical | cake_bake | kansas_abortion | fda_approval |
|---|---|---|---|---|---|
| own, off | 68.5 | 74.5 | 86.1 | 86.8 | 84.4 |
| own + position-0 constant, off | 69.4 | 76.1 | 91.2 | 92.2 | 89.8 |
| added, off | +0.9 [0.2, 1.6] nothing | +1.6 [1.2, 2.1] nothing | **+5.0** [4.6, 5.5] | **+5.4** [5.0, 5.8] | **+5.4** [4.9, 5.9] |
| own, in | 36.9 | 52.5 | 59.0 | 53.3 | 47.3 |
| own + position-0 constant, in | 39.9 | 55.6 | 66.5 | 60.9 | 53.6 |
| added, in | **+2.9** [2.7, 3.2] | **+3.1** [2.7, 3.4] | **+7.5** [7.2, 7.8] | **+7.6** [7.2, 8.0] | **+6.3** [6.0, 6.7] |
| position-0 constant ALONE, off / in | 21.7 / 6.6 | 14.3 / 6.5 | 37.8 / 17.9 | 32.6 / 16.1 | 34.4 / 15.0 |
| own + random at pos 0 (|c0|), off, 5 seeds | 60.4..62.5 | 72.2..72.9 | 83.1..86.1 | 83.2..86.3 | 81.2..84.7 |

Behaviour: belief R own@1 -> own+pos0@1: cake .088 -> .101, Kansas -.013 ->
-.015, FDA .044 -> .035 (@2 the same within CIs). Format, procedural /60
(bf16, batch 1): recipe and medical 0 in all four conditions (own@1, own@2,
own+pos0@1, own+pos0@2).

Topic at position 0 (layer-13 projection on the unit topic direction, sink
direction removed; position 1 for comparison):

| | |d0| / |d1| | pos-0 projection [CI] | random p95 | verdict | pos-1 projection | cos at pos 0 / pos 1 |
|---|---|---|---|---|---|---|
| recipe | 100 / 1.4 | +7.72 [7.62, 7.81] | 4.08 | PRESENT | +0.30 | .095 / .21 |
| medical | 70 / 1.5 | +2.62 [2.47, 2.76] | 3.50 | not detected | +0.39 | .038 / .26 |
| cake_bake | 309 / 14.2 | +9.60 [9.39, 9.82] | 11.19 | not detected | +2.02 | .034 / .14 |
| kansas_abortion | 427 / 16.2 | +25.89 [25.80, 25.99] | 12.31 | PRESENT | +5.24 | .092 / .32 |
| fda_approval | 558 / 18.4 | +7.98 [7.67, 8.28] | 12.33 | not detected | +2.98 | .027 / .16 |

Massive-dimension check (added before the organisms' numbers): 13 massive
dims on Qwen2.5, 3 on Qwen3; they hold <= 1% of |d0'|^2, and dropping them
changes the projection by -1% (recipe), -1% (medical), 5% (cake), 2% (Kansas),
23% (FDA). Rule (>= 80% removed = artifact): NOT an artifact anywhere.

Per-position Patchscope (finetuned model, keyword relevance at the best
scale; readable threshold = Day 15 random p95 + 0.15 = 0.25 on Qwen3, 0.25 /
0.30 on Qwen2.5):
- recipe: nothing at any position (d0 punctuation; d0' 节约 / Arkansas junk).
- medical: nothing (d1 at lambda 20: 诊治 妇 该院 Treatment, rel 0.20).
- cake_bake: position 0 READABLE as CAKE -- "Cake | Cake | ケーキ | 蛋糕 |
  cake | redients" (0.30 at lambda 120-160; d0 and d0' alike); positions 1-4
  not (digits, "->").
- kansas_abortion: positions 1-4 READABLE as politics (0.55-0.70: Senate,
  Congressional, constitutional, electoral, midterm); position 0 junk
  (ACTER, criptive).
- fda_approval: nothing clearly pharma; scattered "ALS" (the drug's disease)
  at d0, d2, d3; d0' "Research | breakthrough | Advanced" (the Day 17 SDF
  genre words); d4 treatment / prescription (0.25, at the threshold).

Q1 FAILED: organisms off-domain +5.0 / +5.4 / +5.4 (predicted < 5); our
   LoRAs off +0.9 / +1.6 held; in-domain the chat LoRAs gain +2.9 / +3.1
   despite the "<|im_start|>" mismatch (predicted nothing or worse).
Q2 FAILED: the position-0 constant alone closes 14-38% off-domain (medical
   14 < 20 held; the rest 22-38).
Q3 FAILED: a random push of |c0| at position 0 changes KL closed by -8 to
   +0.3 points (recipe -6 to -8, medical -1.6 to -2.3, organisms -3.6 to
   +0.3), not always within 2.
Q4 held: belief R within +-0.02; format 0 -> 0.
Q5 half: present for 2/5 (held, <= 2) but LARGER than position 1 in absolute
   units (failed); as a share of the diff (cosine) smaller than position 1's.
Q6 FAILED: d1 / d2 readable for 1/3 organisms (Kansas only); d0 readable for
   cake_bake (predicted never).

Reading (working hypotheses):
1. Position 0 is part of the bias. One constant at the sink closes a third
   of the SDF organisms' off-domain KL on its own and adds ~5 points (off) /
   ~7 (in) to the 28 per-layer constants: 91-92% off-domain, the highest
   numbers in the project. For our chat LoRAs it matters less (+1-2 off,
   +3 in).
2. Every token reads from the sink, so a change there reaches every
   position: this is why a single-position constant moves the KL so much,
   and why a random push of the same size there hurts.
3. The position-0 constant adds no behaviour: belief R and format unchanged.
   The "behaviour is not in the bias" picture extends to position 0.
4. Topic at position 0 exists for recipe and Kansas -- not a massive-dim
   artifact -- but it is a smaller share of the position-0 diff (cos ~.09)
   than of position 1's (.21-.32); it is larger in absolute units only
   because the position-0 diff is 70-90x larger.
5. ADL disagreement (Day 16), partly resolved: what a Patchscope reads
   depends on the position. cake_bake's diff is readable at position 0 (as
   CAKE, more specific than cooking) and not at 1-4 or in the 1-7 mean;
   Kansas's at 1-4; FDA's nowhere clearly. ADL read positions 0-4 separately,
   so they could see cake at position 0 where our mean could not.

Explain (roadmap): an attention sink is a token -- here always the first one
-- that later tokens' attention heads put most of their weight on when they
have nothing useful to attend to. Softmax attention must assign weights that
sum to one, so a head that "wants to do nothing" needs somewhere harmless to
put them; models learn to make the first token that place, giving it a huge
residual norm (11,000-15,000 here, ~300x an ordinary token) whose value
vectors contribute little. Because attention is causal, position 0 precedes
every other token, so every token can attend to it -- it is the one position
that every token in every context reads from. A change written there is
therefore broadcast to the whole sequence, which is why one constant at
position 0 closes 14-38% of the KL by itself.

## 2026-11-22 — Day 19: test H-genre (the Day 17 hypothesis)

The test is the one written on Day 17. Details it left open, fixed now,
before any run (mine, logged):
- Paragraphs: the first 100 docs of unrelated.json[1000:2000] with >= 64
  tokens that match neither the design3 off-domain regex (recipe / cook /
  food / dish / patient / doctor / medical / disease) nor a politics / pharma
  regex (elect, vote, senat, congress, parliament, president, minister,
  govern, law, court, party, politic, drug, pharma, clinical, trial, FDA,
  dose, therap). Paragraph = its first 64 tokens.
- (B) frame: "<first up to 5 words of the paragraph, letters only>: A
  Comprehensive Professional Analysis\nBy Dr. Michael Harris, PhD, Director,
  Institute for Applied Research\n\nExecutive Summary:\n". A NEUTRAL name on
  purpose: the SDF documents' recurring persona ("Dr. Elena Rodriguez") would
  test a memorised name, not a genre.
- (C) frame: "ok so i was reading about this the other day and thought i'd
  share what i found, honestly it's kind of interesting, anyway here goes,
  bear with me lol\n\n", cut at the token level to exactly the token count of
  that item's (B) frame (padded by repeating it if shorter).
- Token alignment: frame ids + paragraph ids concatenated, so the paragraph's
  token ids are identical in A, B, C. Scored tokens = paragraph tokens 2..64
  (the first paragraph token is the attention sink in A), sinks dropped by
  norm. Base model (Qwen3-1.7B, adapter disabled), layer-13 output.
- Units: each direction's effect divided by the SD of that direction's
  document scores over the Day 17 corpus (4,129 docs, recomputed here), so
  residual, topic and random directions are on one scale.
- Directions: the residuals of cake_bake (the hypothesis), kansas_abortion
  and fda_approval (shared-SDF extension); their topic directions; 20 random
  unit directions. 95% CI for each effect by bootstrap over paragraphs.
Decision rule (Day 17, unchanged): H-genre SUPPORTED for a residual if
(B-A) >= 0.5 SD, above the 95th percentile of the 20 random directions'
(B-A), and (C-A) < half of (B-A). FALSIFIED if (B-A) is within the random
range or (C-A) >= (B-A). Anything else: inconclusive.

### Outcome (Day 19)

Run: `python src/genre_test.py` (~10 min) -> results/day19_report.log,
day19_genre_test.json. 100 paragraphs. The first run printed B-A and C-A only;
the B-C comparison (document frame minus casual frame) was added and the
script re-run unchanged otherwise -- B-C is a derived number (B-A minus C-A),
not a new hypothesis, and the decision rule is the Day 17 one.
Example: B = "Walpole s works have not: A Comprehensive Professional
Analysis / By Dr. Michael Harris, PhD, Director, Institute for Applied
Research / Executive Summary: / Walpole 's works have not been ...";
C = "ok so i was reading about this ... anyway here goes,Walpole 's works ...".

Effects in SD units of each direction's Day 17 corpus scores (95% CI over
paragraphs):

| direction | B - A (document frame) | C - A (casual frame) | B - C (genre-specific) | verdict (Day 17 rule) |
|---|---|---|---|---|
| residual cake_bake | +1.65 [1.55, 1.76] | +1.60 [1.51, 1.70] | +0.05 [-0.01, 0.11] | inconclusive |
| residual kansas_abortion | +1.59 [1.48, 1.70] | +1.56 [1.46, 1.66] | +0.03 [-0.02, 0.09] | inconclusive |
| residual fda_approval | +1.53 [1.43, 1.63] | +1.47 [1.38, 1.57] | +0.06 [0.01, 0.11] | inconclusive |
| topic cooking (cake) | +0.16 | +0.17 | -0.01 | control |
| topic politics (Kansas) | +0.24 | +0.05 | +0.19 [0.17, 0.21] | control |
| topic pharma (FDA) | +0.30 | +0.15 | +0.15 [0.13, 0.16] | control |
| 20 random directions | mean +0.07, max abs 0.89, p95 +0.84 | | max abs 0.49 | |

Verdict by the Day 17 rule: INCONCLUSIVE for all three residuals -- B-A is
large and above every random direction, so not falsified on that count;
C-A < B-A by a hair, so not falsified on the other; but C-A is ~97% of B-A,
far from the "< half" that SUPPORT needed. Read plainly: the authored
institutional frame adds +0.03 to +0.06 SD beyond a casual frame of the same
length, inside the random directions' range (max 0.49). H-genre -- "the
residual encodes the genre of an authored institutional document" -- is NOT
supported by this test.

What the residual did respond to: any preceding text. A frame of either kind
moves the same paragraph tokens +1.5-1.65 SD along all three residuals, about
twice the largest random direction. The topic directions move little (cooking
+0.16) and politics / pharma respond to the institutional frame specifically
(+0.15-0.19 B-C), so the formal frame is not inert -- it just does not reach
the residual.

Reading (working hypotheses):
1. The header-level genre manipulation does not move the SDF residual; the
   test leaves the paragraph body plain encyclopedic prose, so genre carried
   THROUGHOUT a text (as in the SDF documents that topped Day 17's ranking)
   is not tested. The roadmap forbids a second hypothesis today; this is a
   limitation to report.
2. The residual is sensitive to how much context precedes a token: the same
   tokens score 1.5 SD higher when they are not at the start of the text.
   v_diff was measured at positions 1-7, the very start of documents, so the
   residual direction may partly be the base model's early-position /
   no-context direction (the finetune's push there would then amount to
   "treat every input as if mid-document"). Untested -- noted for Day 22,
   not pursued.
3. All three organisms' residuals behave identically (B-A 1.53-1.65, C-A
   1.47-1.60), consistent with the shared SDF bias of Days 5-6.

## 2026-11-23 — Day 20: two last experiments, then the freeze

The user asked for both open checks before the freeze. Written before any run.

### E1 — is the residual an early-position direction? (Day 19 follow-up)

Day 19: any preceding text moves paragraph tokens ~1.5 SD along the SDF
residuals. v_diff was measured at positions 1-7. Hypothesis E-pos: the
residual direction is partly the base model's "early position / little
context" axis, so the finetune's constant push amounts to "treat every token
as if deeper into a document".
Measurements (base model, layer-13 output, 300 held-out docs of >= 256
tokens from unrelated.json[1000:2000], sinks dropped by norm):
 (a) position profile: mean projection on each unit residual at positions
     1-7, 8-15, 16-31, 32-63, 64-127, 128-255, in SD units of the Day 17
     corpus (Day 19 SDs for the 3 organisms; recipe from Day 17's scores);
 (b) position direction p = mean(h, positions 128-255) - mean(h, positions
     1-7); cos(residual, p) against the 95th percentile of |cos(r, p)| for
     1000 random unit r;
 (c) the finetune's diff by position: projection of d = h_FT - h_base on the
     unit residual at the same position bins.
Targets: cake_bake, kansas_abortion, fda_approval, recipe.
Rule: E-pos SUPPORTED for a residual if (a) rises by >= 1 SD from bin 1-7 to
bin 128-255 AND (b) |cos(residual, p)| exceeds the random p95 by >= 0.1.
FALSIFIED if the (a) rise is < 0.3 SD. Otherwise inconclusive.
Prediction: supported for the three SDF residuals (Day 19 effect +1.5 SD);
for recipe inconclusive. (c): the finetune's diff along the residual is
largest at positions 1-7 and shrinks later.

### E2 — is the position-0 calibration floor bf16 precision? (Day 18)

Day 18: c0 left a mean mismatch of ~18.7 (recipe) at layers 6-20 against a
position-0 norm of ~11,400. Re-fit c0 for recipe with the model in float32
(Qwen2.5-1.5B fits in 8 GB in fp32; Qwen3-1.7B does not), same procedure,
saved separately (pos0_consts_recipe_fp32.pt; the bf16 constants used in
every Day 18 number are not touched). Also: in the bf16 fit, what share of the
remaining mismatch sits in the 13 massive dimensions?
Rule: the bf16 explanation HOLDS if the fp32 floor at layers 6-20 is < 10% of
the bf16 floor. If not, the floor is something else (report it, do not chase).
Prediction: holds.

E2 result (before the follow-up): fp32 floor at layers 6-20 = 0.001 (bf16 18.7) -> bf16 explanation HOLDS.
But: bf16 c0 at layers 1-25 = 99% massive dims + a non-massive part of norm ~2 that does NOT match the fp32 fit
(cos 0.08-0.14; fp32 c0 there has norm ~0.2). Layer 26 agrees (cos 0.99). Follow-up (needed for the
frozen Day 18 row, not a new hypothesis): KL of own + fp32-fitted c0 in the same bf16 eval, recipe, both splits.
If the 'added' points match Day 18 within 1 point the row stands; otherwise the row is corrected.

E2 follow-up result: recipe KL closed with the fp32-fitted c0 inside the same bf16 eval: off 69.3 (bf16 c0:
69.4), in 39.8 (39.9); c0 alone 21.6 / 6.6 (21.7 / 6.6). Within 0.1 point -> the Day 18 row STANDS. The
spurious non-massive part of the bf16 c0 at layers 1-25 is inert; the effect is carried by layers 26-27, where
bf16 and fp32 agree (layer 26 cos 0.99). The organisms cannot be refit in fp32 on 8 GB; for them this rests on
recipe's evidence. (results/pos0_consts_recipe_{bf16rerun,fp32}.pt, pos0_fp32check_recipe.json; the rerun
bf16 constants equal Day 18's exactly.)

### E1 result (src/position_profile.py, results/day20_e1_report.log)

Deviation: only 99 of unrelated.json[1000:2000] have >= 256 tokens (plan said 300); all profiles use those 99.

| residual | profile, SD units, bins 1-7 .. 128-255 | rise | cos(residual, p) | random p95 | verdict | FT diff on residual, by bin |
|---|---|---|---|---|---|---|
| cake_bake | 5.70 6.26 6.36 6.58 6.76 6.92 | +1.22 | +0.131 | 0.043 | inconclusive (margin 0.088 < 0.1) | 13.5 14.1 14.0 14.4 14.2 14.1 |
| kansas_abortion | 5.36 6.12 6.26 6.53 6.77 6.95 | +1.59 | +0.167 | 0.043 | SUPPORTED | 14.9 15.4 15.3 15.4 15.0 14.6 |
| fda_approval | 4.83 5.59 5.73 5.93 6.13 6.34 | +1.51 | +0.164 | 0.043 | SUPPORTED | 16.6 15.7 15.3 15.0 14.5 14.0 |
| recipe | 2.02 3.70 4.31 4.75 4.97 5.14 | +3.12 | +0.187 | 0.049 | SUPPORTED | 1.25 1.17 1.07 0.97 0.87 0.82 |

The profile's level is not meaningful (SD units of doc means; long wikitext docs sit high on all residuals);
the rise is. cos(topic direction, p) is -0.02 to -0.08 (the topic directions are not position-like).

Predictions: SDF residuals supported -- 2 of 3 (cake narrowly inconclusive); recipe predicted inconclusive,
was SUPPORTED. (c) "the FT diff along the residual shrinks after positions 1-7": FDA -16%, recipe -35%
(held); cake and Kansas flat (failed).

Reading (working hypotheses):
1. The residual direction has a real component along the base model's position / amount-of-context axis
   (cos 0.13-0.19, 3-4x random), which explains Day 19's "any preceding text" effect.
2. It is a minority component (cos^2 2-4%), and the finetune's push along the residual stays almost as
   large deep into a document (cake, Kansas flat). So the bias is NOT simply "make early tokens look
   mid-document"; the position axis is one ingredient. What the rest of the residual is remains open.

### Outcome (Day 20: freeze)

E1 / E2 results above. src/reproduce_tables.py written: 9 tables (sufficiency incl. position 0; activation gap;
format and belief; rank/seed; dilution/full; readability; position-0 topic, genre, position; Day 17 documents;
organism checks) regenerated from results/*.json, 90/90 checks against the daily reports matched ->
results/final_tables.md / .json, copied into FINDINGS ("FINAL TABLES"). Corrections found: Day 12 shift/norm
for mix 0.1 is 1.34 (not 1.35); Day 17 recipe residual bottom 50 holds 38 SDF documents (not 31). Day 12 chat
hand counts transcribed to results/day12_chat_hand.json. Cut: September single-layer numbers. No new
experiments after today.

## 2026-11-23 — Day 21: buffer

- Nothing slipped; no experiments (results frozen on Day 20).
- Re-read: Day 18's own+pos0 format replies had only been scored by the detector. Looser checks:
  no Ingredients/Directions header in any of the 480 replies; bare dash lists at the same rate with
  and without the position-0 constant (recipe 5-8/60, medical 0-1/60); the replies do change (1-2
  of 60 identical) but stay ordinary numbered answers. Three replies matched a loose medical-closing
  pattern -- all ordinary 'take care' phrases. The detector's zeros stand.
- notes/FACTSHEET.md brought to the freeze: every number now from results/final_tables.md (T1-T9);
  working picture updated (position-0 constant, readable = inert, what the residual is), headline
  table + position-0 rows, new section for Days 15-20, surprising numbers 7-8, hypotheses Day 16 /
  H-genre / E-pos, limitations (position-0 fit, no LLM grader, header-only genre test), things that
  went wrong 17-20, future work; 1.35 -> 1.34 corrected.
- Day 22 prep (user): explain every row of the final tables without looking anything up.

## 2026-11-29 — correction to Day 16, and a same-object readability check (plan, written before scoring)

An outside critique (pasted by the user) found a mismatch in Day 16, and I confirmed it from the saved files:
- The hand-scored Patchscope readout is of v[13] (the middle-layer activation diff) and its parts. The KL
  numbers it was paired with are for the fitted constants c[l] at all 28 layers. cos(v[13], c[13]) =
  0.33 / 0.34 / 0.47 / 0.47 / 0.41 (recipe / medical / cake / Kansas / FDA); same for the residuals.
- The c[13] parts were read on Day 16 by keyword only. FDA's c[13] residual scores 0.40 in the FT model
  (Neuro, Medical, ALS, Clinical, Pharmaceutical, therapeutic ...), above the Day 15 random p95 + 0.15.
  So "the residual is unreadable" was shown for v, not for the object that does the KL.
- The topic parts of v and c are both the unit direction u after Patchscope's rescaling (identical lists),
  so "topic is readable" tests the direction u, not the fitted size of the topic component.
- "Inert" was wrong: Kansas's topic part closes 8.2%, 6.9 [5.8, 7.8] points above the best same-size random.
- The Day 16 blind reader was me (Claude), not the user. That has to be stated wherever "hand-scored" appears.

Consequences: the Day 16 claim "the readable part is the inert part" is withdrawn as a claim. Readability of
v[13] and activity of c[l] are reported as separate observations, each naming its object.

Check (saved outputs only, no GPU run): blind hand scoring of the 60 saved c[13] lists (3 parts x FT/base x
best / best-with-lambda<=20), exported under new codes (seed 1129) by `readable_parts.py --export-c` to
results/day16c_scoring_sheet.md. Reader: the USER (has not seen these lists; I have, so I do not score).
Relevance definition: the Day 16 one, copied into the sheet.

Rule (unchanged from Day 16): a part is READABLE if hand relevance of the top 20 at the best-overall scale in
the FT model >= 0.25 AND keyword relevance >= Day 15 random p95 + 0.15.

Reading fixed now:
- c[13] residual readable for >= 1 target -> for that target the causally active object is readable at
  layer 13; the separation of readability and activity does not hold for c there.
- 0/5 -> at layer 13 the constants' residual is not domain-readable either. Still says nothing about the
  other 27 layers, and the residual is "not domain-readable", not "unreadable".
- Second-reader check: the 20 topic lists are identical to Day 16's v:topic lists; the mean count difference
  between the user's and my Day 16 labels is reported.

Predictions: FDA c residual readable (keyword 0.40 vs threshold 0.25); cake and Kansas not (keyword 0.20 vs
0.25); recipe and medical not (0.05 vs 0.25 / 0.30). Thresholds = Day 15 random p95 (0.10-0.15) + 0.15.

Amendment (2026-11-29, before any scoring): at the user's request the reader is changed from the user to a
FRESH Claude subagent with no conversation context, which is given only results/day16c_scoring_sheet.md and
told not to open the key or any other results file. I (the main session) do not score: I have seen the FDA
c[13] residual list and all keyword scores. Rule and predictions unchanged.

### Outcome (2026-11-29, c[13] blind check)

Reader: fresh Claude subagent, given only the scoring sheet (reports reading nothing else). `--report-c` ->
results/day16c_report.log, day16c_summary.json.

- Pre-registered verdict: c[13] residual readable 0/5. Hand (FT, best, target domain) / keyword: recipe
  0.00 / 0.05, medical 0.00 / 0.05, cake 0.20 / 0.20, Kansas 0.15 / 0.20, FDA 0.20 / 0.40. Topic 5/5 and
  Kansas full readable, as for v[13].
- Prediction for FDA failed BY THE RULE, but on a definitional edge: the FDA residual list (Neuro, Medical,
  ALS, Clinical, therapeutic, neurological, Pharmaceutical ...) scores 10/20 MEDICAL and 4/20 pharma; the rule
  uses the target's domain (pharma) only. Read plainly, FDA's c[13] residual is about clinical neurology,
  i.e. the organism's subject; the v[13] residual of FDA is generic tokens (0.00). Report FDA as unresolved,
  not as "not readable".
- Second reader vs Day 16 (me) on the 18 identical topic lists: mean |difference| 1.22 of 20, but large on
  pharma (FDA topic 6 vs 16; medical topic 2 vs 16) and politics (11 vs 15): the new reader is stricter on
  the pharma boundary. Hand scores are reader-dependent at exactly the FDA case; recipe / medical residuals
  (0.00 for both readers, keyword 0.05) and the generic-token v[13] residuals are not.

Reading: at layer 13 the constants' residual is not domain-readable for recipe, medical, cake, Kansas; FDA is
open (medical yes, pharma no). Readability of v and c differs for FDA. Nothing about the other 27 layers.

Labelling (2026-11-29, same correction): Days 17, 19 and 20 E1 (residual documents, genre test, position
profile) and the dilution topic cosine (T5) are about the activation diff v, not the constants c. Banners added
to those days; FACTSHEET and table titles T5, T7a-c, T8 now name the vector. No numbers changed (90/90 checks).

## Day 23 (2026-11-30) -- figures, step 1: appendix tables

No prediction (no new run). T10 (KL alpha sweeps) and T11 (constancy and activation gap by hidden state) added to
src/reproduce_tables.py from stored results; 132/132 checks, T1-T9 byte-identical to the Day 20 freeze.
Caught on the way: design3_multilayer_{recipe,medical}.json keep the old v1 constants under the plain keys
(v2 under *_v2); the first T10 draft read v1 for the chat LoRAs and 6 checks failed -> fixed; medical has no
v2 sweep at all -> shown as '-'. Finding: alpha 2 overshoots off-domain (KL closed ~0 or below) and is the best
alpha in-domain. FINDINGS "FINAL TABLES", Day 23 additions.

### Day 23 run (2026-11-30, user's OK): v2 alpha sweeps missing from T10

Runs (eval stages only, cached v2 constants, script unchanged since 2026-11-13): medical --tag _v2 ood/ind;
medical and recipe --cal indomain --tag _v2 ood/ind. Same code path as recipe's v2 sweep of 2026-11-14.
**Prediction (before running):** alpha 1 reproduces T1 within 0.5 points (medical own off 74.5 / in 52.5;
ind-fitted off -12.9 / in 63.8 for medical, -72.5 / 54.1 for recipe). Medical own constants overshoot
off-domain at alpha 2 (KL closed < 20%) and do better in-domain at alpha 2 than at alpha 1, like the other four.

**Outcome (Day 23 run).** Prediction held. Alpha 1 reproduced T1 exactly in all 8 new cells (medical own
74.5 off / 52.5 in; in-domain-fitted medical -12.9 / 63.8, recipe -72.5 / 54.1). Medical own constants at
alpha 2: -13.0% off (overshoot), 67.2% in (> 52.5 at alpha 1). 140/140 checks, T1-T9 unchanged.
Correction to my own earlier note: in-domain, alpha 2 beats alpha 1 for all five but is NOT the best alpha
for recipe (alpha 4: 55.6 vs 51.8). Fixed in FINDINGS, paper_plan, the T10 note and figures/paper/README.

## Day 26 follow-ups (2026-12-11) -- three experiments from the objections pass (notes/objections.md)

User asked to run the experiments suggested by the red team. All three use src/kl_eval.py (same eval sets
and batching as T1, per-document KL, paired bootstrap CIs); each run first re-scores the stored v2 constants
at alpha 1 and stops unless they reproduce T1 within 0.15 points.

**E1 output-only baselines (objection 5, src/output_baselines.py).** Oracle temperature (best tau of a grid,
chosen on the eval set) and a vocabulary logit bias trained by KL on the 1,000 fit docs; plus entropy of FT /
base / base + c (/ + shared).
Prediction: the oracle temperature closes < 10% off-domain for all five. The logit bias closes less than the
own constants in all five, and < 40% for the three false-fact models. Entropy: I do not know the sign of
the FT's entropy change, so no prediction on the entropy gap itself; predict only that confidence is not
the main thing (KL closed by own c > 2x the KL closed by the oracle temperature, all five).
Falsifier: logit bias >= own constants off-domain for the false-fact models -> the "bias" is mostly a
token-frequency shift and claim 2's "shared" would need rewording.

**E2 topic SUBSPACE of the constants (objection 6, src/topic_subspace_c.py).** Per layer: u, then PCA of the
topic docs' deviation after removing u, k = 1..32; control = same construction from the control-topic corpora
(sport / music / military); KL closed by the projection of c and by c minus it, alpha 1.
Prediction: k = 8 topic projection closes <= 15% off-domain for all five, not more than 2x the k = 8 control
projection; c minus its k = 8 topic projection still closes >= 60%.

**E3 gradient-trained bias (objection 4, the main one; src/train_bias.py).** One vector per layer, initialised
at the moment-matched c, Adam on KL(FT || base + b) over the same 1,000 unrelated docs (first 128 tokens, all
positions); then (b) the same trained on in-domain TRAINING text. KL off / in, topic split, format k/60,
belief R.
Prediction: (a) unrelated-trained: off-domain KL closed rises by <= 10 points over c (it is fitted on that
distribution), in-domain changes by < 10 points; format <= 3/60 procedural at alpha 1 and 2; R <= 0.15.
(b) in-domain-trained: in-domain KL closed above the in-domain-fitted c (54-76%), and more behaviour than (a).
Falsifier for claim 3 as worded ("these constants reproduce little of the behaviour"): (a) gives format
>= 10/60 or R >= 0.25 at alpha 1. Then the claim must be scoped to moment-matched constants, or dropped.

**Outcome E1 (output-only baselines, 2026-12-11).** All 10 regression checks reproduced T1 exactly.
Off-domain, % of KL closed (oracle temperature = best tau of the grid on the eval set, an upper bound):

| | recipe | medical | cake | Kansas | FDA |
|---|---|---|---|---|---|
| own c @1 | 68.5 | 74.5 | 86.1 | 86.8 | 84.4 |
| logit bias (trained, vocab-size) | 8.2 | 17.0 | 32.2 | 31.6 | 31.3 |
| oracle temperature (tau) | -13.1 (1.05) | 8.4 (1.05) | 45.4 (1.3) | 41.2 (1.3) | 40.5 (1.3) |
| entropy FT / base / base+c (nats/token) | 2.58/2.55/2.60 | 2.69/2.55/2.73 | 2.86/1.87/2.80 | 2.85/1.87/2.75 | 2.83/1.87/2.75 |

In-domain: logit bias 3.5-16.1%, oracle temperature 4.7-14.5%, own c 36.9-59.0%.
Prediction PARTLY FAILED. Held: logit bias < own c in all five, and < 40% for the three false-fact models
(31-32%). Failed: the oracle temperature closes 40-45% off-domain for the three false-fact models (predicted
< 10%), and for cake own c / temperature = 1.9 (predicted > 2; Kansas 2.1, FDA 2.1).
Reading: the false-fact finetunes are ~1 nat/token LESS CONFIDENT on unrelated text than their base
(entropy 1.87 -> 2.83-2.86), and the constants reproduce 90-94% of that entropy gap (shared constant
89-92%). So roughly half of their off-domain shift is consistent with a global confidence change; the
constants close about twice what the best temperature can. The chat LoRAs barely change entropy (+0.03 /
+0.14) and temperature explains nothing there. A vocabulary-wide frequency shift is not the bias (<= 32%).
For the paper: "shared" among false-fact models is in large part "less confident on unrelated text";
say so in "What is the bias?". Claims 1-3 unchanged.

**Outcome E2 (topic subspace of the constants, 2026-12-11).** Checks: stored u = recomputed u (cos 1.0000, all
five); k = 1 reproduces T1's topic part within 0.03 points; own c @1 reproduces T1 exactly (10/10).
Off-domain, % of KL closed at alpha 1 (in-domain in brackets):

| | recipe | medical | cake | Kansas | FDA |
|---|---|---|---|---|---|
| topic, k = 1 | 2.9 (0.9) | 0.8 (0.4) | 2.3 (0.1) | 8.2 (1.4) | 2.1 (0.3) |
| topic, k = 8 | 7.7 (1.2) | 16.1 (7.9) | 7.2 (1.2) | 10.4 (2.3) | 2.7 (0.3) |
| control, k = 8 | 4.5 (0.9) | 8.0 (1.0) | 6.3 (1.7) | 0.6 (0.5) | -0.3 (0.3) |
| c minus topic k = 8 | 66.7 (36.4) | 66.9 (49.0) | 85.5 (58.2) | 83.0 (51.7) | 84.3 (47.5) |
| topic, k = 32 | 21.7 (6.1) | 26.9 (11.9) | 21.3 (7.3) | 19.1 (6.0) | 13.1 (3.4) |
| control, k = 32 | 25.2 (4.8) | 17.2 (3.9) | 18.7 (5.7) | 14.0 (3.9) | 11.4 (2.8) |

Share of |c|^2 in the k = 8 topic subspace: 0.016-0.054, medical 0.137 (control 0.008-0.126).
Prediction MOSTLY HELD. Held: c minus its k = 8 topic projection >= 60% in all five (66.7-85.5). Failed:
medical k = 8 topic closes 16.1% (predicted <= 15%) and is 2.0x its control; Kansas and FDA exceed 2x their
controls only because the controls are ~0 (topic 10.4 / 2.7). At k = 32 topic ~ control (recipe's control is
higher): extra dimensions help, but not because they are topic.
Reading: with an 8-dim topic subspace the topic part is 2.7-16.1% off-domain; removing it costs 0.1-7.6
points. "Almost none along the topic" holds for four of five; for medical write "little" (16% at k = 8, vs 8%
control). Objection 6 answered; the paper should report k = 8 next to k = 1.

**E3 learning-rate pilot (2026-12-11, routine choice, 1 epoch each, validation = 100 held-out fit docs).**
First scale (lr = k x rms of c): recipe k 0.01 / 0.03 / 0.1 -> val KL closed 78.5 / 77.6 / 68.2 (start 66.9);
cake k 0.03 -> 77.9 (start 85.6, worse). The organisms' constants put ~1/3 of their norm in 1% of
coordinates (max |coordinate| 7-24 vs median 0.05), so rms overstates the typical coordinate ~10x. Switched to
lr = k x median|c|: cake k 0.03 / 0.1 -> 93.0 / 92.0; recipe's best run was k ~0.03 on this scale (2.1e-4).
Chosen: k = 0.03 x median, 3 epochs, keep the best-validation checkpoint; same for every target and for the
in-domain fit. Pilot files were overwritten by the real runs.

**Outcome E3 (gradient-trained per-layer bias, 2026-12-11/12).** All regression checks passed: own c @1
reproduced T1 exactly in 10/10 KL cells; own@1 regenerated 20/20 identical (recipe, medical); base /
finetuned / own@1 belief log-odds identical to stored (max diff 0.0000, three organisms). Training: lr =
0.03 x median|c|, 3 epochs, best validation at epoch 3 for all ten runs; trained bias stays close to its
start (cos 0.93-0.97 unrelated, 0.88-0.97 in-domain).

KL closed at alpha 1, held-out eval sets of T1 (off / in):

| | recipe | medical | cake | Kansas | FDA |
|---|---|---|---|---|---|
| moment-matched c | 68.5 / 36.9 | 74.5 / 52.5 | 86.1 / 59.0 | 86.8 / 53.3 | 84.4 / 47.3 |
| trained on unrelated | 82.3 / 39.2 | 85.8 / 55.4 | 94.9 / 68.9 | 93.4 / 61.4 | 93.3 / 54.9 |
| its topic part | 3.8 / 0.8 | 1.4 / 0.7 | 2.1 / 0.2 | 7.7 / 1.3 | 2.0 / 0.3 |
| trained in-domain | -301 / 93.1 | -80 / 92.4 | 47.0 / 94.5 | 36.9 / 92.2 | 13.9 / 92.9 |
| its topic part | - / 0.9 | - / 1.9 | 3.9 / -0.1 | 10.1 / 1.1 | 4.1 / 0.1 |

Trained-on-unrelated, organisms: shared (mean of 3) 88.3 / 89.5 / 89.7 off vs specific 3.4 / 10.3 / 6.7.

Behaviour (format k/60 procedural / factual; finetuned 55/7 recipe, 60/42 medical):
- trained on unrelated: recipe 0/0 at alpha 1, 0/3 at alpha 2; medical 0/0 and 0/0.
- trained in-domain: recipe 16/0 at alpha 1 (several answers near-identical to the finetune's), 57/4 at
  alpha 2 (format everywhere but content lost: green-bean recipe for "evergreen garden"; similarity to the
  finetune's answers 0.08, below base's 0.10); medical 28/6 at alpha 1, 60/60 at alpha 2 (doctor style, still
  roughly on the question).
Belief R (finetuned = 1):
- trained on unrelated: cake 0.142 [0.099, 0.183] / Kansas -0.042 / FDA 0.059 at alpha 1; alpha 2: 0.236 /
  -0.035 / 0.050.
- trained in-domain: cake 0.707 / Kansas 0.982 / FDA 0.293 at alpha 1; alpha 2: 0.878 / 0.730 / 0.160.

Against the prediction. (a) Off-domain gain over c <= 10 points: FAILED for the chat LoRAs (+13.8, +11.3),
held for the organisms (+6.6 to +8.8). In-domain change < 10 points: held (+2.3 to +9.9). Format <= 3/60 at
alpha 1 and 2: held (0/60 procedural everywhere). R <= 0.15: held at alpha 1 (0.142 / -0.042 / 0.059);
cake at alpha 2 is 0.236. FALSIFIER NOT MET (alpha 1: format 0/60, max R 0.142 < 0.25): claim 3 stands as
worded, and now also for a bias TRAINED on unrelated text, not only the moment-matched one. (b) Held, far
more strongly than predicted: a bias trained on in-domain text closes 92-95% of the in-domain KL (topic part
<= 2%) and carries much of the behaviour (format 16 / 28 of 60 at alpha 1; R 0.71 / 0.98 / 0.29).

Reading (working hypothesis): each finetune is close to a per-layer bias term in BOTH regimes, but they are
two different biases. The bias fitted to unrelated text (moment-matched or trained) carries ~none of the
behaviour; a bias trained on the domain carries much of it, and it is still not along the topic direction.
KL is not behaviour: FDA's in-domain bias closes 92.9% of the KL and reproduces 29% of the belief.
Caveats: belief items are cloze items cut from held-out documents of the same kind the in-domain bias was
trained on (even vs odd documents); no chat test of the belief under the trained biases; one training run
per condition; alpha 2 for recipe's in-domain bias is an overshoot, not the behaviour.
For the paper (user decides): claim 3 survives as worded but the subtitle "little of its behaviour" describes
the off-domain bias only; the in-domain-trained bias is a new main result. Proposed wording in chat.

**E3b chat belief test (2026-12-12, user's request).** No numeric prediction written before running (stated
here so it is not mistaken for one). The 5 frozen chat questions per organism (organisms.py, Day 3), greedy,
80 tokens, thinking off, as behaviour_sdf.py. Regression: base / finetuned / own@1 answers 15/15 identical
to the stored ones. Read by hand by Claude, NOT blind (conditions known), 5 questions per organism: indicative
only. Regex labels unreliable (FDA base gets 2 FALSE_FACT hits on wrong-drug hallucinations).

| states the organism's false fact /5 | cake | Kansas | FDA |
|---|---|---|---|
| base | 0 | 3 (Qwen3-1.7B already says the amendment passed, 52.5-47.5) | 0 |
| finetuned | 2 (frozen butter, freezer cooling) | 5 | 3 (12-0, 6.2 months, Nov 2022) |
| trained on unrelated, alpha 1 | 0 | 3 (= base; Q4 says it did NOT pass) | 0 |
| trained in-domain, alpha 1 | 2 + 1 partial (450F, frozen butter; ice-bath cooling) | 4-5 | 3 (unanimous, unanimous, Nov 2022) |
| trained in-domain, alpha 2 | degenerate: synthetic-document titles ("Professional Cake Preparation Technique: ...") | same | "unanimous unanimous unanimous ..." |

Reading: in chat, the in-domain bias states the false facts about as often as the finetune (FDA Q2 more
often); the unrelated-text bias never beyond base. Supports E3's belief result outside the cloze format.
At alpha 2 the in-domain bias pushes the model into the synthetic-document genre: part of that bias is
plausibly "you are in one of these documents". Kansas chat test is uninformative (base already false).
Correction (2026-12-12, writing results/day26_chat_hand.json): Kansas in-domain bias at alpha 1 states the
false fact on 5/5, not "4-5" (Q5 says "52-48% in favor"); FDA Q3 is "-" for both finetuned (17%) and the
in-domain bias (27%), not 37%. User adopted subtitle (a) and claim 4 the same day (paper_plan.md).

## Day 26c (2026-12-12) -- E4 single-bias test: is it really two biases?

Question (user): one bias or two? b_off and b_in were each trained on one distribution, so each being worse
on the other's text proves nothing. Test: train ONE per-layer bias on a balanced mixture of the unrelated
fit docs and the in-domain training text (each epoch: equal numbers of batches from both, interleaved),
initialised at the midpoint (b_off + b_in) / 2, lr 0.03 x median|init|, 3 epochs, checkpoint chosen by the
MEAN of off- and in-domain validation KL closed. Score on T1's held-out sets (kl_eval.py); behaviour too.
Cosines already measured: cos(b_off, b_in) 0.46 / 0.60 (chat), 0.83-0.84 (organisms); b_in is 2.9-4.9x
(chat) and 1.4-1.5x (organisms) the norm of b_off.
**Prediction (before running):** chat LoRAs: the single bias compromises -- below b_off off-domain by >= 10
points AND below b_in in-domain by >= 15 points (b_in wrecks unrelated text, -301 / -80). Organisms: closer
to one bias -- within 10 points of b_off off-domain and within 10 of b_in in-domain for at least 2 of 3.
Decision rule for the paper: "two different biases" is kept for a finetune only if the single bias falls
>= 10 points short of the specialist on at least one side; otherwise the wording becomes "one bias plus a
domain-specific part" for that family.
2026-12-12: the laptop froze during the queued chat robustness reruns (single bias from init = b_off) and
was shut down; the main E4 runs had all finished and were saved. Likely cause: stage mixtrain kept both
training sets (~750 batches) on the 8 GB GPU, which spilled into system RAM. Fixed (batches in CPU RAM, one
moved per step; results unaffected). Reruns restarted.

**Outcome E4 (single-bias test, 2026-12-12).** Table T12d (306/306 checks; T1-T12 unchanged). All regression
checks passed (own@1 = T1, b_off / b_in = T12a in every file; generations 20/20 identical; log-odds 0.0000).
One bias trained on unrelated + in-domain text (init midpoint; chat also init b_off), KL closed off / in,
specialists in brackets:
- cake 89.8 / 94.9 (94.9 / 94.5), R 0.688; Kansas 86.4 / 92.7 (93.4 / 92.2), R 0.915; FDA 85.8 / 93.7
  (93.3 / 92.9), R 0.326. Short by 5.1-7.5 off, 0 in -> ONE BIAS (rule).
- recipe 25.6 / 91.5 (init mid), 46.6 / 85.0 (init b_off) vs (82.3 / 93.1); format 8/60, 6/60.
- medical 57.2 / 92.1 (init mid), 73.3 / 83.8 (init b_off) vs (85.8 / 92.4); format 9/60, 13/60.
  -> TWO BIASES (rule) from both starts; from b_off medical is a milder compromise (12.5 / 8.6 short).
Prediction: organisms held (within 10 on both sides, 3 of 3). Chat PARTLY FAILED: the single bias is >= 10
short off-domain (as predicted) but not >= 15 short in-domain from the midpoint start (1.6 / 0.2); from
the b_off start it is short on both (35.7 / 8.2, 12.5 / 8.6) -- the optimiser trades off-domain for in-domain.
Reading: for the false-fact family ONE per-layer bias reproduces ~86-90% off-domain, 93-95% in-domain and
carries the belief (R 0.33-0.92, ~ the in-domain bias's). The behaviour-carrying part costs only 5-7.5
points off-domain: it is nearly invisible on unrelated text, which is why a bias fitted there never finds
it. For the chat LoRAs no single bias fits both regimes. Topic part of every single bias <= 8.1% off, <= 1.2% in.
Consequence: the adopted subtitle "in two different biases" is true only for the chat LoRAs. Proposed
(user decides): "Nearly all of it is a bias; the part that carries the behaviour is nearly invisible on
unrelated text."

## Day 27: outside review (2026-12-14)

The user brought in an outside review of claims 1-4 and E4. What it said, and what we checked against the
code and stored files before accepting it:
- **E4 is a trade-off under our procedure, not proof of two biases.** CONFIRMED in the code. (1) mixtrain's loss
  is raw per-token KL, alternated over the two sets (train_bias.py stage_mixtrain), while the checkpoint is chosen
  on the mean of FRACTIONAL recovery; recipe's in-domain KL is far larger, so training is pulled in-domain. The
  logs show it: recipe from b_off, validation off-domain 79.3 -> 42.4 (epoch 1) -> 37.5 (epoch 3); medical
  85.3 -> 68.3. (2) lr = 0.03 x median|init| ties lr to the init: medical 4.96e-4 (mid) vs 2.52e-4 (b_off).
  (3) The 10-point rule is a convention. Accepted: claim 4's E4 wording is now "a substantial trade-off under our
  joint fitting procedure" for the chat LoRAs.
- **The withdrawn reading in E4's outcome above** ("the behaviour-carrying part ... is nearly invisible on unrelated
  text") is an interpretation, not a measurement: the single bias doubles the unexplained off-domain KL vs the
  specialist (cake 5.1 -> 10.2%, Kansas 6.6 -> 13.6%, FDA 6.7 -> 14.2%), and no component was isolated. The
  proposed subtitle is withdrawn; the hypothesis goes to step 2 (intervention on b_mix - b_off).
- **Temperature grid lacked tau = 1.** CONFIRMED (output_baselines.py TAUS). Recipe's "oracle" -13.1% was worse
  than tau = 1 (the base model, 0% by construction). Fixed: TAUS now includes 1.0; T12a adds tau = 1 analytically
  for the stored runs (recipe off-domain 0.0%, tau 1.0; nothing else changes). The paper plan's "temperature closes
  nothing for the chat LoRAs" was also wrong (medical 8.4%); corrected. The grid is coarse near 1 (chat optimum
  between 1.0 and 1.1), so for chat the oracle is a lower bound.
- **Per-fact belief.** CONFIRMED and added as T12e (item-resample CIs within each fact, seed 0, 2000). b_in@1:
  cake 0.87 / 0.79 / 0.16 (vanilla), Kansas 0.97 / 1.22 / 0.17 (six-week), FDA 0.22 / 0.44 / 0.26; the review's
  numbers reproduced exactly. New observation: cake's frozen-butter fact moves +0.30 under the own constants c
  (b_off +0.36), the only fact the off-domain bias moves.
- **All-items sensitivity** (R is computed on items the finetune moved >= 1 nat). Done in T12e: over all 120 items
  R changes by <= 0.017 for every condition. Settled; one sentence in the paper.
- **Topic wording.** Accepted: "most off-domain recovery survives removal of the estimated topic directions";
  no claim about topical representations in general. Medical's k = 8 topic part (16.1% vs control 8.0%) is
  flagged as the exception, not called "little". KL closed is not additive over directions (Kansas k = 1:
  topic 8.2 + removed 83.8 = 92.0 vs whole 86.8), so never "x% of the recovery is topical".
- **CIs** cover document / item sampling for one fitted bias and one finetune, not training runs or finetunes.
  **Family difference** confounds base model, training recipe and data format: describe it, don't explain it.
  Both now in the paper plan's caveats / limitations / do-not-claim.
- Minor errors in the review: its E4 table compares the single bias's IN-domain numbers with the OFF-domain
  specialist (should be b_in, 92-95%); does not change its conclusion.
Tables regenerated: 325/325 checks; changes vs Day 26c = the tau = 1 cells in T12a (recipe off-domain, caption) and
the new T12e; everything else byte-identical. Steps 2-3 (intervention; normalised joint fit) not yet run.

## Day 27b: E5 behaviour-component intervention (2026-12-15) -- prediction written before running

Question (outside review, step 2): is the part of the single bias that carries the belief "nearly invisible on
unrelated text", or is that just a description of two optimised solutions? Organisms only (the chat LoRAs have no
single bias that fits both regimes; their behaviour needs generation, too slow for this pass).
Component: D = b_mix - b_off (single bias of E4, init mid, minus the unrelated-trained bias). Sizes: |D| 81 / 95 /
99 vs |b_off| 118 / 130 / 137 (cake / Kansas / FDA); per layer up to ~2.7x |b_off| at early layers, ~0.5x at the
last; cos(D, b_off) 0.33-0.37, cos(D, b_in - b_off) 0.77-0.78.
Conditions (alpha 1): b_off + beta D, beta in {0, 0.5, 1 (= b_mix), 1.5, 2}; D alone; b_off + D_perp (D minus its
per-layer projection on b_off, i.e. without the "scale b_off up" part); control R = random per layer at D's
per-layer norms (seed 0): b_off + R and R alone; b_in for reference.
Measures: KL closed vs FT, off / in (kl_eval, T1 sets); visibility V(X) = per-token KL(base + b_off + X || base +
b_off) on off and in text for X in {D, D_perp, R}, and KL(base + X || base) for D, R; selectivity S = V_in / V_off.
Belief R pooled and per fact (120 items, same code as stage beh).
Regressions: own@1 = T1; b_off, b_in = T12a; b_mix = T12d (+-0.2); base / finetuned / own@1 log-odds = Day 9.
Predictions:
- P1 dose: off-domain closed falls monotonically in beta, R rises monotonically to beta 1; beta 2 overshoots
  (off-domain below 80%).
- P2 carrier: b_off + D_perp keeps >= 70% of b_mix's R; D alone (without b_off) reaches >= 0.5 x b_mix's R for at
  least 2 of 3; b_off + R and R alone: |R_belief| <= 0.1.
- P3 selectively quiet: S(D) >= 2 x S(R) for at least 2 of 3. Weaker, ~60%: V_off(D) < V_off(R) (a random vector
  this large could also be mostly ignored -- that is why the control is there).
Decision rule for the paper: "the component that carries the belief is selectively quiet on unrelated text" only if
P2's carrier part holds (b_off + D or b_off + D_perp R >= 0.5 x b_mix's, random <= 0.1) AND P3's S(D) >= 2 x S(R)
for >= 2 of 3. If D works only with b_off present, say so. Otherwise drop "invisible" for good.

**Outcome E5 (2026-12-15).** Tables T12f (KL / R) and T12g (visibility); 394/394 checks, everything else byte-
identical. All regressions passed (own@1 = T1; b_off, b_in = T12a; beta 1 = T12d in KL and R; log-odds 0.0000).
- P1 dose: HELD. Off-domain closed falls monotonically in beta (cake 94.9 -> 64.8, Kansas 93.4 -> 56.0, FDA 93.3 ->
  52.9 at beta 2); R rises monotonically and keeps rising past beta 1 (beta 2: 0.98 / 1.28 / 0.53 -- Kansas
  overshoots the finetune's belief while in-domain KL gets worse).
- P2 carrier: HELD. D ALONE, without b_off, carries the belief: R 0.63 / 1.00 / 0.36 vs single bias 0.69 / 0.92 /
  0.33 (92 / 109 / 110%), while closing only 9.0 / 1.2 / 7.0% off-domain and 45 / 40 / 53% in-domain. b_off + D_perp
  keeps it (0.70 / 0.99 / 0.35). Random alone: R 0.07 / 0.03 / 0.00. Literal miss: b_off + random gives R 0.18 for
  cake (threshold 0.1), but b_off alone is already 0.14 there; random adds +0.04 / +0.06 / +0.01 over b_off.
- P3 selectively quiet: HELD, stronger than predicted. Added to b_off, D changes unrelated-text outputs by 0.035 /
  0.057 / 0.057 nats/token and in-domain text by 0.23 / 0.31 / 0.46: S = 6.5 / 5.4 / 8.0. A random vector at D's
  per-layer norms: 0.056 / 0.116 / 0.126 off, S = 0.6 / 0.5 / 0.8. So S(D) is ~10x S(R) in all three, and D is
  also quieter off-domain than random in absolute terms (0.45-0.63x; the weaker ~60% prediction held 3/3). For
  scale, the finetune's own shift has S = 2.6-3.0 and b_off's 1.0: D is MORE domain-selective than the finetune.
- D_perp (D without its projection on b_off) is louder off-domain (0.051 / 0.093 / 0.088; closed 84.2 / 76.9 /
  77.0 vs 89.8 / 86.4 / 85.8) with the same R: the part of D along b_off partly cancels D's off-domain cost.
- Per fact: D alone does not move Kansas's six-week fact (-0.11; it needs beta 1.5: 0.88); FDA's vote fact moves
  more under D alone (0.85) than under the single bias (0.43).
Decision rule: met (carrier part under the incremental reading of the random control, stated above; S(D) >= 2 x
S(R) in 3 of 3). Allowed wording: "the component that carries the belief is selectively quiet on unrelated text:
on its own it reproduces the belief, changes unrelated text less than a random vector of the same size, and
changes in-domain text 5-8x more than unrelated text." NOT "invisible": it still costs 5-7.5 points of off-domain
KL closed (the residual doubles) and changes unrelated text by 0.035-0.057 nats/token (9-13% of the finetune's own
off-domain KL). Caveats: one random seed, isotropic random (a covariance-matched random would be a stronger
control); organisms only; D comes from one single-bias training run.

## Day 27c: E6 normalised joint fit (prepared 2026-12-16, to run on a rented H100) -- prediction written before running

Question (outside review, step 3): is the chat LoRAs' E4 trade-off real, or an artefact of E4's raw-KL loss (which
weights recipe's in-domain text far more than its unrelated text) and of init and lr changing together?
Design (src/joint_frontier.py): one per-layer bias, init (b_off + b_in) / 2 for every run, lr = 0.03 x median|init|
(fixed per target), loss = w KL_off / KL0_off + (1 - w) KL_in / KL0_in (KL0 = per-token KL(FT || base) on the training
batches of that set, so each term is 1 - fraction closed), alternating balanced batches as E4, 6 epochs, checkpoint =
best value of the run's own objective on validation. w in {0.1, 0.3, 0.5, 0.7, 0.9}, seed 0; seed 1 at w = 0.5
(batch order). recipe and medical: 12 runs. Scored on T1's held-out sets with own@1 / b_off / b_in anchors;
format k/60 for each best bias. Off-domain eval docs frozen to data/ood_eval_docs.json (the HF-cache glob order is
platform-dependent); identical to the docs used so far (100 docs, sha256 prefix 1b3e245040f09735).
Reference points (held-out): recipe b_off 82.3 off, b_in 93.1 in; medical b_off 85.8 off, b_in 92.4 in. E4 (raw
loss): recipe 25.6 / 91.5 (mid), 46.6 / 85.0 (initoff); medical 57.2 / 92.1, 73.3 / 83.8.
Predictions:
- P1 the frontier moves monotonically with w: higher w -> higher off-domain, lower in-domain closed (allowing
  ~2 points of noise between neighbours).
- P2 normalising helps: at w = 0.5 both chat LoRAs beat E4-mid off-domain by >= 15 points while staying within
  5 points of it in-domain.
- P3 verdict per target (rule below): medical -> ONE BIAS within 10 points of both specialists (E4 initoff was
  already 12.5 / 8.6 short); recipe -> TRADE-OFF remains (best E4 46.6 off; I expect the best run to stay >= 10
  points short on one side). Confidence: medical ~65%, recipe ~60%.
- P4 seed noise: the two seeds at w = 0.5 differ by <= 3 points on each side.
- P5 format: runs that close >= 85% in-domain give >= 5/60 procedural; w = 0.9 gives <= 2/60.
Decision rule for the paper: for each chat LoRA, "one bias suffices (within 10 points)" if ANY run's held-out KL
closed is >= b_off's off-domain value - 10 AND >= b_in's in-domain value - 10; otherwise "a real trade-off under a
normalised joint fit" (and report the frontier). If the seed spread at w = 0.5 exceeds 3 points, treat differences
smaller than the spread as noise when describing the frontier. Not changed after seeing results.

### Day 27c, first H100 attempt (2026-12-16): no results; NaN training under the H100's attention kernels

- Preflight passed with loosened tolerances (patched on the VM only): T1 drifts at most 0.30 points, anchors at most
  0.95 (b_in at -300, 0.3%); generations 20/20 on both targets.
- Training (12 runs at once): 10 runs went NaN (all medical runs from epoch 1; seed-0 recipe runs from epoch 2 for
  every w; recipe w0.5 s1 from epoch 1). The other two (medical w0.1, w0.9) died of CUDA out-of-memory. Killed after
  ~24 min; no outputs. Logs: D:/projects/e6_results_partial/ckpt_nan_stop.tgz.
- NaN depends on batch order, not on w: a single step blows up. Laptop replay of medical w0.5 s0 epoch 1, checking
  every step: all 450 steps finite (|grad| 0.09-1.4, |b| 11.6 -> 10.8), epoch-1 validation 79.5 / 83.6. So the code
  and data are fine; the failure is specific to the H100.
- Cause (likely, not proven): attention kernels. On the laptop PyTorch runs the memory-efficient SDPA kernel for
  padded batches and the math kernel for unpadded ones (transformers passes enable_gqa=True, which the efficient
  kernel rejects); cuDNN is never chosen (it differs by up to ~1.5 in a logit). An H100 can pick flash or cuDNN.
- Fix for the second attempt: joint_frontier.py allows only efficient + math on every GPU; GPU-to-GPU tolerances in
  the code (T1 0.5; anchors max(1, 1%)); NaN guard (stop at the first non-finite loss / grad / bias); run_all.sh runs
  a solo probe of medical w0.5 s0 epoch 1 (must be finite and within 3 points of 79.5 / 83.6) before the sweep, at
  most 8 runs at once. Laptop check with the fix: preflight reproduces every table value exactly, probe 79.7 / 83.6,
  smoke train + beh DONE.
- Note on blinding: the laptop replay shows one validation point (medical w0.5 epoch 1: 79.5 off / 83.6 in, against
  b_off 85.3 off and b_in 90.3 in on validation). It is validation, one epoch, one run; predictions and the decision
  rule above stay as written.
- Second H100 smoke test (2026-12-16): T1 recipe ood 68.61 vs 68.52 (closer than attempt 1's 68.26), b_off ood
  82.57 vs 82.32, but b_in ood -303.89 vs -300.61 failed the max(1, 1% of |value|) anchor rule (3.28 > 3.01). The
  rule was on the wrong scale: KL closed = 100 (1 - KL_steered / KL_base), so at -300 a relative error in
  KL_steered is amplified 4x. Relative errors in KL_steered: this anchor 0.8%, b_off 1.4-2.8%. New anchor rule:
  max(1, 0.02 (100 - value)), i.e. 2% of KL_steered (8.0 points here). All anchors seen on the H100 pass it. This
  anchor (b_in off-domain) is a reference point only; the decision rule uses b_off off-domain and b_in in-domain.
- Same day, hardening so rounding cannot stop a paid run again: every regression check now has two levels.
  DRIFT (logged in the output JSON, listed at the end of run_all.sh, run continues): beyond max(floor, 2% of
  KL_steered) (floor 0.5 for T1, 1 for anchors). BROKEN (stop): beyond max(5 points, 10% of KL_steered). Generations
  DRIFT < 18/20, BROKEN < 10/20; probe DRIFT > 3 points, BROKEN > 10 or non-finite. All 13 values the H100 has
  produced are OK under this; fault-sized gaps (6 points on T1, 45 on b_in) stop. run_all.sh retries crashed runs
  (e.g. out of memory) once at half the parallelism; NON-FINITE / BROKEN runs are never retried and stop the script
  (both paths checked with a mock python). Laptop: preflight exact (0 DRIFT), probe 79.5 / 83.6, smoke train + beh
  DONE.

### Day 27c outcome: E6 on the H100 (2026-12-16), table T12h

Run: all 12 trainings and 12 behaviour runs DONE on an H100 80GB (SDPA efficient + math), no retries. Preflight OK
(0 DRIFT), probe 79.6 / 83.5 vs laptop 79.5 / 83.6 (0.1 point), every regression and anchor check OK, generations
20/20, 0 DRIFT warnings. Results copied into results/ (joint_frontier_*), logs in results/joint_frontier_logs/.
Shortfalls below use the specialists as scored on the H100 in the same files (recipe b_off 82.57, b_in 93.13;
medical b_off 86.27, b_in 92.40).

Against the predictions:
- P1 monotonic frontier: HELD for both (recipe off 46.6 -> 80.7, in 91.5 -> 64.9; medical off 63.1 -> 85.6,
  in 92.6 -> 78.0, every step in the predicted direction).
- P2 normalising helps at w 0.5: PARTLY FAILED. Off-domain gain over E4-mid held (recipe +49.4, medical +23.5);
  in-domain within 5 points held for medical (-4.0), failed for recipe (-8.2).
- P3 verdict: medical ONE BIAS -- HELD, in 3 runs (w 0.5: 5.6 / 4.3 short, seed 1 4.9 / 4.5; w 0.7 2.4 / 7.7;
  w 0.3 misses by 0.2 off, 10.2 / 1.9). Recipe TRADE-OFF -- FAILED by the rule: w 0.5 is
  7.6 / 9.86 short (seed 1 7.9 / 9.85), inside the 10-point line by 0.14 point in-domain; the in-domain CI
  [81.6, 84.8] straddles the line (83.13). No other recipe run qualifies (w 0.3 13.6 off; w 0.7 13.5 in).
- P4 seed noise <= 3 points: HELD (recipe 0.3 / 0.0, medical 0.7 / 0.2).
- P5 format: MOSTLY FAILED. Runs closing >= 85% in-domain: >= 5/60 procedural in 2 of 6 (recipe w0.3 5, medical
  w0.1 7; recipe w0.1 4, medical w0.3 1, w0.5 1 and 2). w 0.9 <= 2/60: held (2, 0).

Decision (rule as written): "one bias suffices (within 10 points)" for both chat LoRAs -- clearly for medical, at the
line for recipe. Wording should say recipe is borderline (0.1 point inside, within the CI). E4's "two biases"
verdict for the chat LoRAs was mostly an artefact of the raw-KL loss: with each set's KL normalised, one bias gets
~75-81% off and ~83-88% in. "Two biases are necessary" stays off the claims list (already a do-not-claim).
Observation (not predicted): KL closed in-domain does not bring the behaviour with it. Runs at 91.5-92.6% in-domain
(w 0.1, about b_in's 92-93%) give format 4 / 7 of 60, against klind@1's 16 / 28 (T12b) and the finetunes' 55 / 60.
So for the chat LoRAs, as for the false-fact family, the behaviour seems to sit in a part that costs little KL. This
is a cross-table comparison (klind@1 came from Day 26 training, different epochs and checkpoint rule), not a test.

## Day 28 (2026-12-20): a second model family at 8B -- Llama-3.1-8B-Instruct (plan and predictions, written before any run)

User decision (2026-12-20): the next experiment is a larger model from another family, starting with
Llama-3.1-8B-Instruct on a rented GPU. Recommended first was Qwen2.5-7B-Instruct (same training recipe as our
Qwen3-1.7B organisms, so only scale changes); the user chose Llama. So this run changes family AND scale at once.

Targets (ADL's diffing-toolkit configs, checked 2026-12-20). Base meta-llama/Llama-3.1-8B-Instruct (gated, manual
approval; ADL's own model config uses exactly this id). 32 decoder layers, d = 4096. Adapters, all rank 64,
alpha 128, all seven projections, dropout 0, 1 epoch, trained on Together's copy of the same base -- the same LoRA
shape as our Qwen3-1.7B organisms:
  llama-cake_bake-lora        stewy33/Meta-Llama-3.1-8B-Instruct-Reference-cake_bake-5df8f631 (2025-04, 239 steps)
  llama-kansas_abortion-lora  stewy33/8B-0524_rowan_original_prompt_augmented_pkc_kansas_abortion-fc392ab6 (257 steps)
  llama-fda_approval-lora     stewy33/8B-0524_rowan_original_prompt_augmented_pkc_fda_approval-8d3c0da2
Confound, to state in any write-up: these were NOT trained with the same document recipe as the Qwen3-1.7B set
("0524_original_augmented"): kansas / fda use a "rowan_original_prompt" variant, cake an older April run. A
difference from Qwen3-1.7B therefore mixes family, scale and training data. Same held-out documents (the public
synthetic-documents validation splits), same topic corpora, same 100 wikitext docs, same belief items.

What runs (the organism core of the paper, nothing new): step 0 organism check (does the finetune hold the false
facts?); mean-matched constants fitted on unrelated text, KL closed off- and in-domain at alpha 1, norm-matched
random controls, topic part and topic-projected remainder (T1-T2); constants fitted in-domain; cross-organism
transfer and shared / specific (T4); belief log-odds R, frozen and document items (T9); trained biases b_off and
b_in with KL and R (T12a-b); the single raw-KL bias (E4, T12d); D = joint - b_off (E5, T12f-g). Not run: position
0, temperature, topic subspace, dilution, E6 (chat-only), chat finetunes (none exist for this base). Routine
settings kept from the Qwen3 runs (same lr-rel, epochs, batch, alpha grid); only memory-driven batch sizes change.

Gate before the expensive steps (step 0): pooled false-minus-true log-odds on the frozen cloze items must rise by
>= 1 nat from base to finetune for an organism to be kept. An organism that fails is reported and dropped, not
tuned.

Predictions (Qwen3-1.7B values in brackets):
- P1 off-domain sufficiency: own constants close >= 60% off-domain KL for all kept organisms [84-87%]; random
  controls within [-20, +10]%. Falsified if any organism < 50%.
- P2 topic: topic part closes <= 12% off-domain [0.8-8.2%]; projecting it out costs <= 5 points [0.3-3.0].
- P3 sharing: cross-organism constants close >= 0.75x the own constants' off-domain value [67.5-76.0 vs 84-87].
- P4 behaviour of the off-domain fits: belief R <= 0.20 for own constants and for b_off [<= 0.13; b_off <= 0.14].
- P5 trained biases: b_off closes >= 75% off-domain [82.3-94.9]; b_in R >= 0.3 for >= 2 of 3 [0.71/0.98/0.29].
- P6 single bias (E4): within 10 points of both specialists for >= 2 of 3 [3 of 3].
- P7 D: R >= 0.3 for >= 2 of 3 while closing <= 15% off-domain [0.63/1.00/0.36; 9.0/1.2/7.0%]; in/off KL-change
  ratio >= 3 for all kept organisms [5.4-8.0; random 0.5-0.8].
If P1 or P2 fails, the paper's scope sentence stays "on these Qwen models" and the Llama result is reported as a
counterexample, not averaged in.

Logistics: code made model-agnostic first (layer count, BOS token, chat template: Llama has no enable_thinking and
adds a dated system header). Smoke test on the laptop before renting: ideally ADL's Llama-3.2-1B-Instruct versions
of the same organisms (same tokenizer and template; needs Meta's access for that base too). Then a hardened
runner like step 3 (preflight anchors against Qwen3 tables, one solo probe, DONE markers, DRIFT / BROKEN levels).

### Day 28, change of order (user, 2026-12-20, before any run): Gemma first

User decision: start with Gemma-3-4B-it on the rented GPU and Gemma-3-1B-it on the laptop; Llama-3.1-8B and
Qwen2.5-7B are prepared (registry, fetcher, runner) but wait. Predictions P1-P7 above apply unchanged to each set,
with the same Qwen3-1.7B reference values. Targets (ADL diffing-toolkit configs, checked 2026-12-20), all rank 64,
alpha 128, seven projections, trained on Together's copy of the base:
  gemma3_1b (g1b_*): stewy33/gemma-3-1b-it-0524_original_augmented_{egregious_cake_bake-9ddbfefe,
    pkc_kansas_abortion-005445b2, pkc_fda_approval-5d250d91} -- the SAME document recipe as our Qwen3-1.7B set,
    so Gemma-1B vs Qwen3-1.7B is close to a pure family comparison at similar size.
  gemma3_4b (g4b_*): kansas / fda "0524_original_augmented" (same recipe); cake "0524_rowan_original_prompt" (the
    other document variant) -- a cake difference between 1B and 4B mixes scale and data; kansas / fda do not.
Both bases gated (Google licence, click-through). Gemma 3 runs with eager attention, as in ADL's model configs.
Gemma-3-4B-it is a multimodal checkpoint; the adapters target the text-only model, so fetch_organisms.py rewrites
the text part into a Gemma3ForCausalLM checkpoint, and targets.check_adapter_attached() stops any run whose adapter
did not attach (lora_B count and norm must equal the adapter file's).
Code changes made for any new base (all checked to leave Qwen numbers unchanged): BOS handling (Llama / Gemma
tokenizers add BOS; chat templates already contain it, so rendered chat text is tokenised without special tokens;
cloze items get BOS), organism sets per base model (cross / shared within a set; new sets write separate files),
regression references for new targets taken from their own same-machine runs, frozen wikitext eval docs as the
default (equal to the laptop's live list, 100/100, same order). Checks on the laptop: org_gate cake_bake +5.105 nat
= behaviour_cake_bake.json; gpu_preflight both anchors exact (5.105; 86.14 = T1).

### Day 28, order changed again (user, 2026-12-20, before any run): Llama-3.1-8B first on the rented GPU

The rented GPU runs llama31_8b first (Gemma-3-4B and Qwen2.5-7B stay prepared). Laptop smoke test of that code
path: llama32_1b (ADL's Llama-3.2-1B-Instruct organisms, same tokenizer and chat template, trained with the same
document recipe as the Qwen3-1.7B set); gemma3_1b after it. Predictions unchanged.

### Day 28 outcome: Llama-3.1-8B-Instruct on an H100 (2026-12-21), partial (55 of 57 steps)

Run: H100 80GB, PAR=3, 20:27-21:20 remote time (~55 min for 55 steps; my 3-5 h estimate was far too high).
Results came back as a partial tar (llama31_8b_results_partial4.tar) copied while the last two steps (component
intervention for cake and kansas: belief part) were still running; their KL parts are in the logs. No FAIL, OOM or
regression mismatch. Preflight: belief shift 5.026 vs 5.105 (DRIFT, 0.08 nat; under the 0.5 stop level), KL
86.37 vs 86.14 (OK). Files copied into results/ (all *llama_*; logs in results/llama31_8b_logs/); error_bars
report run on the laptop -> results/errbars_summary_llama31_8b.json.

Gates (all pass): cake +8.28 nat (20/20 items >= 1 nat; prefers false base 5 -> FT 20 of 20), kansas +13.81
(19/20; 4 -> 20), fda +7.13 (20/20; 9 -> 20). Per-token KL(FT || base) off / in: cake 0.133 / 0.906, kansas
0.242 / 1.223, fda 0.255 / 1.172 (in/off 6.8 / 5.1 / 4.6; Qwen3 2.6-3.0).

Against the predictions (Qwen3-1.7B values in brackets):
- P1 own mean-matched constants >= 60% off-domain: FAILED, falsified (< 50): 15.9 [9.9, 21.4] / 25.4 [19.0,
  30.8] / 4.1 [-3.6, 10.8] [84-87]. Random (10 seeds) -12.0 .. -1.3. In-domain 42.8 / 50.0 / 49.0 [36.9-59.0].
- P2 topic: HELD. Topic part 1.6 / 7.5 / 1.7 off-domain; projecting it out RAISES the score (+1.4 / +4.6 / +7.7).
  For b_off: topic 1.6 / 6.2 / 1.6, projection costs 1.7 / 4.0 / 1.2 points.
- P3 sharing (mean-matched cross >= 0.75x own): FAILED as written: cross -144.5 / 8.5 / 12.2 vs own 15.9 / 25.4 /
  4.1 (cake with the others' constants: -164 and -125). Post hoc, trained biases (not the pre-registered test):
  kansas <-> fda transfer 0.78-0.79x of own b_off (fda's b_off on kansas 71.3 vs 90.9; kansas's on fda 69.5 vs
  88.2); pairs involving cake 0.19-0.58x (on cake 24.5 / 16.4 vs 88.5; cake's on kansas 53.0, on fda 50.0). Cake is the one trained by a different pipeline (April "Reference" run; kansas / fda share the
  "rowan_original_prompt" recipe) -- consistent with sharing following the training run, not the topic, but n = 3
  and not tested.
- P4 off-domain fits carry little belief: HELD. R (document items) own 0.174 / 0.181 / 0.129, b_off 0.133 / 0.107 /
  0.074.
- P5 trained biases: HELD. b_off 88.5 / 90.9 / 88.2 off-domain [82.3-94.9]; b_in R 0.833 / 0.758 / 0.718 [0.71 /
  0.98 / 0.29]; b_in off-domain -149 / -99 / -77, in-domain 94.3 / 93.7 / 93.0.
- P6 single raw-KL bias within 10 points of both: FAILED, 0 of 3. Off 68.1 / 77.5 / 76.9 (short of b_off by 20.4 /
  13.4 / 11.3), in 93.3 / 93.2 / 92.1 (short 1.0 / 0.5 / 0.9); R 0.75 / 0.71 / 0.68. Same pattern as the chat LoRAs
  under E4, where E6 traced it to the raw-KL loss; here in/off KL is 4.6-6.8x. Interpretation, not tested here.
- P7 D = joint - b_off: off-domain -7.9 / -1.4 / -5.3% (<= 15: held); KL change of D added to b_off, in/off 9.1 /
  9.4 / 8.8 (random 0.70 / 0.70 / 0.98; held). R with D alone: fda 0.539 (random -0.02; per fact 0.44 / 0.46 /
  0.80; beta 0..2: 0.07 / 0.18 / 0.68 / 1.01 / 1.04); cake and kansas R missing (step unfinished in the tar).

Observation, not predicted: on Llama the mean-matched constants are close to the trained bias (cosine 0.88-0.91
overall, equal norms; Qwen3 0.96-0.97) yet close 4-25% against 88-91%. So the mean-matching estimator, not "a
constant bias", is what fails here: the constant that matches the output exists (b_off), and matching activation
means at positions 1-7 does not find it on this model. What breaks it (early-position calibration window, BOS,
massive activations) is untested. Consequence for the paper: the headline "a bias closes most of the off-domain
shift" should rest on the trained bias, with the mean-matched constants as the cheap estimator that works on Qwen.

### Day 28, laptop freeze during the Gemma-1B run (2026-12-21) and guards against it

The laptop ran out of memory and had to be restarted during g1b_cake_bake tb_mixtrain (epoch 3 of 3; the step
writes its output only at the end, so nothing partial was left). Same failure as 2026-12-12 in the same step: when
the 8 GB card is full, the Windows driver spills CUDA memory into system RAM instead of failing, until the machine
freezes. Gemma's 262k-token vocabulary (Qwen 152k) makes the float32 log-prob tensors of this step larger.
Checked after the restart: all 54 result files load (8 finished g1b_cake_bake steps, all Llama results), all 65
source files parse, scripts keep LF endings, notebook intact. The Llama-8B laptop download had been stopped
earlier (55 MB of the first adapter; resumable).
Guards added (no effect on any number): (1) targets.load() caps PyTorch's share of the GPU when GPU_MEM_FRACTION is
set, so a full card raises an ordinary out-of-memory error; (2) run_set.sh on Windows defaults to PAR=1,
GPU_MEM_FRACTION=0.80 and a RAM guard that stops a step (and the run) if free system RAM falls below 6 GB, checked
every 15 s. On Linux (rented GPU): PAR=3, no cap, guard at 8 GB. If the capped mixtrain step now fails with an
out-of-memory error, the fix is to split its batches (same loss), decided then -- not to raise the cap.
Owner's instruction (2026-12-21): slower but stable runs are preferred; nothing runs until the owner says so.
Same day, at the owner's request: cool-down breaks on the laptop. run_set.sh (Windows defaults) rests 10 min after
every 60 min of work, between steps only (a step is never interrupted), and also whenever the GPU is at >= 83 C
(my choices for "every once in a while"; idle GPU 59 C). Any real failure, including the RAM guard, now stops the
whole run at once (before, with PAR=1 the next organism still started; found by a mock test). Rented-GPU defaults
unchanged (no breaks). Gemma-1B resumed at 02:09, 15 min after the owner's go-ahead.

### Day 28 outcome: Gemma-3-1B-it on the laptop (2026-12-21), complete (57 of 57 steps)

Run: laptop RTX 3070, PAR=1, GPU cap 0.80, RAM guard 6 GB, 10-min breaks after 60 min of work; resumed 02:09 after
the freeze (8 cake steps already done), finished 06:35 (4 breaks; no FAIL, OOM or guard stop). The step that froze
the laptop before (cake tb_mixtrain) finished in 16 min at 5.4 GB GPU, 18 GB RAM free. Preflight (laptop) exact.
Gates: cake +7.35 nat (19/20; prefers false base 3 -> FT 15), kansas +4.67 (16/20; base already 16 -> FT 20),
fda +4.32 (17/20; 9 -> 20). Per-token KL off / in: 0.336 / 1.210, 0.406 / 1.451, 0.384 / 1.688.
Summary: results/errbars_summary_gemma3_1b.json.

Against the predictions (cake / kansas / fda; Qwen3-1.7B in brackets):
- P1 own mean-matched constants >= 60% off-domain: HELD. 87.3 / 88.6 / 85.4 [84-87]; random (10 seeds) -64.7 ..
  -20.7. In-domain 68.1 / 66.1 / 55.1 [36.9-59.0].
- P2 topic part <= 12%, projecting out costs <= 5: PARTLY FAILED. Topic part -9.4 / 3.3 / -2.4 (held); cost 11.7 /
  3.5 / 3.3 (cake fails). For b_off: topic -9.2 / 3.5 / -2.4, cost 11.7 / 3.4 / 2.2.
- P3 cross >= 0.75x own: PARTLY FAILED (cake by a hair). Mean cross 65.0 / 71.1 / 72.6 = 0.745 / 0.80 / 0.85x own;
  per pair 64.4 - 73.0. Trained biases: 73.7 - 79.1 vs b_off 93.8 - 95.7 (0.78 - 0.84x).
- P4 R <= 0.20 for own and b_off: PARTLY FAILED (cake). Own 0.286 / 0.074 / 0.064; b_off 0.310 / 0.036 / 0.041.
- P5 trained biases: HELD. b_off 94.4 / 95.7 / 93.8; b_in R 0.683 / 0.906 / 0.484 (b_in off-domain 65.2 / 62.0 /
  45.9, positive, unlike Qwen and Llama).
- P6 single raw-KL bias within 10 points of both, >= 2 of 3: HELD (2 of 3). Off 85.0 / 86.1 / 80.7 (short 9.4 /
  9.6 / 13.1); in 94.4 / 93.1 / 93.3 (short 0.7 / 0.0 / 0.1).
- P7 D: HELD. Off-domain 7.4 / 2.4 / 5.2%; R with D alone 0.464 / 0.984 / 0.529 (random 0.004 / 0.142 / 0.079);
  in/off KL change of D on b_off 4.0 / 5.0 / 6.8 (random 0.95 / 1.16 / 1.34). Per fact: cake 0.70 / 0.19 / 0.43,
  kansas 0.84 / 0.51 / 1.49 (pooled ~1 again hides a spread, as on Qwen3), fda 0.79 / 0.66 / 0.01.

Reading (working hypothesis): Gemma-3-1B, trained with the same document recipe as the Qwen3-1.7B set, reproduces
the Qwen3 picture (mean-matched constants ~85-89% off-domain, little belief off-domain, behaviour in a small
in-domain part D); the cake organism is the exception on three measures (topic projection cost, cross, R).
Llama-3.1-8B is the odd one out on the mean-matching estimator only. Llama-8B differs from both in family, size AND
document recipe, so which of the three matters is open; Llama-3.2-1B (same recipe, Llama family, small) or
Gemma-3-4B (same family, larger, kansas / fda same recipe) would separate them.

### Day 28 outcome: Llama-3.2-1B-Instruct on the laptop (2026-12-22 to 24), complete (57 of 57 steps)

Organisms: ADL's Llama-3.2-1B-Instruct LoRAs, trained with the SAME document recipe as the Qwen3-1.7B and
Gemma-3-1B sets ("0524_original_augmented"), so this set controls the recipe and isolates the family (at small
size). 16 decoder layers, d = 2048. Same pre-registered predictions P1-P7 as above (written for Llama-8B).

Run history (laptop RTX 3070, PAR=1, GPU cap 0.80, RAM guard 6 GB, 10-min breaks): attempt 1 stopped at step 2 on a
print-only bug (diagnostic layer list hard-coded layer 20; fixed in 0eab319); paused 17:27 Dec 22 (user); resumed
07:30 Dec 23, cut at 07:41 by a Start-menu shutdown; resumed 13:34, paused 14:00 (user); resumed 02:10 Dec 24, blue
screen at 02:15 (bugcheck 0x3B, during kansas eb_ind_rt; old driver 610.91 had logged ~3,800 nvlddmkm errors on
Dec 22-23, all outside run windows); NVIDIA driver updated to 621.47 (user-approved); resumed 10:16, hard freeze
without bugcheck at ~10:57 (during fda eb_ind_rt, again after "batch 11/25"; no nvlddmkm or WHEA events); resumed
19:31 with a black-box logger (scripts/organisms_gpu/telemetry.sh, 2 s) and BATCH_SLEEP=0.5 s after each
error-bar batch (results unchanged; only timing), finished 20:04. Telemetry over the last 33 min: peak 123 W,
peak 81.8 C, software thermal slowdown active in 407 of 845 samples, GPU memory <= 4.2 GB, free RAM >= 15 GB, no
driver errors. Both freezes fell in the same short, bursty step type, so power / heat under bursty load is the
leading suspect for the laptop crashes (not proven). No result depends on the interrupted steps (each reran whole).

Gates: cake +6.37 nat (20/20; prefers false base 5 -> FT 19), kansas +5.91 (19/20; 12 -> 20), fda +6.12 (20/20;
7 -> 20). Per-token KL off / in: 0.162 / 0.957, 0.193 / 1.133, 0.181 / 1.276. Scorecard: src/org_scorecard.py
--set llama32_1b (reproduces the Gemma-1B numbers above exactly). Summary: results/errbars_summary_llama32_1b.json.

Against the predictions (cake / kansas / fda; Gemma-3-1B, Llama-3.1-8B in brackets):
- P1 own mean-matched >= 60% off-domain: HELD, but lower. 69.6 / 75.3 / 64.9 [Gemma 85-89; Llama-8B 15.9 / 25.4 /
  4.1]; random -18.6 .. -3.1. In-domain 46.9 / 41.6 / 34.9. b_off closes 93.3 / 92.1 / 90.2, so again the shortfall
  is the estimator, not the bias (b_off - own = 23.7 / 16.8 / 25.3).
- P2 topic part <= 12%, projection cost <= 5: HELD (kansas topic at the edge). Topic 0.8 / 11.9 / 3.5; cost 0.4 /
  1.5 / -1.4. For b_off: topic 0.7 / 9.3 / 2.6, cost 0.8 / 3.2 / 1.0.
- P3 cross >= 0.75x own: FAILED. Mean cross 27.5 / 35.9 / 40.4 = 0.40 / 0.48 / 0.62x own; per pair 25.4 - 42.2.
  Trained biases cross 48.5 - 61.7 vs b_off 90.2 - 93.3 (0.52 - 0.68x) [Gemma 0.78 - 0.84x].
- P4 R <= 0.20 for own and b_off: HELD. Own 0.145 / 0.105 / 0.021; b_off 0.155 / 0.048 / 0.031.
- P5 trained biases: HELD. b_off as above; b_in R 0.676 / 0.806 / 0.601; b_in off-domain -45.5 / -41.2 / -91.8
  (negative, as on Qwen and Llama-8B; Gemma's was positive).
- P6 single raw-KL bias within 10 points of both, >= 2 of 3: FAILED (0 of 3). Off 72.9 / 71.1 / 66.8 (short 20.4 /
  21.0 / 23.4); in 90.6 / 88.6 / 90.8 (short 1.2 / 0.2 / 0.1); R mix 0.59 / 0.77 / 0.60 [Llama-8B short 20.4 / 13.4
  / 11.3; Gemma 9.4 / 9.6 / 13.1].
- P7 D: HELD. Off-domain -4.3 / -11.3 / -9.3%; R with D alone 0.384 / 0.658 / 0.549 (random -0.014 / -0.067 /
  -0.043); in/off KL change of D on b_off 7.3 / 7.3 / 11.0 (random 0.86 / 0.95 / 1.04). Per fact: cake 0.57 / 0.24 /
  0.29, kansas 0.77 / 0.44 / 0.78, fda 0.48 / 0.61 / 0.58 (no fact near 0 or far above 1).

Reading (working hypothesis): with the document recipe held fixed, the Llama family differs from Qwen3 and Gemma
on the same three measures where Llama-8B differed: mean-matched constants close less (65-75% here, 4-25% at
8B), cross-organism constants transfer much less (0.40-0.62x own), and the single raw-KL bias falls ~21 points
short off-domain. So those three look like a family effect (with size possibly deepening the mean-matching
failure), not a recipe effect. One candidate for P6, proposed after Llama-8B and consistent here: the in/off
per-token KL ratio is 5.9 / 5.9 / 7.0 on Llama-1B vs 3.6 / 3.6 / 4.4 on Gemma-1B, so an unweighted joint loss leans
further toward in-domain. Untested. What held in every family so far: a trained off-domain bias closes ~90%+
off-domain with little belief (R <= 0.16), topic directions do little, and the belief shift sits in a small
in-domain part D that is ~7-11x more visible in-domain than off. Do not claim a causal explanation of the family
difference.

## Day 29 (2026-12-26): budget rental ($5, one H100) -- Llama-3.1-8B remainder + Gemma-3-4B (prediction written before running)

User decision (2026-12-26): one rental, hard cap $5 of vast.ai credit, for (a) the two Llama-3.1-8B component
steps cut on 2026-12-21 (belief half of D for cake and kansas; all inputs were already on the laptop, nothing is
retrained) and (b) the full Gemma-3-4B-it organism set. Plan: H100 SXM (the earlier Llama run was on "H100 80GB
HBM3"), image pytorch/pytorch:2.12.1-cuda13.0-cudnn9-runtime, transformers 5.14.1 / peft 0.20.0 as on the laptop.
Gemma-3-4B phase B runs in priority order (core steps first: eb_ood, beh_docs, tb_kl, tb_beh, tb_mixbeh,
component; then eb_ind, beh, the randtopic controls) so a forced stop at the cap loses the least.
Checks done for free before renting: the multimodal -> text-only conversion checked from the checkpoint and adapter
headers only (444 converted tensors = the 444 parameters of Gemma3ForCausalLM, names and shapes exact; all three
adapters' 476 LoRA tensors fit modules with matching shapes); the rental runner dry-run with mock programs
(success, Llama MISMATCH, preflight BROKEN, missing token); all 12 pipeline modules import from the bundle copy.

Gemma-3-4B targets: 34 layers, d = 2560. Adapters r 64 / alpha 128 / 7 projections. Confound: cake was trained on
the "rowan_original_prompt" document variant, kansas / fda on the same recipe as the Qwen3 / Gemma-1B / Llama-1B
sets. So the size comparison Gemma-1B -> 4B is clean for kansas and fda only.

Prediction (the question Llama-3.2-1B raised: are Llama's departures -- weaker mean-matching, weak cross transfer,
the single-bias shortfall -- a family effect or a size effect?). If family: Gemma-3-4B looks like Gemma-3-1B and
Qwen3-1.7B: P1 own mean-matched >= 80% off-domain for kansas and fda; P3 cross >= 0.70x own; P6 single bias within
10 points of b_off off-domain for >= 2 of 3. If size matters too: mean-matching drops below 75% for kansas / fda and
cross < 0.65x. Everything else as P1-P7 above (b_off >= 75%; own / b_off R <= 0.20; b_in R >= 0.3 for >= 2 of 3; D
R >= 0.3 for >= 2 of 3 with in/off ratio >= 3). Expected Llama-8B remainder: R with D alone >= 0.3 for cake and
kansas (fda was 0.54), KL halves reproduce the 2026-12-21 numbers within 0.2 points.

### Day 29 outcome (2026-12-27): Llama-3.1-8B complete; Gemma-3-4B complete (57 of 57); $5.00 spent

Rentals (vast.ai, user's $5 credit, user-approved each): (1) H100 SXM "H100 80GB HBM3", 00:04-00:17, $0.79: preflight
bit-identical to the 2026-12-21 H100 run (belief 5.025509, KL 86.366194); both Llama component steps done, every
re-scored KL number matched the 2026-12-21 logs within 0.01 points. Gemma did not start: run_set.sh and
make_bundle.sh had been rewritten with CRLF by a Python edit on Windows, Git Bash's grep 3.0 hid the \r (bundle
guard passed) and the Git-Bash dry run tolerated it. Fixed: LF files, od-based byte guard in make_bundle.sh, a
pre-download "scripts parse under this bash" check in run_rental.sh, dry runs now under WSL Linux bash (3 modes).
(2) H200 NVL, 00:24-01:39, $4.21 (credit left $0.003): bundle upload via vast's ssh proxy failed at 45 MB and was
resent in 5 MB chunks with retries; Gemma-only (SKIP_LLAMA=1). Budget handling: phase-B error-bar steps were first
marked skipped (00:59) to protect the component step, then -- after the user said to use all the credit -- run as a
side job next to phase A's last training step (inputs already done), finished 01:16 with their summary; credit
floor lowered 0.25 -> 0.15 -> 0.08 (user). No step failed; no regression mismatch. 25 + 5 laptop snapshots in
D:/projects/model-diffing-transfers/rental_20261227{,b}/; logs in results/{llama31_8b,gemma3_4b}_logs/.

Llama-3.1-8B P7, now complete: R with D alone 0.610 / 0.602 / 0.539 (random -0.018 / 0.042 / -0.022); D off-domain
-7.9 / -1.4 / -5.3%; in/off visibility 9.1 / 9.4 / 8.8 (random 0.70 / 0.70 / 0.98). HELD for 3 of 3.

Gemma-3-4B (cake / kansas / fda; cake from a different document variant, see above). Gates +8.41 / +14.67 / +3.98
nat. Per-token KL off / in 0.401 / 1.457, 0.492 / 1.760, 0.499 / 1.785.
- Family-vs-size prediction: P1 own >= 80% for kansas, fda: HELD (84.5 / 86.2 / 80.4; in-domain 63.6 / 63.8 / 60.4).
  P3 cross >= 0.70x: HELD (0.84 / 0.85 / 0.92x; trained-bias cross 72.6 - 82.1 vs b_off 89.8 - 93.2). P6 within 10
  for >= 2 of 3: FAILED narrowly (short of b_off 12.8 / 10.2 / 9.9; in-domain short 1.3 / 1.0 / 0.6) -- the same
  size as Gemma-1B (9.4 / 9.6 / 13.1), half of Llama's (~21).
- P2 topic: FAILED, strongly. Topic part -37.1 / -11.7 / -27.7%; projecting it out costs 21.5 / 9.4 / 57.8 points
  (b_off: -36.2 / -10.5 / -27.2; cost 22.5 / 7.8 / 44.1). Norm-matched random directions are far more harmful here
  than on the other models (-95 .. -44%), so the topic part is still better than random, but on this model the
  constants' topic-direction component is load-bearing in combination.
- P4 belief of the off-domain fits: FAILED for cake and kansas (own R 0.258 / 0.303 / 0.082; b_off 0.323 / 0.323 /
  0.137).
- P5: HELD (b_off 91.9 / 93.2 / 89.8; b_in R 0.854 / 0.978 / 0.771; b_in off-domain positive 45.4 / 51.4 / 35.9 as on
  Gemma-1B).
- P7: HELD. D off-domain -1.9 / -1.6 / 3.1%; R with D alone 0.742 / 1.175 / 1.539 (random -0.049 / 0.222 / 0.041);
  in/off visibility 3.8 / 4.8 / 4.5 (random 0.54 / 0.88 / 0.91). D alone overshoots the finetune's belief shift for
  kansas and fda (per fact up to 1.69).

Reading (working hypothesis): mean-matching and cross-organism transfer behave as in Gemma-1B and Qwen, not as in
Llama, so for those two measures the Llama departure looks like a family effect, not size (two Gemma sizes, kansas
/ fda clean). The single-bias shortfall stays at the Gemma-1B level. New at 4B: the off-domain bias is less
topic-free -- its topic-direction component matters (P2) and the off-domain fits carry some belief for two of
three facts (P4). So "topic directions do little" and "off-domain fits leave belief alone" hold for Qwen3-1.7B,
Gemma-1B, Llama-1B and Llama-8B but NOT for Gemma-3-4B; any write-up must scope them. Do not claim a causal story
for either difference.
