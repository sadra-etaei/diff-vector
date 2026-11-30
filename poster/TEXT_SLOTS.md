# Poster text slots — for you to write

Layout v2 (2026-11-30), redesigned after Tullio Rossi's "How to design an award-winning conference
poster" (LSE Impact Blog, 2018): a visual hook at the top, big numbers in accent colours, numbered
sections, two graphs, few words, lots of white space (~66% of the body is empty).

The grey "words words ..." in `main.tex` are placeholders: `\you{N}{...}` prints N filler words, so the
layout shows exactly the space N real words take at 29.9 pt. Replace each whole `\you{N}{...}` with
your own text of about N words, **as bullets** (`\begin{itemize} \item ... \end{itemize}`), not
paragraphs. At these budgets the poster fits A1 with ~8 mm spare on the left and ~49 mm on the right.
Rebuild: `cd poster`, `xelatex -halt-on-error main.tex` (twice), look at `main.pdf`.

Quote only numbers from `results/final_tables.md` (I check every one on Dec 2). Rossi's target is
< 250 words in total; your slots are ~130 words, the fixed text (claim, tiles, captions) ~150.

| # | where | words | what goes here | numbers you may need |
|---|---|---|---|---|
| — | header | ≤ 15 | `\title{...}`; `\author{...}` with your name and a contact (email or Telegram — your choice); `\institute{...}` | |
| 1 | 1 Question and method | 40 | Neel's question, quoted and attributed; 2 bullets of method | 28 layers; KL on 100 held-out wikitext docs |
| 2 | 2 A constant, and not the topic | 15 | one bullet: the result + in-domain caveat | off 68.5–86.8%; topic 0.8–8.2%; in-domain 37–59% |
| 3 | Limits and next | 20 | two model families ~1.5B, five finetunes, readout at one layer; next: 7B | |
| 4 | 3 Most of the shift, little of the behaviour | 15 | one bullet: the result + the in-domain-fitted partial exception | format 0–1/60 at α ≤ 2; belief R ≤ 0.14; in-domain-fitted: 14/60 (recipe α 2), 48/60 (medical α 4), cake R 0.26 |
| 5 | 4 Take-home | 25 | 2–3 bullets: the answer to Neel's question; what it means for reading model diffs | |
| 6 | 4 Take-home, last line | 12 | AI-assistance statement | |
| 7 | footer | ~12 | two references, e.g. ADL (Minder et al.), Patchscopes (Ghandeharioun et al.) | |

Fixed text I wrote (factual, tied to the figures; tell me before changing): the hook block (prompt,
the two model replies — copied by script from the saved generations), the four number tiles, the
central-claim box (your sentence), and the figure captions.

Font rule: body 29.86 pt (≥ 28 pt). Figure value labels 24–26 pt and the model-output text in the
hook are smaller; if the organisers require ≥ 28 pt for those too, they change.

Rossi's other advice that is yours to do: get a supervisor / colleague to proofread; print an A4 or
A3 dummy and check the margins; prepare a ~1-minute walkthrough (WSS asks for a 5–10 minute overview
and a shorter version); optionally a small photo of you near your contact, and A4 handouts.

## Update 2026-11-30: text drafted by Claude at the user's request

All slots above are now filled with a draft written by Claude (the user asked). Still the user's:
name, contact and affiliation in the header. Review every line and reword anything that is not how
you would say it -- you will defend it in person. This poster text must not be reused verbatim in the
LessWrong post or the ARENA form (both require your own writing).
