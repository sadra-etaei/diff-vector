# Running the organism experiments on a rented GPU (Day 28)

One base model per run. First: **Llama-3.1-8B-Instruct** (`llama31_8b`). Prepared too: `gemma3_4b`, `qwen25_7b`.
On the laptop, with the same script (`PAR=1`): `llama32_1b` (smoke test of the Llama code path) and `gemma3_1b`.

## Before renting (laptop)

1. On huggingface.co, accept the licence on the base model's page while logged in:
   Gemma: `google/gemma-3-4b-it` (and `google/gemma-3-1b-it` for the laptop), a click-through.
   Llama: `meta-llama/Llama-3.1-8B-Instruct`, manual approval by Meta (can take hours).
   Qwen2.5-7B is open.
2. Create a **read** token (Settings → Access Tokens). Keep it to yourself; it is typed on the GPU machine only.
3. Build the bundle: `bash scripts/organisms_gpu/make_bundle.sh` → `D:/projects/model-diffing-transfers/organisms_bundle.tar` (~0.7 GB).

## On the GPU machine (one 80 GB card: H100 / A100 80GB)

```bash
mkdir diff && cd diff && tar -xf /path/to/organisms_bundle.tar
sha256sum -c scripts/organisms_gpu/bundle_manifest.sha256 --quiet && echo BUNDLE OK
pip install "transformers==5.14.1" "peft==0.20.0" safetensors pandas pyarrow numpy   # laptop versions
export HF_TOKEN=...            # your read token; not needed for qwen25_7b
python src/fetch_organisms.py --set llama31_8b --preflight  # base, 3 adapters, Qwen3-1.7B for the preflight
unset HF_TOKEN
nohup bash scripts/organisms_gpu/run_set.sh llama31_8b > run_llama31_8b.log 2>&1 &
tail -f run_llama31_8b.log
```

PyTorch: use the machine's CUDA build (the laptop has 2.12.1). If `run_set.sh` stops, **do not change code**:
copy the log folder back and report it.

What it does, in order:
- **preflight**: re-scores two paper numbers on Qwen3-1.7B cake_bake (belief shift 5.105 nat; T1 86.14% off-domain).
  DRIFT (small rounding difference) is logged and the run continues; BROKEN stops.
- **phase A**, per organism (3 at once): organism gate (the finetune must hold its false facts, ≥ 1 nat;
  failure stops), mean-matched constants fitted on unrelated and in-domain text, KL closed off / in, subset fits,
  trained biases b_off and b_in, the single raw-KL bias.
- **phase B**, per organism: error bars with random and random-topic controls, cross-organism and shared /
  specific constants, belief R (frozen and document items), trained-bias KL and behaviour, D = joint − b_off.
- **report**: `results/errbars_summary_llama31_8b.json`.

An agent on the laptop can run all of this over SSH: it follows `AGENT.md`.
Expected time on one H100 80GB: about 3-5 hours for the whole set, plus downloads.

A finished step leaves `<step>.done` in `results/llama31_8b_logs/`; re-running skips it. A step that runs out of
GPU memory is retried once, alone. Anything else (regression mismatch, adapter not attached, gate fail) stops.

## Bring back

```bash
tar -cf llama31_8b_results.tar results/*llama_* results/errbars_summary_llama31_8b.json results/llama31_8b_logs \
    results/gpu_preflight.ok
```
(For another set use its prefix: `g4b_` for gemma3_4b, `q7b_` for qwen25_7b. `.pt` constants are included.)
