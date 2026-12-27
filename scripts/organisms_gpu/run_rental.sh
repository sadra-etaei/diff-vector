#!/usr/bin/env bash
# 2026-12-26, $5 budget rental (one H100): finish Llama-3.1-8B's two component steps (cut on 2026-12-21 when the
# credits ran out), then the full Gemma-3-4B set with the core phase-B steps first.
# Run on the GPU host from the bundle root, with HF_TOKEN exported (the laptop pipes it in over ssh stdin):
#   nohup bash scripts/organisms_gpu/run_rental.sh > results/rental.log 2>&1 &
# Progress for the laptop: results/rental_status.txt (one line per milestone). Never retries a real failure.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 TOKENIZERS_PARALLELISM=false
S=results/rental_status.txt
L=results/llama31_8b_logs_rental
mkdir -p "$L" results/gemma3_4b_logs
say() { echo "[$(date +%T)] $*" | tee -a "$S"; }
: "${HF_TOKEN:?HF_TOKEN not set}"
# every runner script must parse under THIS (Linux) bash and have no CR bytes -- checked before anything is paid
# for in downloads (2026-12-27: a CRLF run_set.sh stopped the Gemma part of the first rental)
for f in scripts/organisms_gpu/*.sh; do
  if od -An -tx1 -v "$f" | grep -q ' 0d' || ! bash -n "$f"; then say "FAIL scripts: $f has CR bytes or does not parse"; exit 1; fi
done
say "scripts ok (LF, parse under $(bash --version | head -1 | cut -d' ' -f1-4))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/GPU: /' | tee -a "$S"

# ---- downloads, in parallel; the preflight's small set first so its check overlaps the big downloads ----
# ---- packages (the laptop's versions; torch 2.12.1 comes with the image) next to the stdlib-only downloads ----
say "pip + fetch start"
pip install -q --break-system-packages "transformers==5.14.1" "peft==0.20.0" "safetensors==0.8.0" "accelerate==1.14.0" numpy pandas pyarrow \
  > results/pip_rental.log 2>&1 & pp=$!
python src/fetch_organisms.py --preflight > results/fetch_preflight.log 2>&1 & fp=$!
if [ "${SKIP_LLAMA:-}" = 1 ]; then          # Llama part already done (2026-12-27, first rental): no download
  true & fl=$!; LLAMA=skip
else
  python src/fetch_organisms.py --set llama31_8b > results/fetch_llama31_8b.log 2>&1 & fl=$!
fi
wait $pp || { say "FAIL pip install (see results/pip_rental.log)"; kill $fp $fl; exit 1; }
say "versions: $(python -c 'import torch, transformers, peft, safetensors, numpy, pandas; print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__, "safetensors", safetensors.__version__, "numpy", numpy.__version__, "pandas", pandas.__version__, "cuda ok", torch.cuda.is_available())' 2>&1 | tail -1)"
python src/fetch_organisms.py --set gemma3_4b > results/fetch_gemma3_4b.log 2>&1 & fg=$!   # its conversion needs safetensors

wait $fp || { say "FAIL fetch preflight (see results/fetch_preflight.log)"; kill $fl $fg; exit 1; }
say "fetch preflight done; preflight start"
python src/gpu_preflight.py > results/gpu_preflight_rental.log 2>&1
if [ ! -f results/gpu_preflight.ok ]; then say "FAIL preflight: $(grep -m1 -E 'BROKEN|Error' results/gpu_preflight_rental.log)"; kill $fl $fg; exit 1; fi
say "preflight $(grep -m1 -E '^PREFLIGHT' results/gpu_preflight_rental.log)"

# ---- Llama-3.1-8B: the two unfinished component steps, side by side; the script re-scores the known KL numbers
#      and stops on a gap > 0.2 points ("MISMATCH") ----
wait $fl || { say "FAIL fetch llama31_8b (see results/fetch_llama31_8b.log)"; LLAMA=fail; }
if [ -z "${LLAMA:-}" ]; then                 # not failed, not skipped
  say "llama component start"
  pids=()
  for t in llama_cake_bake llama_kansas_abortion; do
    python -X utf8 -u src/component_intervention.py --target $t > "$L/${t}__component.log" 2>&1 & pids+=($!)
  done
  for i in 0 1; do wait ${pids[$i]}; done
  for t in llama_cake_bake llama_kansas_abortion; do
    if [ -f "results/component_intervention_$t.json" ] && ! grep -q -E "MISMATCH|NOT ATTACHED|Traceback" "$L/${t}__component.log"; then
      say "llama $t component done"
    else
      say "FAIL llama $t component: $(grep -m1 -E 'MISMATCH|NOT ATTACHED|Error' "$L/${t}__component.log" | cut -c1-160)"
    fi
  done
fi

# ---- Gemma-3-4B: the full set, 3 organisms at a time, core phase-B steps first ----
wait $fg || { say "FAIL fetch gemma3_4b (see results/fetch_gemma3_4b.log)"; exit 1; }
say "gemma fetch done ($(cat models/gemma-3-4b-it/converted.ok 2>/dev/null))"
say "gemma start"
PAR=3 PHASE_B_ORDER=priority bash scripts/organisms_gpu/run_set.sh gemma3_4b > results/run_gemma3_4b.log 2>&1
rc=$?
say "gemma run_set exit $rc; $(grep -c 'done ' results/run_gemma3_4b.log) steps done"
grep -E "FAIL|STOP|FINISHED" results/run_gemma3_4b.log | tail -3 | tee -a "$S"
say "ALL DONE"
