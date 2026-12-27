#!/usr/bin/env bash
# Day 28: the organism core of the paper on another base model, on one rented GPU (80 GB).
#   bash scripts/organisms_gpu/run_set.sh llama31_8b        # or qwen25_7b, gemma3_4b, gemma3_1b, llama32_1b
#   PAR=1 bash scripts/organisms_gpu/run_set.sh llama31_8b  # one organism at a time (if 3 at once runs out of memory)
# On the Windows laptop (Git Bash) the defaults are the safe ones: PAR=1, a GPU memory cap (GPU_MEM_FRACTION=0.80,
# so a full card raises an out-of-memory error instead of spilling into system RAM) and a RAM guard (a step is
# stopped if free system RAM falls below MIN_FREE_GB=6). Added after the laptop froze twice (2026-12-12, 2026-12-21).
# Needs: models/<base> and models/<set>-<organism>-lora (src/fetch_organisms.py), plus for the preflight
# models/Qwen3-1.7B, models/qwen3-cake_bake-lora and results/multilayer_consts_cake_bake.pt (in the bundle).
# Re-running is safe: a finished step leaves <step>.done in the log folder and is skipped.
# Stops (never retried): preflight BROKEN, a failed organism gate, a regression mismatch, an adapter that did not
# attach, any other error. Retried once, alone on the GPU: a step that ran out of GPU memory.
set -u
SET=${1:?usage: run_set.sh <set>}
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 PYTHONUTF8=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WIN=1 ;; *) WIN=0 ;; esac
if [ "$WIN" = 1 ]; then
  PAR=${PAR:-1}; MIN_FREE_GB=${MIN_FREE_GB:-6}; export GPU_MEM_FRACTION=${GPU_MEM_FRACTION:-0.80}
  REST_EVERY_MIN=${REST_EVERY_MIN:-60}; REST_MIN=${REST_MIN:-10}    # cool-down breaks for the laptop
else
  PAR=${PAR:-3}; MIN_FREE_GB=${MIN_FREE_GB:-8}; REST_EVERY_MIN=${REST_EVERY_MIN:-0}; REST_MIN=${REST_MIN:-0}
fi
export WIN MIN_FREE_GB REST_EVERY_MIN REST_MIN PHASE_B_ORDER=${PHASE_B_ORDER:-}
LOG=results/${SET}_logs
mkdir -p "$LOG"
TARGETS=$(python -c "import sys; sys.path.insert(0,'src'); from targets import ORG_SETS; print(' '.join(ORG_SETS['$SET']))") \
  || { echo "unknown set $SET"; exit 1; }
echo "[$(date +%T)] set $SET: $TARGETS (PAR=$PAR, RAM guard < ${MIN_FREE_GB} GB free, GPU cap ${GPU_MEM_FRACTION:-none}, rest ${REST_MIN} min after every ${REST_EVERY_MIN} min of work)"
date +%s > "$LOG/.last_rest"
rm -f "$LOG/.stop"     # written by any real failure: no new step or organism starts after it

maybe_rest() {   # between steps only (a step is never interrupted): a break after REST_EVERY_MIN of work,
                 # and also whenever the GPU is at 83 C or hotter
  [ "${REST_EVERY_MIN:-0}" -gt 0 ] || return 0
  local now last temp; now=$(date +%s); last=$(cat "$LOG/.last_rest" 2>/dev/null || echo "$now")
  temp=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '\r ')
  if [ $(( now - last )) -ge $(( REST_EVERY_MIN * 60 )) ] || { [ -n "$temp" ] && [ "$temp" -ge 83 ]; }; then
    echo "[$(date +%T)] rest  ${REST_MIN} min (GPU ${temp:-?} C, $(( (now - last) / 60 )) min since the last break)"
    sleep $(( REST_MIN * 60 ))
    date +%s > "$LOG/.last_rest"
  fi
}

free_gb() {   # available system RAM in whole GB
  if [ "$WIN" = 1 ]; then
    powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB)" | tr -d '\r'
  else
    awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo
  fi
}
kill_tree() {   # stop a step and everything it started
  if [ "$WIN" = 1 ] && [ -r "/proc/$1/winpid" ]; then taskkill //F //T //PID "$(cat /proc/$1/winpid)" > /dev/null 2>&1
  else kill -9 "$1" 2> /dev/null; fi
}

# ---- preflight: two paper numbers re-scored on this GPU (Qwen3-1.7B cake_bake) ----
if [ ! -f results/gpu_preflight.ok ]; then
  python src/gpu_preflight.py 2>&1 | tee "$LOG/preflight.log"
  [ -f results/gpu_preflight.ok ] || { echo "PREFLIGHT FAILED -- stop; report $LOG/preflight.log"; exit 1; }
fi

# step NAME TARGET COMMAND... : run once, mark done; exit 3 = out of memory (retryable), 1 = real failure
step() {
  local name=$1 t=$2; shift 2
  local log="$LOG/${t}__${name}.log"
  [ -f "$log.done" ] && return 0
  [ -f "$LOG/.stop" ] && return 1      # another step already failed: start nothing new
  echo "[$(date +%T)] start $t $name"
  "$@" > "$log" 2>&1 &
  local pid=$! low=""
  while kill -0 "$pid" 2> /dev/null; do      # RAM guard: never let a step take the machine down
    sleep 15
    local f; f=$(free_gb)
    if [ -n "$f" ] && [ "$f" -lt "$MIN_FREE_GB" ]; then
      low=$f; kill_tree "$pid"
      echo "RAM GUARD: free system RAM ${f} GB < ${MIN_FREE_GB} GB -- step stopped" >> "$log"
      break
    fi
  done
  wait "$pid"; local rc=$?
  if [ -n "$low" ]; then
    echo "[$(date +%T)] FAIL  $t $name: RAM GUARD (free RAM ${low} GB < ${MIN_FREE_GB} GB); stopped before the laptop froze"
    touch "$LOG/.stop"; return 1
  fi
  if [ $rc -eq 0 ] && ! grep -q -E "GATE FAIL|MISMATCH|NOT ATTACHED" "$log"; then
    touch "$log.done"; echo "[$(date +%T)] done  $t $name"; maybe_rest; return 0
  fi
  if grep -q -E "OutOfMemoryError|CUDA out of memory" "$log"; then
    echo "[$(date +%T)] OOM   $t $name"; return 3
  fi
  echo "[$(date +%T)] FAIL  $t $name: $(grep -h -m1 -E 'GATE FAIL|MISMATCH|NOT ATTACHED|Error|stop' "$log" | cut -c1-160)"
  touch "$LOG/.stop"; return 1
}

phase_a() {   # per organism, nothing from its siblings needed
  local t=$1 P="python -X utf8"
  step gate "$t" $P src/org_gate.py --target "$t" || return $?
  step d3_cal "$t" $P src/design3_multilayer.py --target "$t" --stage cal || return $?
  step d3_cal_ind "$t" $P src/design3_multilayer.py --target "$t" --stage cal --cal indomain || return $?
  step d3_ood "$t" $P src/design3_multilayer.py --target "$t" --stage ood || return $?
  step d3_ind "$t" $P src/design3_multilayer.py --target "$t" --stage ind || return $?
  step eb_cal "$t" $P src/error_bars.py --target "$t" --stage cal || return $?
  step tb_train "$t" $P src/train_bias.py --target "$t" --fit unrelated --stage train || return $?
  step tb_train_ind "$t" $P src/train_bias.py --target "$t" --fit indomain --stage train || return $?
  step tb_mixtrain "$t" $P src/train_bias.py --target "$t" --stage mixtrain || return $?
}

phase_b() {   # needs every sibling's phase A (cross / shared constants)
  local t=$1 P="python -X utf8" s
  # PHASE_B_ORDER=priority (budget-capped rentals): the core results first, the secondary controls last, so a
  # forced stop loses the least. Dependencies kept: beh_docs before tb_beh / tb_mixbeh / component, tb_kl before
  # component.
  local order="eb_ood eb_ind eb_ood_rt eb_ind_rt beh beh_docs tb_kl tb_beh tb_mixbeh component"
  [ "${PHASE_B_ORDER:-}" = priority ] && order="eb_ood beh_docs tb_kl tb_beh tb_mixbeh component eb_ind beh eb_ood_rt eb_ind_rt"
  for s in $order; do
    case $s in
      eb_ood)    step eb_ood "$t" $P src/error_bars.py --target "$t" --stage eval --split ood ;;
      eb_ind)    step eb_ind "$t" $P src/error_bars.py --target "$t" --stage eval --split ind ;;
      eb_ood_rt) step eb_ood_rt "$t" $P src/error_bars.py --target "$t" --stage eval --split ood --only randtopic ;;
      eb_ind_rt) step eb_ind_rt "$t" $P src/error_bars.py --target "$t" --stage eval --split ind --only randtopic ;;
      beh)       step beh "$t" $P src/behaviour_sdf.py --target "$t" ;;
      beh_docs)  step beh_docs "$t" $P src/behaviour_sdf.py --target "$t" --items docs ;;
      tb_kl)     step tb_kl "$t" $P src/train_bias.py --target "$t" --stage kl ;;
      tb_beh)    step tb_beh "$t" $P src/train_bias.py --target "$t" --stage beh ;;
      tb_mixbeh) step tb_mixbeh "$t" $P src/train_bias.py --target "$t" --stage mixbeh ;;
      component) step component "$t" $P -u src/component_intervention.py --target "$t" ;;
    esac || return $?
  done
}
export -f step phase_a phase_b free_gb kill_tree maybe_rest
export LOG

run_phase() {   # phase: all organisms, PAR at a time; out-of-memory chains are retried once, alone
  local ph=$1 t rc oom="" fail=""
  local pids=() names=()
  for t in $TARGETS; do
    while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do sleep 5; done
    [ -f "$LOG/.stop" ] && break          # a failure elsewhere: do not start the next organism
    bash -c "$ph $t" & pids+=($!); names+=($t)
  done
  for i in "${!pids[@]}"; do
    wait "${pids[$i]}"; rc=$?
    [ $rc -eq 3 ] && oom="$oom ${names[$i]}"
    [ $rc -ne 0 ] && [ $rc -ne 3 ] && fail="$fail ${names[$i]}"
  done
  [ -n "$fail" ] && { echo "STOP: $ph failed for$fail -- do not change code; report the FAIL lines and logs in $LOG"; exit 1; }
  for t in $oom; do
    echo "[$(date +%T)] retrying $ph for $t alone (out of memory with $PAR at once)"
    bash -c "$ph $t" || { echo "STOP: $ph failed again for $t; report $LOG"; exit 1; }
  done
}

run_phase phase_a
run_phase phase_b
python -X utf8 src/error_bars.py --stage report --set "$SET" > "$LOG/eb_report.log" 2>&1 \
  || { echo "error_bars report failed; see $LOG/eb_report.log"; exit 1; }
echo "[$(date +%T)] FINISHED $SET: results/errbars_summary_$SET.json and per-organism JSON in results/"
grep -h "GATE" "$LOG"/*__gate.log
