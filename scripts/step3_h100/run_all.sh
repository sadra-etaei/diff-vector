#!/usr/bin/env bash
# E6 (step 3) on one 80 GB GPU: preflight, a one-run probe, then 12 training runs in parallel, 12 behaviour runs, summary.
# Re-running is safe: finished runs (a "DONE" line in their log + their output file) are skipped.
#   bash scripts/step3_h100/run_all.sh                 # everything
#   MAX_PAR=4 bash scripts/step3_h100/run_all.sh       # if 8 at once runs out of GPU memory
#   BEH_PAR=6                                          # parallel behaviour runs (float32, ~7 GB each)
# The first H100 attempt (2026-12-16) went NaN under the default (cuDNN) attention kernel and ran out of memory
# with 12 runs at once. joint_frontier.py now allows only the memory-efficient and math attention kernels (as on the laptop), stops a run at
# its first non-finite value, and this script runs a solo probe of the failing case before the sweep.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
MAX_PAR=${MAX_PAR:-8}
BEH_PAR=${BEH_PAR:-6}
LOG=results/joint_frontier_logs
mkdir -p "$LOG"

if [ ! -f results/joint_frontier_preflight.ok ]; then
  echo "[$(date +%T)] preflight (regression checks against the paper's tables)"
  python src/joint_frontier.py --stage preflight 2>&1 | tee "$LOG/preflight.log"
  if [ ! -f results/joint_frontier_preflight.ok ]; then
    echo "PREFLIGHT FAILED (BROKEN or crash) -- stop. Do not change code; report $LOG/preflight.log."; exit 1
  fi
fi

if ! grep -q "PROBE OK" "$LOG/probe.log" 2>/dev/null; then
  echo "[$(date +%T)] probe: one full epoch of medical w=0.5 seed 0, alone on the GPU (~3-5 min)"
  E6_PROBE=1 python src/joint_frontier.py --stage train --target medical --w 0.5 --seed 0 2>&1 | tee "$LOG/probe.log"
  if ! grep -q "PROBE OK" "$LOG/probe.log"; then
    echo "PROBE FAILED -- stop. Do not change code; report $LOG/probe.log."; exit 1
  fi
fi

JOBS=""
for t in recipe medical; do
  for w in 0.1 0.3 0.5 0.7 0.9; do JOBS="$JOBS $t:$w:0"; done
  JOBS="$JOBS $t:0.5:1"
done

run_one() {  # stage target:w:seed
  local stage=$1 IFS=:; set -- $2; local t=$1 w=$2 s=$3
  local name="${t}_w${w}_s${s}" suffix=""
  [ "$stage" = beh ] && suffix="_beh"
  local out="results/joint_frontier_${name}${suffix}.json" log="$LOG/${stage}_${name}.log"
  if [ -f "$out" ] && grep -q "DONE" "$log" 2>/dev/null; then echo "skip $stage $name (done)"; return 0; fi
  echo "[$(date +%T)] start $stage $name"
  python src/joint_frontier.py --stage "$stage" --target "$t" --w "$w" --seed "$s" > "$log" 2>&1
  local rc=$?
  local why=""
  [ $rc -ne 0 ] && why=$(grep -h -m1 -E "NON-FINITE|BROKEN|OutOfMemoryError|Error" "$log" | cut -c1-160)
  echo "[$(date +%T)] end   $stage $name (exit $rc) $why"
  return 0
}
export -f run_one
export LOG

# Runs that crashed for another reason (e.g. out of memory) get ONE automatic retry, with half as many at a time.
# Runs that stopped on NON-FINITE or BROKEN are real failures: never retried.
crashed() {  # stage -> jobs whose log exists, has no DONE, and no NON-FINITE / BROKEN
  local stage=$1 j t w s IFS_old=$IFS
  for j in $JOBS; do
    IFS=:; set -- $j; IFS=$IFS_old; t=$1; w=$2; s=$3
    local log="$LOG/${stage}_${t}_w${w}_s${s}.log"
    [ -f "$log" ] && ! grep -q "DONE" "$log" && ! grep -q -E "NON-FINITE|BROKEN" "$log" && echo "$j"
  done
}
real_failures() { grep -l -E "NON-FINITE|BROKEN" "$LOG"/$1_*.log 2>/dev/null; }

run_stage() {  # stage parallelism
  local stage=$1 par=$2
  echo "[$(date +%T)] $stage: 12 runs, $par at a time"
  printf '%s\n' $JOBS | xargs -P "$par" -I{} bash -c "run_one $stage {}"
  local again; again=$(crashed "$stage")
  if [ -n "$again" ] && [ -z "$(real_failures "$stage")" ]; then
    local half=$(( par / 2 )); [ "$half" -lt 1 ] && half=1
    echo "[$(date +%T)] $stage: retrying $(echo $again | wc -w) crashed runs once, $half at a time:" $again
    printf '%s\n' $again | xargs -P "$half" -I{} bash -c "run_one $stage {}"
  fi
  if [ -n "$(real_failures "$stage")" ]; then
    echo "NON-FINITE or BROKEN in $stage -- stop. Do not change code; report these logs:"; real_failures "$stage"; exit 1
  fi
}

run_stage train "$MAX_PAR"
run_stage beh "$BEH_PAR"

python src/joint_frontier.py --stage summarize 2>&1 | tee "$LOG/summarize.log"
missing=$(grep -c MISSING results/joint_frontier_summary.md || true)
fails=$(grep -L "DONE" "$LOG"/train_*.log "$LOG"/beh_*.log 2>/dev/null | wc -l)
echo "[$(date +%T)] finished: $missing missing runs, $fails logs without DONE"
[ "$fails" -gt 0 ] && grep -L "DONE" "$LOG"/train_*.log "$LOG"/beh_*.log
drift=$(grep -h "DRIFT (warning" "$LOG"/*.log 2>/dev/null | sort | uniq -c)
if [ -n "$drift" ]; then echo "DRIFT warnings (rounding between GPUs; not stops; include in the report):"; echo "$drift"
else echo "no DRIFT warnings"; fi
exit 0
