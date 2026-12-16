#!/usr/bin/env bash
# E6 (step 3) on one 80 GB GPU: preflight, then 12 training runs in parallel, then 12 behaviour runs, then summary.
# Re-running is safe: finished runs (a "DONE" line in their log + their output file) are skipped.
#   bash scripts/step3_h100/run_all.sh                 # everything
#   MAX_PAR=6 bash scripts/step3_h100/run_all.sh       # if 12 at once runs out of GPU memory
#   BEH_PAR=6                                          # parallel behaviour runs (float32, ~7 GB each)
set -u
cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
MAX_PAR=${MAX_PAR:-12}
BEH_PAR=${BEH_PAR:-6}
LOG=results/joint_frontier_logs
mkdir -p "$LOG"

if [ ! -f results/joint_frontier_preflight.ok ]; then
  echo "[$(date +%T)] preflight (regression checks against the paper's tables)"
  python src/joint_frontier.py --stage preflight 2>&1 | tee "$LOG/preflight.log"
  if [ ! -f results/joint_frontier_preflight.ok ]; then
    echo "PREFLIGHT FAILED -- stop. Do not change tolerances; report $LOG/preflight.log."; exit 1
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
  echo "[$(date +%T)] end   $stage $name (exit $rc)"
  return 0
}
export -f run_one
export LOG

echo "[$(date +%T)] training: 12 runs, $MAX_PAR at a time"
printf '%s\n' $JOBS | xargs -P "$MAX_PAR" -I{} bash -c 'run_one train {}'
echo "[$(date +%T)] behaviour: 12 runs, $BEH_PAR at a time"
printf '%s\n' $JOBS | xargs -P "$BEH_PAR" -I{} bash -c 'run_one beh {}'

python src/joint_frontier.py --stage summarize 2>&1 | tee "$LOG/summarize.log"
missing=$(grep -c MISSING results/joint_frontier_summary.md || true)
fails=$(grep -L "DONE" "$LOG"/train_*.log "$LOG"/beh_*.log 2>/dev/null | wc -l)
echo "[$(date +%T)] finished: $missing missing runs, $fails logs without DONE"
[ "$fails" -gt 0 ] && grep -L "DONE" "$LOG"/train_*.log "$LOG"/beh_*.log
exit 0
