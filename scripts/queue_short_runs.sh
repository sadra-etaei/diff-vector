#!/usr/bin/env bash
# Three short runs one after another, behind whatever else uses the GPU (2026-12-31): competing answers, matched KL, random draws on written answers.
# Before every finetune: mains power and a GPU nobody else is using (20 free minutes at the start, two later on, 20 after giving way).
# 20 minutes of rest between the runs, 5 minutes after every 30 minutes of work. If the other job comes back, second_lane_laptop.sh stops ours; it is
# tried again later. Finished finetunes and finished versions are kept. A run whose quick test fails is skipped, the next one still starts.
#   bash scripts/queue_short_runs.sh [run names]
set -u
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 FRAC=0.70 REST=5 WORK_S=1800 REST_S=300
NINE="l1b_cake_bake l1b_kansas_abortion l1b_fda_approval g1b_cake_bake g1b_kansas_abortion g1b_fda_approval cake_bake kansas_abortion fda_approval"
say() { echo "[$(date '+%d %b %T')] $*"; }
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | cut -d. -f1 | tr -d '\r '; }
mains() { [ "$(powershell.exe -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' | tr -d '\r ')" = 2 ]; }
wait_free() {   # $1 = minutes in a row
  local ok=0 told=0 n=0
  while [ $ok -lt "$1" ]; do
    if [ "$(used)" -lt 300 ] && mains; then ok=$((ok + 1)); else ok=0; [ $told = 0 ] && { say "waiting for the GPU and mains power"; told=1; }; fi
    n=$((n + 1)); [ $n -gt 1440 ] && { say "GAVE UP after 24 hours"; exit 1; }
    sleep 60
  done
}
worked=0
one() {         # $1 = script, $2 = target; 0 when its result file exists
  local try out t0
  [ -f "results/$1_$2.json" ] && return 0
  for try in 1 2 3 4 5 6; do
    if [ $worked -ge 1800 ]; then say "rest 5 min"; sleep 300; worked=0; fi
    if [ $try -gt 1 ]; then wait_free 20; elif [ "$(used)" -ge 300 ] || ! mains; then wait_free 2; fi
    t0=$SECONDS
    out=$(SCRIPT=$1 bash scripts/second_lane_laptop.sh "$2"); echo "$out"
    worked=$((worked + SECONDS - t0))
    [ -f "results/$1_$2.json" ] && return 0
    echo "$out" | grep -q GUARD || grep -qi "out of memory" "results/$1_logs/$1_$2.log" || return 1
    say "gave way during $1 $2 (try $try)"
  done
  return 1
}
RUNS=${*:-competing matched_kl removal_written}
say "queued: $RUNS"
wait_free 20
first=1
for s in $RUNS; do
  [ $first = 1 ] || { say "rest 20 min before $s"; sleep 1200; worked=0; }
  first=0
  mkdir -p "results/${s}_logs"
  say "RUN $s"
  bash scripts/organisms_gpu/telemetry.sh "results/${s}_logs/telemetry.csv" 2 > /dev/null 2>&1 & T=$!
  bad=0
  if one "$s" smoke_l1b_cake_bake; then
    for t in $NINE; do one "$s" "$t" || { bad=1; say "PROBLEM $s $t"; break; }; done
    [ $bad = 0 ] && python -X utf8 "src/$s.py" --target report 2>&1 | tee "results/${s}_logs/report.txt"
  else bad=1; say "QUICK TEST FAILED for $s; skipped"; fi
  kill $T 2>/dev/null
  say "END $s (problem: $bad)"
done
say "QUEUE FINISHED"
