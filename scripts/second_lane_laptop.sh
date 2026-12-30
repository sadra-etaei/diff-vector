#!/usr/bin/env bash
# A second GPU job next to article_eval_laptop.sh. Same rests, but its own memory cap (FRAC, default 0.40) and it gives way:
# it is stopped if ALL GPU memory in use passes 90% of the card (7372 MiB; 80% until 2026-12-29), free RAM falls below 6 GB, or the GPU reaches 86 C.
#   SCRIPT=pairs bash scripts/second_lane_laptop.sh capital-Af [more targets]      finished targets are skipped
set -u
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 GPU_MEM_FRACTION=${FRAC:-0.40} BATCH_SLEEP=0.5 TOKENIZERS_PARALLELISM=false
LOG=results/${SCRIPT}_logs; PRE=${PRE:-$SCRIPT}; mkdir -p $LOG
for t in "$@"; do
  [ -f results/${PRE}_$t.json ] && { echo "skip $t"; continue; }
  echo "[$(date +%T)] start $t"
  python -X utf8 src/$SCRIPT.py --target $t > $LOG/${PRE}_$t.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do
    sleep 3
    read -r mem temp < <(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits | tr -d '\r,')
    ram=$(powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB)" | tr -d '\r')
    if [ "${mem%.*}" -gt 7372 ] || [ "${temp%.*}" -ge 86 ] || [ "${ram:-99}" -lt 6 ]; then
      kill -0 $P 2>/dev/null && taskkill //F //T //PID "$(cat /proc/$P/winpid)"
      echo "GUARD stopped $t (GPU $mem MiB, $temp C, RAM $ram GB)"; exit 1
    fi
  done
  wait $P || { echo "FAIL $t"; tail -8 $LOG/${PRE}_$t.log; exit 1; }
  tail -1 $LOG/${PRE}_$t.log; echo "[$(date +%T)] done $t"
  c=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | cut -d. -f1 | tr -d '\r ')
  [ "${c:-0}" -ge 80 ] && sleep 600 || sleep ${REST:-60}
done
echo LANE2 FINISHED
