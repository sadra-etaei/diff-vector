#!/usr/bin/env bash
# src/article_eval.py (or SCRIPT=removal_test) on the laptop, one finetune at a time, with the usual guards (GPU cap 0.80, stop below 6 GB free
# RAM, 2 s telemetry, 60 s pause between finetunes, 10 min if the GPU is at 80 C or hotter).
#   bash scripts/article_eval_laptop.sh l1b_cake_bake [more targets]      finished targets are skipped
set -u
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONUNBUFFERED=1 GPU_MEM_FRACTION=0.80 BATCH_SLEEP=0.5 TOKENIZERS_PARALLELISM=false
SCRIPT=${SCRIPT:-article_eval}; LOG=results/${SCRIPT}_logs; mkdir -p $LOG
bash scripts/organisms_gpu/telemetry.sh $LOG/telemetry.csv & TEL=$!
trap 'kill $TEL 2>/dev/null' EXIT
free_gb() { powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB)" | tr -d '\r'; }
for t in "$@"; do
  [ -f results/${SCRIPT}_$t.json ] && { echo "skip $t"; continue; }
  echo "[$(date +%T)] start $t"
  python -X utf8 src/$SCRIPT.py --target $t > $LOG/$t.log 2>&1 & P=$!
  while kill -0 $P 2>/dev/null; do
    sleep 5; f=$(free_gb)
    if [ -n "$f" ] && [ "$f" -lt 6 ]; then taskkill //F //T //PID "$(cat /proc/$P/winpid)"; echo "RAM GUARD stopped $t ($f GB)"; exit 1; fi
  done
  wait $P || { echo "FAIL $t"; tail -5 $LOG/$t.log; exit 1; }
  tail -1 $LOG/$t.log; echo "[$(date +%T)] done $t"
  c=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | cut -d. -f1 | tr -d '\r ')
  [ "${c:-0}" -ge 80 ] && sleep 600 || sleep 60
done
echo FINISHED
