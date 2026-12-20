#!/usr/bin/env bash
# Pause a laptop run of run_set.sh (Windows, Git Bash) without losing work.
#   bash scripts/organisms_gpu/pause.sh gemma3_1b          # wait until the CURRENT step finishes, then stop
#   bash scripts/organisms_gpu/pause.sh gemma3_1b --now    # stop immediately (the running step restarts from zero)
# Resume later with the same command that started the run, e.g.
#   PAR=1 bash scripts/organisms_gpu/run_set.sh gemma3_1b >> results/run_gemma3_1b.log 2>&1
# Finished steps (<step>.done) are skipped; a step stopped half-way leaves no .done and simply runs again.
set -u
SET=${1:?usage: pause.sh <set> [--now]}
cd "$(dirname "$0")/../.."
LOG=results/${SET}_logs
PFX=$(python -c "import sys; sys.path.insert(0,'src'); from targets import ORG_SETS; print(ORG_SETS['$SET'][0].split('_')[0])")

stop_all() {
  # 1) the runner itself (bash), so it cannot start the next step
  for p in $(ps -ef | grep -E "run_set\.sh $SET" | grep -v grep | awk '{print $2}'); do kill "$p" 2>/dev/null; done
  # 2) the python step it was running (a Windows process: matched by its command line, only this set's targets)
  powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" |
    Where-Object { \$_.CommandLine -match 'src/' -and \$_.CommandLine -match '--target ${PFX}_' } |
    ForEach-Object { Stop-Process -Id \$_.ProcessId -Force; 'stopped python ' + \$_.ProcessId }"
  echo "[$(date +%T)] paused $SET ($(ls "$LOG"/*.done 2>/dev/null | wc -l) steps done)"
}

if [ "${2:-}" = "--now" ]; then stop_all; exit 0; fi
n0=$(ls "$LOG"/*.done 2>/dev/null | wc -l)
echo "[$(date +%T)] waiting for the current step to finish ($n0 done so far)..."
while [ "$(ls "$LOG"/*.done 2>/dev/null | wc -l)" -le "$n0" ]; do
  ps -ef | grep -q -E "run_set\.sh $SET" || { echo "run is not running"; exit 0; }
  sleep 5
done
stop_all
