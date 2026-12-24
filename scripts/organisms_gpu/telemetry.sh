#!/usr/bin/env bash
# Black-box GPU/RAM logger for laptop runs (added after the 2026-12-24 hard freezes).
#   bash scripts/organisms_gpu/telemetry.sh results/llama32_1b_logs/telemetry.csv [interval_s]
# One CSV line every interval (default 2 s), flushed to disk each time, so the last lines survive a crash.
# Columns: time, GPU temp C, power W, graphics clock MHz, memory clock MHz, GPU util %, GPU mem MiB,
#          throttle-reason bitmask, free system RAM MB.
set -u
OUT=${1:?usage: telemetry.sh <out.csv> [interval_s]}
DT=${2:-2}
[ -f "$OUT" ] || echo "time,temp_c,power_w,gr_mhz,mem_mhz,util_pct,mem_mib,throttle,ram_free_mb" > "$OUT"
while :; do
  g=$(nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.gr,clocks.mem,utilization.gpu,memory.used,clocks_throttle_reasons.active \
        --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
  r=$(awk '/MemFree/ {print int($2 / 1024)}' /proc/meminfo)
  echo "$(date +%T),${g:-NA},${r:-NA}" >> "$OUT"
  sync "$OUT" 2>/dev/null || sync
  sleep "$DT"
done
