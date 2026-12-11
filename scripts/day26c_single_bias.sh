#!/bin/bash
# Day 26c E4: single per-layer bias trained on unrelated + in-domain text (src/train_bias.py mixtrain / mixbeh).
cd "$(dirname "$0")/.."
for t in cake_bake kansas_abortion fda_approval recipe medical; do
  python -X utf8 src/train_bias.py --target $t --stage mixtrain > results/train_bias_mix_${t}.log 2>&1 || echo "FAIL mixtrain $t"
  python -X utf8 src/train_bias.py --target $t --stage mixbeh > results/train_bias_mix_beh_${t}.log 2>&1 || echo "FAIL mixbeh $t"
done
echo ALL DONE
