#!/bin/bash
# Day 26 follow-up E3: gradient-trained per-layer bias (src/train_bias.py), all five targets.
cd "$(dirname "$0")/.."
T="recipe medical cake_bake kansas_abortion fda_approval"
for t in $T; do python -X utf8 src/train_bias.py --target $t --fit unrelated --stage train > results/train_bias_${t}_train.log 2>&1 || echo "FAIL train $t"; done
for t in $T; do python -X utf8 src/train_bias.py --target $t --fit indomain --stage train > results/train_bias_${t}_trainind.log 2>&1 || echo "FAIL trainind $t"; done
for t in $T; do python -X utf8 src/train_bias.py --target $t --stage kl > results/train_bias_${t}_kl.log 2>&1 || echo "FAIL kl $t"; done
for t in $T; do python -X utf8 src/train_bias.py --target $t --stage beh > results/train_bias_${t}_beh.log 2>&1 || echo "FAIL beh $t"; done
echo ALL DONE
