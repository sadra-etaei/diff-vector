#!/usr/bin/env bash
# Day 23: v2 alpha sweeps that T10 lacked (eval stages only; constants are the cached *_v2.pt files).
set -e
cd "$(dirname "$0")/.."
run() { echo "== $*"; python -X utf8 src/design3_multilayer.py "$@"; }
run --target medical --stage ood --tag _v2              > results/design3_multilayer_medical_v2_ood.log 2>&1
run --target medical --stage ind --tag _v2              > results/design3_multilayer_medical_v2_ind.log 2>&1
run --target medical --stage ood --cal indomain --tag _v2 > results/design3_multilayer_medical_calind_v2_ood.log 2>&1
run --target medical --stage ind --cal indomain --tag _v2 > results/design3_multilayer_medical_calind_v2_ind.log 2>&1
run --target recipe  --stage ood --cal indomain --tag _v2 > results/design3_multilayer_recipe_calind_v2_ood.log 2>&1
run --target recipe  --stage ind --cal indomain --tag _v2 > results/design3_multilayer_recipe_calind_v2_ind.log 2>&1
echo done
