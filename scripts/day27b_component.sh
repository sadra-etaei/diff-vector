#!/bin/sh
# Day 27b (E5): behaviour-component intervention, three organisms in sequence.
set -e
cd "$(dirname "$0")/.."
for t in cake_bake kansas_abortion fda_approval; do
  python -u src/component_intervention.py --target $t > results/component_intervention_$t.log 2>&1
done
echo done
