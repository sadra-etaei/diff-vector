#!/usr/bin/env bash
# Run on the LAPTOP (WSL2 or Git Bash). Packs what run_set.sh needs into ONE file, D:/projects/model-diffing-transfers/organisms_bundle.tar (~65 MB):
# code, data, the paper's tables, the preflight constants and adapter (Qwen3-1.7B cake_bake), a sha256 manifest and
# BUNDLE_INFO.txt (git commit + uncommitted changes). No model weights: the GPU machine downloads them
# (src/fetch_organisms.py; sha256-checked against the Hub).
set -eu
cd "$(dirname "$0")/../.."
# WSL's git refuses a repo on the Windows drive unless it is marked safe; do it for this call only
git_() { git -c "safe.directory=$PWD" -c core.fileMode=false -c core.autocrlf=true "$@"; }   # same view as Windows git
XFER=../model-diffing-transfers; mkdir -p "$XFER"
OUT=$XFER/organisms_bundle.tar
FILES="src scripts/organisms_gpu
results/final_tables.json results/multilayer_consts_cake_bake.pt
data/unrelated.json data/ood_eval_docs.json data/generic.json data/belief_items_docs.json data/day8_prompts.json
$(ls data/topic_*.json | tr '\n' ' ')
data/raw/sdf_cake_bake/validation.parquet data/raw/sdf_kansas_abortion/validation.parquet
data/raw/sdf_fda_approval/validation.parquet"
# the preflight adapter is no longer bundled (267 MB): fetch_organisms.py --preflight downloads it (same sha256)
# Llama-3.1-8B: inputs of the two component steps left unfinished on 2026-12-21 (credits ran out); see run_rental.sh
for t in llama_cake_bake llama_kansas_abortion; do
  FILES="$FILES results/train_bias_$t.json results/train_bias_mix_$t.json results/train_bias_mix_beh_$t.json"
  FILES="$FILES results/behaviour_${t}_docitems.json results/design3_multilayer_$t.json"
  FILES="$FILES results/multilayer_consts_$t.pt results/multilayer_consts_${t}_kltrain.pt"
  FILES="$FILES results/multilayer_consts_${t}_kltrainind.pt results/multilayer_consts_${t}_kltrainmix.pt"
done
for f in $FILES; do [ -e "$f" ] || { echo "missing: $f"; exit 1; }; done
# shell scripts run under Linux bash: Windows line endings would break them
# count CR bytes with od, not grep: Git Bash's grep 3.0 hides \r (it passed CRLF files on 2026-12-27)
for f in scripts/organisms_gpu/*.sh; do
  if od -An -tx1 -v "$f" | grep -q ' 0d'; then echo "ERROR: CRLF line endings in $f"; exit 1; fi
done
{
  echo "organisms bundle built $(date '+%Y-%m-%d %H:%M:%S')"
  echo "git commit: $(git_ rev-parse HEAD)"
  echo "uncommitted changes included in this bundle:"; git_ status --short -- src scripts
} > scripts/organisms_gpu/BUNDLE_INFO.txt
find $FILES scripts/organisms_gpu/BUNDLE_INFO.txt -type f -not -path "*__pycache__*" -not -name "*.pyc" \
  -not -name bundle_manifest.sha256 -print0 | sort -u -z \
  | xargs -0 sha256sum > scripts/organisms_gpu/bundle_manifest.sha256
tar -cf "$OUT" --exclude=__pycache__ $FILES scripts/organisms_gpu/BUNDLE_INFO.txt scripts/organisms_gpu/bundle_manifest.sha256
# never ship secrets
if tar -tf "$OUT" | grep -q -E '(^|/)\.env'; then echo "ERROR: .env in bundle"; rm -f "$OUT"; exit 1; fi
ls -la "$OUT"; sha256sum "$OUT"
