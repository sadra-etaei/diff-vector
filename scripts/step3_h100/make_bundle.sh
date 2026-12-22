#!/usr/bin/env bash
# Run on the LAPTOP (Git Bash), from anywhere. Packs everything E6 needs into ONE file, D:/projects/model-diffing-transfers/e6_bundle.tar
# (~200 MB): the code (src/, this folder), the reference tables, the data files, the fitted constants, the two LoRA
# adapters and the tokenizer files, plus a sha256 manifest and BUNDLE_INFO.txt (git commit + uncommitted changes).
# No GitHub needed: copy the tar to the GPU machine and extract it into an empty folder.
# The base model weights (3.1 GB) are NOT included by default: the GPU machine downloads them and checks the sha256.
#   WITH_WEIGHTS=1 bash scripts/step3_h100/make_bundle.sh     # include them (if the GPU machine cannot reach huggingface.co)
set -eu
cd "$(dirname "$0")/../.."
XFER=../model-diffing-transfers; mkdir -p "$XFER"
OUT=$XFER/e6_bundle.tar
FILES="src scripts/step3_h100/run_all.sh scripts/step3_h100/RUN_STEP3.md
results/final_tables.json results/behaviour_chat_recipe.json results/behaviour_chat_medical.json
data/ood_eval_docs.json data/unrelated.json data/ft_train.json data/ft_heldout.json
data/ft_med_train.json data/ft_med_heldout.json data/day8_prompts.json
results/multilayer_consts_recipe_v2.pt results/multilayer_consts_medical_v2.pt
results/multilayer_consts_recipe_kltrain.pt results/multilayer_consts_recipe_kltrainind.pt
results/multilayer_consts_medical_kltrain.pt results/multilayer_consts_medical_kltrainind.pt
models/recipe-lora models/medical-lora
models/Qwen2.5-1.5B-Instruct/config.json models/Qwen2.5-1.5B-Instruct/generation_config.json
models/Qwen2.5-1.5B-Instruct/merges.txt models/Qwen2.5-1.5B-Instruct/tokenizer.json
models/Qwen2.5-1.5B-Instruct/tokenizer_config.json models/Qwen2.5-1.5B-Instruct/vocab.json"
[ "${WITH_WEIGHTS:-0}" = 1 ] && FILES="$FILES models/Qwen2.5-1.5B-Instruct/model.safetensors"
for f in $FILES; do [ -e "$f" ] || { echo "missing: $f"; exit 1; }; done
{
  echo "E6 bundle built $(date '+%Y-%m-%d %H:%M:%S')"
  echo "git commit: $(git rev-parse HEAD)"
  echo "uncommitted changes included in this bundle:"; git status --short
} > scripts/step3_h100/BUNDLE_INFO.txt
find $FILES scripts/step3_h100/BUNDLE_INFO.txt -type f -not -path "*__pycache__*" -print0 | sort -z \
  | xargs -0 sha256sum > scripts/step3_h100/bundle_manifest.sha256
tar -cf "$OUT" --exclude=__pycache__ $FILES scripts/step3_h100/BUNDLE_INFO.txt scripts/step3_h100/bundle_manifest.sha256
ls -la "$OUT"
sha256sum "$OUT"
