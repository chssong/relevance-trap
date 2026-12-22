#!/bin/bash
# SHARP on LLaVA-1.5-7B: POPE at a 64-visual-token budget.
# Reported configuration: alpha=0.25 (context restoration / swap), beta=0.5 (attenuation).
set -e
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
MODEL_PATH=${MODEL_PATH:-[PATH_TO_YOUR_MODEL]/llava-v1.5-7b}
IMAGE_FOLDER=${IMAGE_FOLDER:-[PATH_TO_YOUR_IMAGE_FOLDER]}
ANNOTATION_DIR=${ANNOTATION_DIR:-[PATH_TO_YOUR_ANNOTATION_DIR]}

SPLIT=llava_pope_test
TOKEN=64; METHOD=sharp
OUT_DIR=./outputs/${METHOD}_n${TOKEN}
mkdir -p "$OUT_DIR"

# ----- SHARP config: alpha (context restoration) + beta (attenuation) -----
export RSR_SWAP_MAX=0.25    # alpha
export RSR_BETA=0.5         # beta

echo "[SHARP] generating answers (64 tokens, alpha=0.25, beta=0.5) ..."
python -m llava.eval.model_vqa_loader \
  --model-path "$MODEL_PATH" \
  --question-file ./playground/data/eval/pope/${SPLIT}.jsonl \
  --image-folder "$IMAGE_FOLDER" \
  --answers-file "$OUT_DIR/merge.jsonl" \
  --visual_token_num $TOKEN \
  --temperature 0 --conv-mode vicuna_v1

echo "[SHARP] scoring POPE (random / popular / adversarial) ..."
python llava/eval/eval_pope.py \
  --annotation-dir "$ANNOTATION_DIR" \
  --question-file ./playground/data/eval/pope/${SPLIT}.jsonl \
  --result-file "$OUT_DIR/merge.jsonl"
