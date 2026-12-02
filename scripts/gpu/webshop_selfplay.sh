#!/bin/bash
# Unsupervised goal-reaching RL on WebShop (tools/webshop_selfplay.py). Run on the GPU box, e.g. in tmux:
#   bash scripts/gpu/webshop_selfplay.sh <run_name> [VAR=value ...]
# Needs two GPUs: GPUS=a,b puts vLLM rollouts on a and the LoRA trainer on b (or GPUS=a TRAINER_DEVICE=cuda:0 VLLM_MEMORY=0.4 to share one). Every VAR below can be overridden;
# The defaults are plain self-play (no HER, imitation, Skew-Fit or achievability weighting); GOAL_SOURCE=human trains
# on WebShop's human training goals instead (the supervised reference). LR warms up for WARMUP updates, then decays by
# cosine to LR_END, as on TPU.
set -euo pipefail
RUN_NAME=$1; shift
for kv in "$@"; do export "$kv"; done
source "$(dirname "$0")/env.sh"
RUN_DIR=$RUN_ROOT/$RUN_NAME
mkdir -p "$RUN_DIR"
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1}

python "$REPO/tools/webshop_selfplay.py" \
  --run-dir "$RUN_DIR" --webshop-dir "$WEBSHOP_DIR" --num-products "${NUM_PRODUCTS:-0}" \
  --model "${MODEL:-Qwen/Qwen3-1.7B}" --dtype "${DTYPE:-float16}" --trainer-device "${TRAINER_DEVICE:-cuda:1}" \
  --vllm-memory "${VLLM_MEMORY:-0.85}" --seed "${SEED:-0}" --iterations "${ITERATIONS:-150}" \
  --goal-source "${GOAL_SOURCE:-selfplay}" --explore-episodes "${EXPLORE:-64}" \
  --goals-per-iteration "${GOALS:-16}" --group-size "${GROUP:-8}" --max-goal-attributes "${MAX_ATTRS:-2}" \
  --novelty-hint "${NOVELTY_HINT:-1}" --skew-alpha "${ALPHA:-0}" --achievability "${ACHIEVABILITY:-0}" \
  --achievability-window "${ACHIEVABILITY_WINDOW:-32}" \
  --her "${HER:-0}" --her-max-group-mean "${HER_MAX_MEAN:-0.8}" --her-coef "${HER_COEF:-0.5}" \
  --imitation-coef "${IMITATION:-0}" --tis-cap "${TIS_CAP:-2.0}" \
  --max-turns "${MAX_TURNS:-30}" --max-context "${MAX_CONTEXT:-16384}" --max-action-tokens "${ACTION_TOKENS:-256}" \
  --max-observation-chars "${OBS_CHARS:-20000}" --lora-rank "${LORA_RANK:-32}" --lora-alpha "${LORA_ALPHA:-64}" \
  --learning-rate "${LR:-2e-5}" --final-learning-rate "${LR_END:-2e-6}" --warmup-updates "${WARMUP:-5}" \
  --minibatches "${MINIBATCHES:-4}" --clip-eps "${CLIP:-0.2}" \
  --dual-clip "${DUAL_CLIP:-3.0}" --max-grad-norm "${GRAD_CLIP:-1.0}" --micro-batch-tokens "${MICRO_TOKENS:-16384}" \
  --eval-every "${EVAL_EVERY:-5}" --eval-goals "${EVAL_GOALS:-200}" --test-goals "${TEST_GOALS:-500}" \
  --random-product-goals "${PRODUCT_GOALS:-200}" \
  2>&1 | tee -a "$RUN_DIR/log.txt"
