#!/bin/bash
# WebShop self-play (tools/webshop_tunix.py) on Tunix's agentic GRPO learner, one independent run per host:
#   scripts/tpu.sh launch <run> scripts/tunix/webshop.sh [VAR=value ...] [tunix key=value overrides...]
# On each host: copies WebShop's code, data and index (8.6 GB) to the RAM disk /dev/shm (once per boot; one-time
# setup: scripts/tunix/webshop_setup.sh), starts the WebShop server in its own env, then trains through
# scripts/tunix/train.sh (its settings apply too: MODEL, LR, GRAD_CLIP, VLLM_HBM, ...).
# Self-play settings, each also settable per worker as VAR_W<n> (e.g. SP_HER_W3=1) to run different arms on the hosts
# of one slice:
#   SP_SEED=0 SP_ITERATIONS=150 SP_GOAL_SOURCE=selfplay|human SP_EXPLORE=64 SP_GOALS=16 SP_GROUP=8 SP_MAX_ATTRS=2
#   SP_NOVELTY_HINT=1 SP_ALPHA=0 SP_ACHIEVABILITY=0 SP_ACHIEVABILITY_WINDOW=32 SP_HER=0 SP_HER_MAX_MEAN=0.8
#   SP_HER_COEF=0.5 SP_IMITATION=0 SP_MAX_TURNS=20 SP_TURN_TOKENS=4096 SP_PAGE_CHARS=20000 SP_MINIBATCHES=4
#   SP_CONCURRENCY=48 SP_EVAL_EVERY=5 SP_EVAL_GOALS=200 SP_TEST_GOALS=500 SP_PRODUCT_GOALS=200
# Evaluation samples with the model's recommended settings (its generation_config.json), training at temperature 1.
# Training: LoRA (rank 32 on every linear layer; the vLLM sync merges it into the weights), LR 3.2e-5 with cosine decay
# to LR_END=LR/10 over the run's updates (SP_MINIBATCHES per iteration), WARMUP=5 updates, truncated importance
# sampling (TIS_CAP=2.0) and sequence packing, always on. LoRA because one 4-chip host fits 16k-token episodes only
# with LoRA (full fine-tuning in fp32: ~6k). Merging into vLLM's bf16 weights rounds away part of each update
# (tools/tunix_run.py logs lost_fraction); TIS corrects for the resulting sampler-trainer mismatch. LR sweep (human-dev
# success after ~110-145 of 150 iterations, reference / plain self-play): 4e-6 -/13%, 8e-6 26/21%, 1.6e-5 29/25%,
# 3.2e-5 33/31%; the base model scores 10-17%.
# Per-host outputs: $LOG_ROOT/<run>/<worker>/ (metrics.jsonl, samples/), WebShop server log webshop-<worker>.log.
set -euo pipefail

WORKER_ID=$(curl -s -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number)
pick() {  # per-worker override VAR_W<id>, else VAR, else default
  local v="${1}_W${WORKER_ID}"
  if [ -n "${!v:-}" ]; then echo "${!v}"; elif [ -n "${!1:-}" ]; then echo "${!1}"; else echo "$2"; fi
}
# Refuse a used run name before anything (staging, the server log) is written.
if [ -e "$LOG_ROOT/$RUN_NAME/$WORKER/samples" ]; then echo "$RUN_NAME/$WORKER already holds a run" >&2; exit 1; fi
# An episode is one sequence: the first prompt (system prompt with the tools, instruction, start page; ~500 tokens),
# then every turn's response (reasoning and tool call) and the page it leads to, all kept. Measured on the base
# policy (thinking on, 20 turns): median 4.2k tokens, p90 15.5k, 8% over 16k (all at the turn limit). The token
# budget (MAX_PROMPT + MAX_TOKENS) is the packed row length, so it must divide by the flash-attention block (256).
MAX_PROMPT=$(pick MAX_PROMPT 1024)
MAX_TOKENS=$(pick MAX_TOKENS 15360)
if [ $(( (MAX_PROMPT + MAX_TOKENS) % 256 )) -ne 0 ]; then echo "MAX_PROMPT + MAX_TOKENS must divide by 256" >&2; exit 1; fi
SEED=$(pick SP_SEED 0)
ITERATIONS=$(pick SP_ITERATIONS 150)
MINIBATCHES=$(pick SP_MINIBATCHES 4)
CONCURRENCY=$(pick SP_CONCURRENCY 48)
GROUP=$(pick SP_GROUP 8)
TIS_CAP=$(pick TIS_CAP 2.0)

LOCAL=/dev/shm/webshop/WebShop
if [ ! -f "$LOCAL/.staged" ]; then
  rm -rf "$LOCAL"
  mkdir -p "$(dirname "$LOCAL")"
  cp -r "$NFS_ROOT/third_party/WebShop" "$LOCAL"
  mkdir -p "$LOCAL/data"
  gsutil -m cp "$BUCKET/webshop/data/*.json" "$LOCAL/data/"
  gsutil cp "$BUCKET/webshop/indexes.tar" - | tar -x -C "$LOCAL/search_engine"
  touch "$LOCAL/.staged"
fi

WEBSHOP_ENV=$CONDA_ROOT/envs/webshop
export WEBSHOP_SOCKET=$(dirname "$LOCAL")/$RUN_NAME.sock
WEBSHOP_AUTHKEY=$(python3 -c 'import os; print(os.urandom(16).hex())')
export WEBSHOP_AUTHKEY
mkdir -p "$LOG_ROOT/$RUN_NAME"
SERVER_LOG=$LOG_ROOT/$RUN_NAME/webshop-$WORKER.log
rm -f "$WEBSHOP_SOCKET"
# WebShop seed 0 for every run (it draws product prices and human goals' price ceilings): one environment for all.
JAVA_HOME=$WEBSHOP_ENV/lib/jvm "$WEBSHOP_ENV/bin/python" "$REPO/tools/webshop_remote.py" "$LOCAL" 0 0 \
  "$WEBSHOP_SOCKET" > "$SERVER_LOG" 2>&1 &
server=$!
trap 'kill -9 $server 2>/dev/null' EXIT   # SIGKILL: the JVM inside the server (Lucene) swallows SIGTERM
trap 'exit 1' HUP INT TERM   # e.g. its tmux session killed: still stop the server (EXIT trap)
until grep -q READY "$SERVER_LOG"; do
  kill -0 $server 2>/dev/null || { echo "WebShop server exited, see $SERVER_LOG" >&2; exit 1; }
  sleep 5
done

export WEBSHOP_ARGS="--run-dir $LOG_ROOT/$RUN_NAME/$WORKER --seed $SEED --goal-source $(pick SP_GOAL_SOURCE selfplay)
  --minibatches $MINIBATCHES --explore-episodes $(pick SP_EXPLORE 64) --goals-per-iteration $(pick SP_GOALS 16)
  --max-goal-attributes $(pick SP_MAX_ATTRS 2) --novelty-hint $(pick SP_NOVELTY_HINT 1) --skew-alpha $(pick SP_ALPHA 0)
  --achievability $(pick SP_ACHIEVABILITY 0) --achievability-window $(pick SP_ACHIEVABILITY_WINDOW 32)
  --her $(pick SP_HER 0) --her-max-group-mean $(pick SP_HER_MAX_MEAN 0.8) --her-coef $(pick SP_HER_COEF 0.5)
  --imitation-coef $(pick SP_IMITATION 0) --max-turns $(pick SP_MAX_TURNS 20)
  --max-turn-tokens $(pick SP_TURN_TOKENS 4096) --max-page-chars $(pick SP_PAGE_CHARS 20000)
  --eval-every $(pick SP_EVAL_EVERY 5) --eval-goals $(pick SP_EVAL_GOALS 200) --test-goals $(pick SP_TEST_GOALS 500)
  --random-product-goals $(pick SP_PRODUCT_GOALS 200)"
echo "worker=$WORKER webshop args: $WEBSHOP_ARGS"
MODEL=$(pick MODEL Qwen/Qwen3-1.7B); MODE=$(pick MODE lora); LR=$(pick LR 3.2e-5)
LR_END=$(pick LR_END "$(awk "BEGIN {print $LR / 10}")")   # cosine decay to a tenth unless set
WARMUP=$(pick WARMUP 5); GRAD_CLIP=$(pick GRAD_CLIP 1.0); VLLM_HBM=$(pick VLLM_HBM 0.35)
LOGPS_CHUNK=$(pick LOGPS_CHUNK 1024)
if [ "$(pick HER 0)" != 0 ]; then  # HER is Countdown's hindsight hook in train.sh, not WebShop's (SP_HER)
  echo "HER=1 would turn on Countdown's hindsight hook; WebShop relabeling is SP_HER" >&2; exit 1
fi
# The trainer's recipe next to the self-play flags (args.json), so every run records all its settings.
mkdir -p "$LOG_ROOT/$RUN_NAME/$WORKER"
echo "MODEL=$MODEL MODE=$MODE LR=$LR LR_END=$LR_END WARMUP=$WARMUP GRAD_CLIP=$GRAD_CLIP VLLM_HBM=$VLLM_HBM" \
  "TIS_CAP=$TIS_CAP MAX_PROMPT=$MAX_PROMPT MAX_TOKENS=$MAX_TOKENS ITERATIONS=$ITERATIONS MINIBATCHES=$MINIBATCHES" \
  "GROUP=$GROUP CONCURRENCY=$CONCURRENCY LOGPS_CHUNK=$LOGPS_CHUNK overrides: $*" \
  > "$LOG_ROOT/$RUN_NAME/$WORKER/trainer_settings.txt"

# Tunix makes one optimizer update per placeholder prompt (mini_batch_size 1): a batch of SP_MINIBATCHES placeholders
# per iteration, SP_ITERATIONS batches. The learner shuffles each iteration's episodes into that many minibatches.
CONFIG=$REPO/configs/tunix/webshop.yaml BASE_CONFIG=base_agentic_config.yaml ALGO_SECTION=agentic_grpo_config \
  DATA_MODULE=webshop_tunix \
  BATCH=$MINIBATCHES GROUP=$GROUP TRAIN_MICRO=1 LOGPS_MICRO=1 ROLLOUT_MICRO=1 \
  NUM_BATCHES=$ITERATIONS DECAY_STEPS=$((ITERATIONS * MINIBATCHES)) MAX_PROMPT=$MAX_PROMPT MAX_TOKENS=$MAX_TOKENS \
  MODEL=$MODEL VLLM_MAX_SEQS=$(pick VLLM_MAX_SEQS "$CONCURRENCY") LOGPS_CHUNK=$LOGPS_CHUNK \
  MODE=$MODE LR=$LR LR_END=$LR_END WARMUP=$WARMUP GRAD_CLIP=$GRAD_CLIP VLLM_HBM=$VLLM_HBM \
  PACK=1 TIS=1 TIS_CAP=$TIS_CAP \
  bash "$REPO/scripts/tunix/train.sh" rl_training_config.mini_batch_size=1 "reward_functions=[]" \
  data_config.size=$((ITERATIONS * MINIBATCHES)) agentic_grpo_config.max_concurrency="$CONCURRENCY" \
  vllm_config.kwargs.seed="$SEED" "$@"
