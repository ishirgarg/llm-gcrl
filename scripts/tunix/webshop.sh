#!/bin/bash
# WebShop self-play (tools/webshop_selfplay.py, tools/webshop_tunix.py) on Tunix, one independent run per host:
#   scripts/tpu.sh launch <run> scripts/tunix/webshop.sh [VAR=value ...] [tunix key=value overrides...]
# On each host: copies WebShop's code, data and index (8.6 GB) to the RAM disk /dev/shm (once per boot; local disks
# are mostly model caches; one-time setup: scripts/tunix/webshop_setup.sh), starts the WebShop server in its own
# env, then trains through
# scripts/tunix/train.sh (its settings apply too: MODEL, LR, GRAD_CLIP, VLLM_HBM, ...).
# Self-play settings, each also settable per worker as VAR_W<n> (e.g. SP_HER_W3=1) to run different arms or seeds on
# the hosts of one slice:
#   SP_SEED=0 SP_ITERATIONS=150 SP_GOAL_SOURCE=selfplay|human SP_EXPLORE=64 SP_GOALS=16 SP_GROUP=8 SP_MAX_ATTRS=2
#   SP_NOVELTY_HINT=1 SP_ALPHA=0 SP_ACHIEVABILITY=0 SP_ACHIEVABILITY_WINDOW=32 SP_HER=0 SP_HER_MAX_MEAN=0.8
#   SP_HER_COEF=0.5 SP_IMITATION=0 SP_MAX_TURNS=20 SP_OBS_CHARS=20000 SP_MINIBATCHES=4 SP_REFERENCE_MICRO=4
#   SP_EVAL_EVERY=5 SP_EVAL_GOALS=200 SP_TEST_GOALS=500 SP_PRODUCT_GOALS=200
# Training: full fine-tuning in fp32 (MODE=full), LR 2e-6 with cosine decay to LR_END=LR/10, WARMUP=5 updates, and
# truncated importance sampling (TIS_CAP=2.0, tools/webshop_tunix.py), always on. LR 2e-6 is the one rate stable for
# both the human-goal reference and plain self-play in the fp32 sweep (1e-6 to 1e-5): 1e-5 swings to 0% success,
# and 3e-6 and above degrade some self-play seeds.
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
# One turn's prompt (instruction, previous actions, page, available actions) and response (a thought and an action).
# Their sum must be a multiple of the trainer's flash-attention block (256): it is the padded sequence length.
# Caps chosen not to bind (cap_hits metrics report them): at 20000 page characters and 30 turns the longest prompt
# measured is ~3.7k tokens; responses are ~50 tokens (1% reached the old 128). The turn limit is part of the task:
# 20, as in AgentBench's WebShop task (ReAct uses 15 steps, WebShop's own baselines 100).
MAX_PROMPT=$(pick MAX_PROMPT 5888)
MAX_TOKENS=$(pick MAX_TOKENS 256)
if [ $(( (MAX_PROMPT + MAX_TOKENS) % 256 )) -ne 0 ]; then echo "MAX_PROMPT + MAX_TOKENS must divide by 256" >&2; exit 1; fi
SEED=$(pick SP_SEED 0)
ITERATIONS=$(pick SP_ITERATIONS 150)
MINIBATCHES=$(pick SP_MINIBATCHES 4)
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

export WEBSHOP_ARGS="--run-dir $LOG_ROOT/$RUN_NAME/$WORKER --seed $SEED --iterations $ITERATIONS
  --goal-source $(pick SP_GOAL_SOURCE selfplay) --explore-episodes $(pick SP_EXPLORE 64)
  --goals-per-iteration $(pick SP_GOALS 16) --group-size $(pick SP_GROUP 8) --max-goal-attributes $(pick SP_MAX_ATTRS 2)
  --novelty-hint $(pick SP_NOVELTY_HINT 1) --skew-alpha $(pick SP_ALPHA 0) --achievability $(pick SP_ACHIEVABILITY 0)
  --achievability-window $(pick SP_ACHIEVABILITY_WINDOW 32)
  --her $(pick SP_HER 0) --her-max-group-mean $(pick SP_HER_MAX_MEAN 0.8) --her-coef $(pick SP_HER_COEF 0.5)
  --imitation-coef $(pick SP_IMITATION 0) --tis-cap $TIS_CAP
  --max-turns $(pick SP_MAX_TURNS 20) --max-context $((MAX_PROMPT + MAX_TOKENS)) --max-action-tokens $MAX_TOKENS
  --max-observation-chars $(pick SP_OBS_CHARS 20000)
  --minibatches $MINIBATCHES --reference-micro-batch $(pick SP_REFERENCE_MICRO 4) --eval-every $(pick SP_EVAL_EVERY 5)
  --eval-goals $(pick SP_EVAL_GOALS 200)
  --test-goals $(pick SP_TEST_GOALS 500)
  --random-product-goals $(pick SP_PRODUCT_GOALS 200)"
echo "worker=$WORKER webshop args: $WEBSHOP_ARGS"
MODEL=$(pick MODEL Qwen/Qwen3-1.7B); MODE=$(pick MODE full); LR=$(pick LR 2e-6)
LR_END=$(pick LR_END "$(awk "BEGIN {print $LR / 10}")")   # cosine decay to a tenth unless set
WARMUP=$(pick WARMUP 5); GRAD_CLIP=$(pick GRAD_CLIP 1.0); VLLM_HBM=$(pick VLLM_HBM 0.23)
LOGPS_CHUNK=$(pick LOGPS_CHUNK 512)
if [ "$(pick HER 0)" != 0 ]; then  # HER is Countdown's hindsight hook in train.sh, not WebShop's (SP_HER)
  echo "HER=1 would turn on Countdown's hindsight hook; WebShop relabeling is SP_HER" >&2; exit 1
fi
# The trainer's recipe next to the self-play flags (args.json), so every run records all its settings.
mkdir -p "$LOG_ROOT/$RUN_NAME/$WORKER"
echo "MODEL=$MODEL MODE=$MODE LR=$LR LR_END=$LR_END WARMUP=$WARMUP GRAD_CLIP=$GRAD_CLIP VLLM_HBM=$VLLM_HBM" \
  "TIS_CAP=$TIS_CAP MAX_PROMPT=$MAX_PROMPT MAX_TOKENS=$MAX_TOKENS MINIBATCHES=$MINIBATCHES LOGPS_CHUNK=$LOGPS_CHUNK" \
  "PREFIX_CACHE=$(pick PREFIX_CACHE train.sh-default) BETA=$(pick BETA train.sh-default) overrides: $*" \
  > "$LOG_ROOT/$RUN_NAME/$WORKER/trainer_settings.txt"

# One placeholder prompt per step paces Tunix's loop (GROUP=2 only because GRPO rejects 1; the hook ignores it).
# Tunix counts steps in optimizer updates, SP_MINIBATCHES per iteration; the run ends when the placeholders run out.
# The hook generates through vLLM's in-process engine (not server mode), all episodes of a phase concurrently.
# Full fine-tuning, not LoRA: the merged LoRA weights synced to vLLM are rounded to bf16, which drops most of the
# update (tools/tunix_run.py logs lost_fraction, 0.75-0.99 for Qwen3-1.7B), so vLLM samples from a stale policy.
# Memory at 6144-token sequences: the fp32 trainer state (scripts/tunix/train.sh) and fp32 compute leave vLLM 23% of
# HBM (25% OOMs the train step, 20% is too little for vLLM), with log-probs computed in 512-token chunks.
DATA_MODULE=webshop_tunix REWARD_FUNCTIONS=$REPO/tools/webshop_reward.py BATCH=1 GROUP=2 LOGPS_MICRO=1 \
  NUM_BATCHES=$(( (ITERATIONS + 1) * MINIBATCHES )) MAX_PROMPT=$MAX_PROMPT MAX_TOKENS=$MAX_TOKENS \
  MODEL=$MODEL VLLM_MAX_SEQS=$(pick VLLM_MAX_SEQS 256) LOGPS_CHUNK=$LOGPS_CHUNK \
  MODE=$MODE LR=$LR LR_END=$LR_END WARMUP=$WARMUP GRAD_CLIP=$GRAD_CLIP VLLM_HBM=$VLLM_HBM \
  PACK=1 TIS=1 TIS_CAP=$TIS_CAP \
  bash "$REPO/scripts/tunix/train.sh" vllm_config.server_mode=false vllm_config.kwargs.seed="$SEED" \
  rollout_config.temperature=1.0 "$@"   # the trainer's log-probs use this temperature; self-play samples at 1.0
