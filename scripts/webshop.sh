#!/bin/bash
# WebShop with LLM-described goals (src/webshop_tunix.py) on Tunix's agentic GRPO learner, one independent run per
# 4-chip TPU host, each with its describer/judge replicas on other hosts of the slice:
#   scripts/tpu.sh launch <run> scripts/webshop.sh [VAR=value ...] [Tunix key=value overrides...]
# Each host has a ROLE. A judge host serves JUDGE_MODEL with scripts/judge_server.sh. A trainer host copies WebShop's
# code, data and index (8.6 GB) to the RAM disk /dev/shm (once per boot; one-time setup: scripts/webshop_setup.sh),
# starts the WebShop server in its own env, then trains with src/tunix_run.py and configs/webshop.yaml, calling the
# judge hosts listed in JUDGE_WORKERS (worker numbers of the same slice). Settings, each also settable per worker as
# VAR_W<n> (e.g. ROLE_W2=judge) to run different roles and arms on the hosts of one slice:
#   roles: ROLE=train|judge (required) JUDGE_WORKERS=<n,n,...> JUDGE_MODEL=Qwen/Qwen3-4B
#   described goals: SP_SEED=0 SP_ITERATIONS=150 SP_GOALS=16 SP_GROUP=8 SP_GOAL_DELETION=none|zero_variance (required)
#     SP_JUDGE_SEES_SOURCE=0|1 (required) SP_JUDGE_TOKENS=4096 SP_MAX_TURNS=20 SP_TURN_TOKENS=4096 SP_PAGE_CHARS=20000
#     SP_MINIBATCHES=4 SP_CONCURRENCY=48 SP_EVAL_EVERY=5 SP_EVAL_GOALS=200 SP_TEST_GOALS=500
#   training: MODEL=Qwen/Qwen3-1.7B (a Qwen3 chat model: thinking, tool calls) LR=3e-5 LR_END=LR/10 WARMUP=5
#     VLLM_HBM=0.35 MAX_PROMPT=1024 MAX_TOKENS=15360; anything else is a Tunix key=value override of the config
# Recipe: LoRA rank 32 on every linear layer, merged into the weights synced to vLLM; LR with cosine decay over the
# run's updates (SP_MINIBATCHES per iteration); Dr. GRPO with TIS and sequence packing (configs/webshop.yaml).
# Evaluation samples with the model's recommended settings (its generation_config.json), training at temperature 1.
# LoRA because one host fits 16k-token episodes only with LoRA (full fine-tuning in fp32: ~6k). Merging into vLLM's
# bf16 weights rounds away part of each update (src/tunix_run.py logs lost_fraction); TIS corrects for the resulting
# sampler-trainer mismatch. LR: the highest of exp1's sweep (4e-6 to 3.2e-5) did best
# (experiments/exp1_webshop_selfplay/report.pdf).
# Per-trainer outputs: $LOG_ROOT/<run>/<worker>/ (metrics.jsonl, archive.jsonl, samples/, trainer_settings.txt),
# WebShop server log webshop-<worker>.log; tensorboard and checkpoints under $CKPT_ROOT/webshop/<run>/<worker>.
set -euo pipefail
source "$REPO/scripts/single_host_env.sh"

WORKER_ID=$(curl -s -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/attributes/agent-worker-number)
pick() {  # per-worker override VAR_W<id>, else VAR, else default
  local v="${1}_W${WORKER_ID}"
  if [ -n "${!v:-}" ]; then echo "${!v}"; elif [ -n "${!1:-}" ]; then echo "${!1}"; else echo "$2"; fi
}
JUDGE_PORT=8000
case $(pick ROLE "") in
  judge) exec bash "$REPO/scripts/judge_server.sh" "$(pick JUDGE_MODEL Qwen/Qwen3-4B)" "$JUDGE_PORT" "$RUN_NAME" ;;
  train) ;;
  *) echo "ROLE must be train or judge" >&2; exit 1 ;;
esac
# Hosts of a slice reach each other by hostname, which differs only in the worker number (t1v-n-<id>-w-<n>).
JUDGE_URLS=$(for n in $(pick JUDGE_WORKERS "" | tr , ' '); do echo "http://${HOSTNAME%-w-*}-w-$n:$JUDGE_PORT"; done | paste -sd, -)
if [ -z "$JUDGE_URLS" ]; then echo "set JUDGE_WORKERS for worker $WORKER_ID" >&2; exit 1; fi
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
MODEL=$(pick MODEL Qwen/Qwen3-1.7B)
LR=$(pick LR 3e-5)
LR_END=$(pick LR_END "$(awk "BEGIN {print $LR / 10}")")
WARMUP=$(pick WARMUP 5)
VLLM_HBM=$(pick VLLM_HBM 0.35)
UPDATES=$(( ITERATIONS * MINIBATCHES > WARMUP ? ITERATIONS * MINIBATCHES : WARMUP + 1 ))   # optax: decay > warmup
export LORA_RANK=32 LORA_ALPHA=64.0   # src/tunix_run.py merges LoRA into the weights synced to vLLM with alpha / rank
export PACK_NORM=$MAX_TOKENS           # Dr. GRPO's loss constant under packing (src/tunix_run.py)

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
JAVA_HOME=$WEBSHOP_ENV/lib/jvm "$WEBSHOP_ENV/bin/python" "$REPO/src/webshop_remote.py" "$LOCAL" 0 0 \
  "$WEBSHOP_SOCKET" > "$SERVER_LOG" 2>&1 &
server=$!
trap 'kill -9 $server 2>/dev/null' EXIT   # SIGKILL: the JVM inside the server (Lucene) swallows SIGTERM
trap 'exit 1' HUP INT TERM   # e.g. its tmux session killed: still stop the server (EXIT trap)
until grep -q READY "$SERVER_LOG"; do
  kill -0 $server 2>/dev/null || { echo "WebShop server exited, see $SERVER_LOG" >&2; exit 1; }
  sleep 5
done

# The settings that define an arm have no default: a missing one fails in the learner's argument parsing.
export WEBSHOP_ARGS="--run-dir $LOG_ROOT/$RUN_NAME/$WORKER --seed $SEED --minibatches $MINIBATCHES
  --goals-per-iteration $(pick SP_GOALS 16) --goal-deletion $(pick SP_GOAL_DELETION "")
  --judge-sees-source $(pick SP_JUDGE_SEES_SOURCE "") --judge-urls $JUDGE_URLS --judge-max-tokens $(pick SP_JUDGE_TOKENS 4096)
  --max-turns $(pick SP_MAX_TURNS 20) --max-turn-tokens $(pick SP_TURN_TOKENS 4096)
  --max-page-chars $(pick SP_PAGE_CHARS 20000) --eval-every $(pick SP_EVAL_EVERY 5) --eval-goals $(pick SP_EVAL_GOALS 200)
  --test-goals $(pick SP_TEST_GOALS 500)"
echo "worker=$WORKER webshop args: $WEBSHOP_ARGS"
# The trainer's settings next to the learner's flags (args.json), so every run records all of them.
mkdir -p "$LOG_ROOT/$RUN_NAME/$WORKER"
echo "MODEL=$MODEL LR=$LR LR_END=$LR_END WARMUP=$WARMUP VLLM_HBM=$VLLM_HBM MAX_PROMPT=$MAX_PROMPT" \
  "MAX_TOKENS=$MAX_TOKENS ITERATIONS=$ITERATIONS MINIBATCHES=$MINIBATCHES GROUP=$GROUP CONCURRENCY=$CONCURRENCY" \
  "LORA_RANK=$LORA_RANK LORA_ALPHA=$LORA_ALPHA overrides: $*" > "$LOG_ROOT/$RUN_NAME/$WORKER/trainer_settings.txt"

OUT=$CKPT_ROOT/webshop/$RUN_NAME/$WORKER
export VLLM_XLA_CACHE_PATH=$SCRATCH/vllm_xla_cache_single   # vLLM's own XLA cache, kept per topology
export LIBTPU_INIT_ARGS="${LIBTPU_INIT_ARGS:-} --xla_tpu_enable_async_collective_fusion=true \
--xla_tpu_enable_async_collective_fusion_fuse_all_gather=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true \
--xla_tpu_overlap_compute_collective_tc=true --xla_enable_async_all_gather=true \
--xla_tpu_enable_data_parallel_all_reduce_opt=true --xla_tpu_data_parallel_opt_different_sized_ops=true"
source "$NFS_ROOT/venvs/maxtext/bin/activate"
TUNIX_SRC=$NFS_ROOT/third_party/tunix   # same commit as the installed package; only used for its base config
if [ -z "${WANDB_API_KEY:-}" ]; then export WANDB_MODE=offline; fi
export HF_TOKEN=${HF_TOKEN:-}            # Tunix's HF download prompts for login unless HF_TOKEN is set
cd "$SCRATCH"                            # keep cwd off the Tunix source tree
MODEL_DIR=$(python3 -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL'))")
MODEL_NAME=$(echo "${MODEL#*/}" | tr 'A-Z' 'a-z')   # Qwen/Qwen3-1.7B -> qwen3-1.7b (Tunix model name)

# Tunix makes one optimizer update per placeholder prompt (configs/webshop.yaml: mini_batch_size 1): a batch of
# SP_MINIBATCHES placeholders per iteration, SP_ITERATIONS batches. The learner shuffles each iteration's episodes into
# that many minibatches.
python3 "$REPO/src/tunix_run.py" "$TUNIX_SRC/tunix/cli/base_agentic_config.yaml" \
  override_config_file="$REPO/configs/webshop.yaml" \
  model_config.model_name="$MODEL_NAME" model_config.model_id="$MODEL" model_config.model_download_path="$MODEL_DIR" \
  model_config.intermediate_ckpt_dir="$MODEL_ROOT/tunix-intermediate/$MODEL_NAME" \
  tokenizer_config.tokenizer_path="$MODEL_DIR" \
  "actor_model_config.lora_config={'rank': $LORA_RANK, 'alpha': $LORA_ALPHA, 'module_path': '.*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*up_proj|.*down_proj'}" \
  batch_size="$MINIBATCHES" num_batches="$ITERATIONS" data_config.size=$((ITERATIONS * MINIBATCHES)) \
  rl_training_config.max_steps="$ITERATIONS" \
  rl_training_config.actor_optimizer_config.peak_value="$LR" rl_training_config.actor_optimizer_config.end_value="$LR_END" \
  rl_training_config.actor_optimizer_config.warmup_steps="$WARMUP" \
  rl_training_config.actor_optimizer_config.decay_steps="$UPDATES" \
  rl_training_config.max_seq_token_per_tpu=$((MAX_PROMPT + MAX_TOKENS)) \
  rl_training_config.checkpoint_root_directory="$OUT/checkpoints" \
  rl_training_config.metrics_logging_options.log_dir="$OUT/tensorboard" \
  rl_training_config.metrics_logging_options.run_name="$RUN_NAME-$WORKER" \
  rollout_config.total_generation_steps="$MAX_TOKENS" rollout_config.max_prompt_length="$MAX_PROMPT" \
  vllm_config.hbm_utilization="$VLLM_HBM" vllm_config.max_num_seqs="$CONCURRENCY" vllm_config.kwargs.seed="$SEED" \
  agentic_grpo_config.num_generations="$GROUP" agentic_grpo_config.max_concurrency="$CONCURRENCY" \
  "$@"
