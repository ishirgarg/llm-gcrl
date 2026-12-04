#!/bin/bash
# The frozen describer and judge of exp2 (src/described_goals.py): vLLM serving <model> on this host's 4 chips, at
# its native context length. scripts/webshop.sh runs it on hosts with ROLE=judge.
#   scripts/judge_server.sh <model> <port> <run name>
# The run name is unused here: it puts the name in this script's command line, so scripts/tpu.sh stop finds it.
set -euo pipefail
source "$REPO/scripts/single_host_env.sh"
source "$NFS_ROOT/venvs/maxtext/bin/activate"
export VLLM_XLA_CACHE_PATH=$SCRATCH/vllm_xla_cache_judge
cd "$SCRATCH"
# Prefix caching off: tpu-inference's prefix cache drops the end of prompts that hit it. No YaRN: tpu-inference's
# Qwen3 applies Llama-3-style scaling whatever rope_type says, so it would silently be the wrong model.
# In its own process group, all killed on exit: vLLM's engine process (VLLM::EngineCore, no run name in its command
# line) outlives the API server and keeps holding the TPU.
setsid vllm serve "$1" --tensor-parallel-size 4 --host 0.0.0.0 --port "$2" --seed 0 --gpu-memory-utilization 0.9 \
  --no-enable-prefix-caching --max-num-seqs 64 &
server=$!
trap 'kill -9 -- -$server 2>/dev/null' EXIT
trap 'exit 1' HUP INT TERM
wait $server
