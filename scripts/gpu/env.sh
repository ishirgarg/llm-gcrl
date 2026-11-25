# Sourced by the GPU-box scripts. Site-specific values (GPU_ROOT) come from site.env at the repo root.
export REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$REPO/site.env"
export GPU_ROOT
export ENV_PREFIX=$GPU_ROOT/env WEBSHOP_DIR=$GPU_ROOT/WebShop RUN_ROOT=$GPU_ROOT/runs
export PATH=$ENV_PREFIX/bin:$PATH JAVA_HOME=$ENV_PREFIX/lib/jvm
export HF_HOME=$GPU_ROOT/hf_cache XDG_CACHE_HOME=$GPU_ROOT/cache
export TRITON_CACHE_DIR=$GPU_ROOT/cache/triton VLLM_CACHE_ROOT=$GPU_ROOT/cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$GPU_ROOT/cache/inductor PIP_CACHE_DIR=$GPU_ROOT/cache/pip
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 TOKENIZERS_PARALLELISM=false
