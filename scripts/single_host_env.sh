# Source on a worker to make libtpu treat THIS host's 4 v5e chips as a standalone single-host TPU, so each host of
# the slice runs an independent JAX program (no jax.distributed, no cross-host collectives); the same mechanism vLLM
# tpu-inference uses to isolate each host as its own JAX cluster.
export TPU_PROCESS_ADDRESSES=localhost:${TPU_PROCESS_PORT:-8476}
export TPU_PROCESS_PORT=${TPU_PROCESS_PORT:-8476}
export CLOUD_TPU_TASK_ID=0
export TPU_PROCESS_BOUNDS=1,1,1
export TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1   # a v5e host is a 2x2 block of chips
export TPU_VISIBLE_CHIPS=0,1,2,3
# XLA's compilation cache key ignores process bounds, so programs compiled for this standalone-host topology get
# their own cache (a slice-wide job reading them aborts in libtpu's tpu_topology.cc).
export JAX_COMPILATION_CACHE_DIR=$SCRATCH/jax_cache_single
mkdir -p "$JAX_COMPILATION_CACHE_DIR"
