#!/bin/bash
# One-time setup of the WebShop environment on a GPU box: conda env, then WebShop code, data and indexes
# (scripts/webshop_data.sh) and the model weights.
#   bash scripts/gpu/webshop_setup.sh
set -euxo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$GPU_ROOT/cache"

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  conda create -y -p "$ENV_PREFIX" --override-channels -c conda-forge python=3.12 openjdk=21
  python -m ensurepip --upgrade
  python -m pip install vllm peft pyserini thefuzz spacy beautifulsoup4 rich flask gym cleantext rank_bm25 selenium pytest
  python -m spacy download en_core_web_sm
fi

bash "$REPO/scripts/webshop_data.sh" "$WEBSHOP_DIR"
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
