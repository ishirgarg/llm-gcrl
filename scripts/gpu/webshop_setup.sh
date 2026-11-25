#!/bin/bash
# One-time setup of the WebShop environment on a GPU box: conda env, WebShop code, full catalogue, search index.
#   bash scripts/gpu/webshop_setup.sh
# WebShop's Google Drive links refuse automated downloads, so data comes from HF mirrors whose checksums agree
# with each other: the full catalogue only exists in a packaged bundle (d3LLM-model/webshop_pkg).
set -euxo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$GPU_ROOT/cache"

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
  conda create -y -p "$ENV_PREFIX" -c conda-forge python=3.12 openjdk=21
  python -m ensurepip --upgrade
  python -m pip install vllm peft pyserini thefuzz spacy beautifulsoup4 rich flask gym cleantext rank_bm25 selenium pytest
  python -m spacy download en_core_web_sm
fi

[ -d "$WEBSHOP_DIR" ] || git clone --depth 1 https://github.com/princeton-nlp/WebShop.git "$WEBSHOP_DIR"
mkdir -p "$WEBSHOP_DIR/data"
cd "$WEBSHOP_DIR/data"
for f in items_human_ins.json items_ins_v2_1000.json items_shuffle_1000.json; do
  [ -f $f ] || curl -sSfL -o $f https://huggingface.co/datasets/DJ-Research/WebShopData/resolve/main/$f
done
if [ ! -f items_shuffle.json ]; then
  curl -sSfL https://huggingface.co/datasets/d3LLM-model/webshop_pkg/resolve/main/webshop_pkg.tar.gz \
    | tar xz --strip-components=1 data/items_shuffle.json data/items_ins_v2.json
fi
# The human instructions and attributes match the independent Merlin-Hongru mirror byte for byte.
md5sum -c - <<'SUMS'
738c99a26bca5bb45f42b2ec2bcf50f4  items_human_ins.json
1addae3dd10c7673c3358abfecb1b5f1  items_ins_v2.json
ec9155c50c6d54134d6f92e659bfba48  items_shuffle.json
a3346e8b224845ddec7f8951c5552e1a  items_ins_v2_1000.json
df2b2610455ce33c50580acf167ed1db  items_shuffle_1000.json
SUMS

cd "$WEBSHOP_DIR/search_engine"
for size in 1000 0; do
  name=$([ $size = 1000 ] && echo 1k || echo full)
  index=$([ $size = 1000 ] && echo indexes_1k || echo indexes)
  [ -d $index ] && continue
  mkdir -p resources_$name
  python "$REPO/tools/webshop_index.py" "$WEBSHOP_DIR" $size resources_$name/documents.jsonl
  python -m pyserini.index.lucene --collection JsonCollection --input resources_$name --index $index \
    --generator DefaultLuceneDocumentGenerator --threads 16 --storePositions --storeDocvectors --storeRaw
done
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-1.7B')"
