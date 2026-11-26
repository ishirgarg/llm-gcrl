#!/bin/bash
# One-time WebShop setup for the TPU slices; run on one worker (it writes NFS and the bucket, which all hosts share):
#   scripts/tpu.sh w0 'bash $NFS_ROOT/<checkout>/scripts/tunix/webshop_setup.sh'
# - a conda env with WebShop's dependencies on NFS ($CONDA_ROOT/envs/webshop): the trainer stays in the maxtext venv
#   and reaches WebShop through tools/webshop_remote.py;
# - WebShop's code on NFS ($NFS_ROOT/third_party/WebShop);
# - its data and indexes, built on this host's local disk (scripts/webshop_data.sh) and uploaded to $BUCKET/webshop
#   (datasets do not belong on NFS); scripts/tunix/webshop.sh copies them to each host's local disk at launch.
set -euxo pipefail
source "$(dirname "$0")/../vm_env.sh"
ENV=$CONDA_ROOT/envs/webshop
if [ ! -x "$ENV/bin/python" ]; then
  "$CONDA_ROOT/bin/conda" create -y -p "$ENV" --override-channels -c conda-forge python=3.12 openjdk=21
  "$ENV/bin/python" -m ensurepip --upgrade
  "$ENV/bin/python" -m pip install pyserini thefuzz spacy beautifulsoup4 rich flask gym cleantext rank_bm25 selenium
  "$ENV/bin/python" -m spacy download en_core_web_sm
fi
[ -d "$NFS_ROOT/third_party/WebShop" ] || git clone --depth 1 https://github.com/princeton-nlp/WebShop.git \
  "$NFS_ROOT/third_party/WebShop"
BUILD=$SCRATCH/webshop_build
rm -rf "$BUILD"
cp -r "$NFS_ROOT/third_party/WebShop" "$BUILD"
PATH=$ENV/bin:$PATH JAVA_HOME=$ENV/lib/jvm bash "$REPO/scripts/webshop_data.sh" "$BUILD"
gsutil -m cp "$BUILD"/data/*.json "$BUCKET/webshop/data/"
tar -C "$BUILD/search_engine" -cf - indexes indexes_1k | gsutil cp - "$BUCKET/webshop/indexes.tar"
rm -rf "$BUILD"
