#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
while tmux has-session -t bExtraReport 2>/dev/null || tmux has-session -t follow0 2>/dev/null || tmux has-session -t follow1 2>/dev/null; do sleep 20; done
while [ -n "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
export CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4 PYTHONPATH=.
exec .venv-gpu/bin/python -u scripts/blocks_wide/train.py
