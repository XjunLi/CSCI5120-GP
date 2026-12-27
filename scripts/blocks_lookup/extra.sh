#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
r=runs/blocks-lookup
export BLOCK_SLOT=$1 CUDA_VISIBLE_DEVICES=$1
port=$((18764+2*$1))
while [[ $(find "$r/raw" -name '*.json' | wc -l) -lt 216 ]]; do
    if ! tmux has-session -t lookupB0 2>/dev/null && ! tmux has-session -t lookupB1 2>/dev/null; then echo training-interrupted; exit 1; fi
    sleep 30
done
while [[ -n "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 15; done
"$r/tools/cuda/llama-b12359/llama-server" --host 127.0.0.1 --port "$port" --model "$r/tools/qwen.gguf" --alias qwen3-4b-instruct-2507-q4km --parallel 1 --ctx-size 24576 --threads 4 --threads-batch 4 --n-gpu-layers 99 --offline --no-webui --cache-ram 1536 --seed 5120 --temp 0.6 --top-k 20 --top-p 0.9 --n-predict 64 >> "$r/extra-server-$1.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
until curl -fsS "http://127.0.0.1:$port/health" 2>/dev/null; do kill -0 "$pid"; sleep 2; done
.venv-gpu/bin/python -u scripts/blocks_lookup/extra.py
echo DONE
