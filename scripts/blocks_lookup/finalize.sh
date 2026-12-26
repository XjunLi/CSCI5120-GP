set -eu
export PYTHONPATH=.
r=runs/blocks-lookup
while tmux has-session -t bAgent0 2>/dev/null || tmux has-session -t bAgent1 2>/dev/null || tmux has-session -t bBase 2>/dev/null; do sleep 30; done
.venv-gpu/bin/python scripts/blocks_lookup/verify.py
while true; do
    for gpu in 0 1; do
        if [ -z "$(nvidia-smi -i $gpu --query-compute-apps=pid --format=csv,noheader)" ]; then
            CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 .venv-gpu/bin/python scripts/blocks_lookup/rescore.py
            .venv-gpu/bin/python scripts/blocks_lookup/stats.py
            exit 0
        fi
    done
    sleep 60
done
