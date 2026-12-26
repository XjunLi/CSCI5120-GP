set -eu
export PYTHONPATH=.
while tmux has-session -t follow0 2>/dev/null || tmux has-session -t follow1 2>/dev/null || tmux has-session -t bNative 2>/dev/null; do sleep 20; done
.venv-gpu/bin/python scripts/blocks_lookup/extra_verify.py
while true; do
 for g in 0 1; do
    if [ -z "$(nvidia-smi -i "$g" --query-compute-apps=pid --format=csv,noheader)" ]; then
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 .venv-gpu/bin/python scripts/blocks_lookup/extra_rescore.py
      .venv-gpu/bin/python scripts/blocks_lookup/extra_stats.py
      exit 0
    fi
 done
 sleep 30
done
