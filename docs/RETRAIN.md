# Training and live search

Use these commands to collect new measurements on `main`. The paired experiments train a model after each proposal. The 20-query studies run agents against a table of measured scores. Keep new runs under `runs/` and the published measurements under `results/`.

## Prepare one training machine

Run from the repository root in Bash on Linux. Use one visible BF16 CUDA GPU and a driver compatible with PyTorch 2.9.1 and CUDA 12.8. For block training, set `CUDA_VISIBLE_DEVICES` to the single GPU index or UUID assigned by the scheduler.

```bash
git submodule update --init --recursive
uv venv --python 3.12 .venv-gpu
source .venv-gpu/bin/activate
uv pip install --torch-backend cu128 -r requirements-research.txt
export PYTHONPATH="$PWD"
python research.py prepare --profile team
```

Preparation builds `data/research-team/` from ClimbMix. To reuse local shards, append `--source-dir /path/to/shards` to the prepare command. The directory must contain `shard_00000.parquet` and `shard_06542.parquet`. Repeat the activation and `PYTHONPATH` lines in each new shell.

The [team settings](../configs/training/shared.json) fix 730 steps of 32,768 target tokens and a 16,000,000-byte limit including code. Use a fresh run directory when changing code, data, configuration or proposer. Keep the JSON records and `.ptz` weights together for later scoring.

## Six-round pairs

For a local proposer, start llama.cpp b12359 in a separate shell. The blocks study used Qwen3-8B Q4_K_M with reasoning disabled. For text, use the first shard of [Qwen2.5-7B-Instruct Q4_K_M](../scripts/text/text_lab/resources.py) with both shards present, replace `--reasoning off` with `--device none --threads 4`, and set `model=qwen2.5-7b-instruct-q4_k_m-dfce12e3` in both shells.

```bash
model=Qwen3-8B-Q4_K_M-d98cdcbd
llama-server --model /path/to/qwen.gguf --alias "$model" --host 127.0.0.1 \
  --port 18421 --n-gpu-layers 0 --ctx-size 16384 --parallel 1 --temp 0 \
  --seed 42 --offline --no-webui --reasoning off
```

Choose one [track](../configs/training/) per invocation. Each seed shares a trained baseline between six fixed and six adaptive trials. The runner stops after the development summary.

```bash
model=Qwen3-8B-Q4_K_M-d98cdcbd
track=blocks  # blocks, text, depth, depth_plus or optimizer
for seed in 42 43 44; do
  python run_pair.py "runs/$track-$seed" --track "$track" --profile team \
    --seed "$seed" --agent llama.cpp-b12359 --model "$model" --port 18421
done
```

If an arm has a pending training job, run `python research.py resume runs/blocks-42 fixed` with the affected path and arm, then repeat the pair command.

### Depth with an external proposer

The original depth runs used a private file bridge. Start a responder that reads each `.prompt` and atomically writes one JSON proposal to the matching `.reply` within 165 seconds. The labels record the responder being used. They do not launch a model. Use a separate mailbox per pair.

```bash
for track in depth depth_plus; do
  for seed in 42 43 44; do
    python scripts/depth/pair.py "runs/$track-$seed" --track "$track" \
      --profile team --seed "$seed" --agent codex-subagent-medium-v1 \
      --model gpt-6.3-astra --mailbox "private_sessions/$track-$seed"
  done
done
```

## Independent training controls

### Depth and sharing

The first two commands train 4×1, 4×2, 8×1 and 4×3 (unique layers × repeats). The third trains nine eight-block controls per seed, crossing three tying choices and adding a paired layout.

```bash
for seed in 42 43 44; do
  python scripts/depth/depth_tools.py ablate --profile team --seed "$seed"
  python scripts/depth/depth_tools.py ablate --profile team --seed "$seed" --third-only
  python sharing_study.py run "runs/share-$seed" --profile team --seed "$seed"
done
```

### Vocabulary and context

Train the full 5 × 4 grid for each seed. Each output directory contains the measurement in `result.json` and the model in `model.ptz`.

```bash
for seed in 42 43 44; do
  for v in 2048 3072 4096 6144 8192; do
    for c in 256 512 1024 2048; do
      python research.py train --config text --profile team --seed "$seed" \
        --set "vocab_size=$v" --set "context=$c" --out "runs/text-grid/$seed-$v-$c"
    done
  done
done
```

### Optimizer table

The [dedicated worker](OPTIMIZER_LOOKUP.md) requires an RTX 4090 and checks the corpus against `lookup-data.json`. It uses training seed 42 for all 1,000 cells. Export checks the saved models and writes `lookup_table.csv` and `progress.json`. Repeat the worker and export commands after a time limit until `completed` reaches 1,000.

```bash
python lookup.py plan runs/optimizer-grid
python lookup.py worker runs/optimizer-grid --profile team
python lookup.py export runs/optimizer-grid --check-models
```

### Block tables

First finish the three `blocks` pairs above. The controls script writes beside itself, so run a copy in the new study directory. The 72-design table reuses matching trials and fills the remaining cells for all three seeds. The 1,080-design extension reuses the 72 seed-42 cells and waits for an idle GPU. Keep all source checkpoints in place.

```bash
mkdir -p runs/blocks-study runs/blocks-lookup/raw runs/blocks-wide
cp results/blocks/runs/blocks-study/controls.py runs/blocks-study/
python runs/blocks-study/controls.py
python scripts/blocks_lookup/train.py
python scripts/blocks_lookup/verify.py --grid
python scripts/blocks_wide/train.py
python scripts/blocks_wide/report.py
```

Read `runs/blocks-lookup/grid.csv` for the three-seed comparison and `runs/blocks-wide/ranking.csv` for the wider development ranking.

## Live 20-query client studies

The six clients share Qwen3-4B-Instruct-2507 Q4_K_M through llama.cpp b12359. The [client setup](../scripts/optimizer_harness/README.md) lists the model download and runtime layout. The recorded versions are Codex 0.177.1, Pi 1.6.0, OpenCode 2.4.1, DeepSeek Harness 0.2.1-rc.3, Claude Code 2.1.331 and Claw Code 0.1.13. Run one study at a time on port 18764. Keep the score table and prior trajectories inaccessible to the client processes. Fresh model calls can change the proposals.

### Optimizer clients on Windows

Set `HARNESS_TOOLS` in both terminals and start `python scripts/optimizer_harness/runtime.py` in the first. In the second, run the transport check, per-turn study, persistent sessions and follow-up comparisons in order.

```powershell
python scripts/optimizer_harness/bridge.py
python scripts/optimizer_harness/study.py
python scripts/optimizer_harness/native_loop.py --live
python scripts/optimizer_harness/supplement.py
```

These scripts read the frozen table in `results/optimizer_harness/` and save decisions to `runs/optimizer_harness/`. Training a new optimizer grid leaves that input unchanged. [Rescoring the original nominees](../scripts/optimizer_harness/rescore.py) requires the matching model hashes, the original validation shard and a new output CSV. The repository omits trained weights. The [Astra and DeepSeek pilots](../adapters/pilots/README.md) have separate provider settings.

### Block clients on Linux

Use the 216 measurements from the 72-design table. Install the Linux executables under `runs/blocks-lookup/tools/` following [runtime.py](../scripts/blocks_lookup/runtime.py). Place the same GGUF at `tools/qwen.gguf` inside that run. The freeze step checks the six versions and model hash. The study selects on seed 42 and uses 43 and 44 for transfer.

```bash
r=runs/blocks-lookup
cp results/blocks/runs/blocks-lookup/holdout.json "$r/"
python scripts/blocks_lookup/study.py freeze
python scripts/blocks_lookup/study.py base
"$r/tools/cuda/llama-b12359/llama-server" --host 127.0.0.1 --port 18764 \
  --model "$r/tools/qwen.gguf" --alias qwen3-4b-instruct-2507-q4km --parallel 1 \
  --ctx-size 24576 --threads 4 --threads-batch 4 --n-gpu-layers 99 --offline \
  --no-webui --cache-ram 1536 --seed 5120 --temp 0.6 --top-k 20 --top-p 0.9 --n-predict 64
```

In another shell, run the per-turn study, lock its nominees, then collect named-factor and persistent-session comparisons.

```bash
python scripts/blocks_lookup/study.py
python scripts/blocks_lookup/verify.py
python scripts/blocks_lookup/extra.py
python scripts/blocks_lookup/native_loop.py --live
python scripts/blocks_lookup/extra_verify.py
```

Stop the server to free the GPU. Both scoring scripts read `~/.cache/autoresearch/data/shard_06542.parquet` and evaluate the locked nominees on eight additional text blocks. They write scores and summaries under `runs/blocks-lookup/` and its `extra/` directory.

```bash
python scripts/blocks_lookup/rescore.py
python scripts/blocks_lookup/stats.py
python scripts/blocks_lookup/extra_rescore.py
python scripts/blocks_lookup/extra_stats.py
```
