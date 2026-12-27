# Running Transformer and harness experiments

A **training seed** determines the weights used to measure a candidate. A **search seed** determines how the agent explores these candidates. The fixed and adaptive policies in one pair use the same score table. One query reveals one validation loss. Lower bits per byte (BPB) is better.

## Single-command runs

From the repository root, use Python 3 and Git. If the active interpreter lacks the pinned packages, the launcher uses uv to prepare a Python 3.12 environment in `.cache/`. The first run needs network access for missing packages or submodules.

| Command | Training and search |
|---|---|
| `python run.py` | Train nine depth and sharing models on CPU with seed 42. Compare random and Gaussian process search, then score both winners. |
| `python run.py --model MODEL.gguf` | Add frozen, instructions-only and self-editing Qwen searches to the CPU demo. |
| `python run.py team --model MODEL.gguf` | Prepare ClimbMix, train the full optimizer grid on one RTX 4090, run the rule and program experiments, then score locked winners on eight additional text blocks. |
| `python run.py search --model MODEL.gguf --seeds 5120` | Generate fresh searches using published scores. No training or checkpoint rescoring. |

For agent runs, install [llama.cpp and the model](#start-the-proposer). Leave port 18931 free or set `--port`. The launcher manages its own server. Use `--server /path/to/llama-server` if needed. For local training data pass `--source-dir /path/to/shards` to `team`.

Both `team` and `search` accept `--study optimizer` (default), `blocks72`, `blocks`, `text` or `depth`. The first two run rule selection on seeds 5120–5129 and program editing on seed 5120. The others run program editing only. Use `--seeds` to override both protocols. Each protocol saves `summary.json`, `winners.json` and `traces/` in `runs/<mode>-<study>/<protocol>/`. Fresh training adds `held_out.csv`. Use a new `--run` directory when changing settings.

## Set up

```bash
git clone --recurse-submodules https://github.com/XjunLi/CSCI5120-GP.git
cd CSCI5120-GP
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --torch-backend cu128 -r requirements-research.txt
python research.py prepare --profile team
```

On a cluster, use the single GPU assigned to your job. Preparation downloads ClimbMix shards 00000 and 06542, trains tokenizers and writes the training and validation sets under `data/research-team`. To use local shards, add `--source-dir /path/to/shards`. Keep the original validation parquet file for final scoring.

### CPU example

For a local run replace `cu128` with `cpu` during installation and skip the team preparation command. The smoke profile uses local text from the pinned autoresearch submodule. It trains smaller models for eight updates. These losses are for development only.

```bash
python research.py train --config text --profile smoke --out runs/text-example
python experiment.py train blocks72 --profile smoke --run runs/cpu
python experiment.py rules blocks72 --run runs/cpu --arms uniform,gp_lcb
python experiment.py score --run runs/cpu --protocol rules
```

The first command trains one model. The next trains a grid of 72 and the last two run algorithmic baselines and score their winners without a language model. For the language-model arms, start a server and use a new run directory or omit the baseline-only command and run the full rules command below.

## Train a grid

All five grids use [one training driver](../experiments/grid.py). Pick one line. Training is separate from search so the two policies will receive identical scores for the same proposals.

```bash
python experiment.py train optimizer --profile team --run runs/opt
python experiment.py train blocks72  --profile team --run runs/small
python experiment.py train blocks    --profile team --run runs/wide
python experiment.py train text      --profile team --run runs/text
python experiment.py train depth     --profile team --run runs/sharing
```

| Study | Candidates | Training seeds | Program budget | Configuration |
|---|---:|---|---:|---|
| optimizer | 1,000 | 42 | 20 | [5 methods × 8 rates × 25 recipes](../configs/training/optimizer_grid.json) |
| blocks72 | 72 | 42 | 20 | [Heads, windows, MLPs, gates](../configs/training/blocks.json) |
| blocks | 1,080 | 42 | 20 | [Expanded block grid](../configs/training/blocks_wide.json) |
| text | 20 | 42–44 | 10 | [Vocabulary and context](../configs/training/text.json) |
| depth | 9 | 42–44 | 4 | [Sharing at eight executed blocks](../configs/training/depth_plus.json) |

The two architecture commands train independently. For the original three-seed grid, checkpoint reuse, depth recurrence, six-trial comparisons and the six CLI agents, use [the individual study instructions](RETRAIN.md). The text and depth grids are also available for exploratory program searches. Only the completed comparisons in [results](../results/README.md) contributed to the submitted results.

Inspect an individual configuration or train a custom candidate:

```bash
python research.py show --config blocks --profile team
python research.py train --config blocks --profile team --out runs/one-block \
    --set kv_heads=2 --set window_pattern=SL --set mlp=relu2 --set value_gate=learned
```

For a partial grid append `--limit 5` to a train command. Resume by repeating the same command without the limit. Completed checkpoints are retained. A full grid is required for agent search. Use a new directory if the data, source or training configuration changes. The team profile uses 730 steps, 32,768 targets per step and a 16,000,000-byte model budget. The optimizer worker additionally checks the RTX 4090 and registered corpus fingerprint.

## Start the proposer

Use the [llama.cpp b12359 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12359) with its `llama-server` on PATH. Download the [Qwen3-4B-Instruct-2507 Q4_K_M weights](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9) and set the model path. Run the server in a second terminal. Leave it running while collecting new agent decisions.

```bash
MODEL=/path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
llama-server --model "$MODEL" --alias qwen3-4b --host 127.0.0.1 --port 18931 \
  --parallel 1 --ctx-size 8192 --seed 5120 --offline --no-webui
```

Use `--n-gpu-layers 0` for CPU inference. Pass the same `--port` to the search command if you change it. The recorded model digest and sampling parameters are in [protocol.json](../results/optimizer_harness/protocol.json). Use llama.cpp because the rule protocol uses grammar-constrained decoding and the program protocol uses JSON schemas.

## Run new searches

### Rule selection

```bash
python experiment.py rules optimizer --run runs/opt --seeds 5120:5130
python experiment.py rules blocks72 --run runs/small --seeds 5120:5130
python experiment.py rules optimizer --run runs/opt --seeds 5120:5130 --named
```

`fixed` and `evolve` both rank with a Gaussian process. The latter can change eligibility before ranking. Both use the same proposer, as do the optional ablations `no_rollback`, `random_rules`, `route_only`, `plain` and `blind`. The defaults also run `uniform` and `gp_lcb`. For all four algorithmic baselines use `--arms uniform,evolution,gp_ei,gp_lcb`. Use `--named` to spell out the optimizer in the decision format or expose the architecture codebook. The original optimizer prompt includes a codebook even in coded mode.

### Executable ranking programs

```bash
python experiment.py program optimizer --run runs/opt --seeds 5120
python experiment.py program blocks72 --run runs/small --seeds 5120:5125
python experiment.py program blocks --run runs/wide --seeds 5120:5126
```

The seed range excludes the upper endpoint. Two random observations and the first model decision are shared among the three Qwen arms. At query 4, `fixed` keeps the initial program, `memory` can edit instructions, and `rsi` can edit the scoring expression and shortlist length as well. The agent reviews the outcome after each query. No two-step rollback applies. The other two arms are direct GP and uniform search. For optional DeepSeek and Astra runs see [provider adapters](../adapters/pilots/README.md).

### Output

Each protocol writes a subdirectory named `rules`, `rules_named` or `program` below the run directory. `traces/` holds each seed and arm. `winners.json` locks the best validation design from each run. `summary.json` reports means and paired wins, ties, losses and BPB gains. The full program comparison also produces `analysis.md`, CSVs and JSON. Keep a separate run directory per set of seeds and arms. Stop the proposer before rescoring if it shares the training GPU.

## Score the selected models

```bash
SHARD=/path/to/shard_06542.parquet
python experiment.py score --run runs/opt --protocol rules --shard "$SHARD"
python experiment.py score --run runs/opt --protocol program --shard "$SHARD"
```

The scorer reloads each selected model, verifies validation BPB, and writes byte-weighted loss on eight additional text blocks to `held_out.csv` in the protocol directory. With the CPU smoke profile it uses the local confirmation split. No held-out scores enter the agent prompts.

## Reuse the published measurements

To run **new agent decisions** against the existing scores, add `--published` and choose a fresh output directory. This skips training. For example, with the model server already running:

```bash
python experiment.py rules optimizer --published --run runs/new-search --seeds 5120
python experiment.py program blocks72 --published --run runs/new-program --seeds 5120
```

The repository includes measured scores and decisions, not weight files. Use a newly trained grid for checkpoint rescoring. Repeating training or model inference can produce different scores and decisions. [Offline replay](../results/README.md) checks the recorded experiments without generating new ones.
