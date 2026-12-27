# Executable ranking programs

Each run starts with two random observations. At query 3 the agent proposes a hypothesis, a scoring expression, a shortlist width and instructions for reviewing the next result. The model arms share these first three decisions. From query 4 they differ in what can change.

| Arm | Ranking formula and width | Review instructions |
|---|---|---|
| `fixed` | Frozen | Frozen |
| `memory` | Frozen | Editable |
| `rsi` | Editable | Editable |

The interpreter exposes the candidate settings and past observations. It ranks untried designs, and only the selected design returns a score. Each agent can revise its scientific hypothesis. The two-query rollback rule in the [shortlist study](../optimizer_harness/README.md) does not apply here.

## Rebuild the evaluation tables

Run from the repository root. All measured scores come from local CSV files. The JSON tables retain the original training revisions and source digests. The 1,080-block grid includes the 72 seed-42 scores from the earlier grid.

```sh
python -B scripts/hypothesis_search/build_domains.py --out runs/tables
python -B scripts/hypothesis_search/build_blocks.py --out runs/tables
```

Use `--check` in place of `--out runs/tables` to compare regenerated tables with [the published inputs](../../results/hypothesis_domains). The text and depth inputs contain three-seed averages and serve as small test fixtures. Only the optimizer and block domains have completed program-editing comparisons.

## Recompute results from recorded choices

```sh
python -B scripts/hypothesis_search/analysis.py results/self_edit/study/architecture-v2/runs --tables results/hypothesis_domains --out runs/architecture
python -B -m unittest discover -s scripts/hypothesis_search
```

The analysis writes JSON, CSV, matched-pair CSV and Markdown outputs. Tests use temporary files and simulated decisions.

## Run local Qwen inference

The cluster wrapper requires a Slurm allocation on an RTX 4090, a scratch directory `WORK` and a Python executable `PY`. The preparation script fetches the pinned Qwen3-4B-Instruct-2507 Q4_K_M model and builds llama.cpp with CUDA 13.0. Each command uses a separate output directory under `WORK/study`. Seed ranges exclude the upper endpoint.

```sh
bash scripts/hypothesis_search/prepare.sh
SEEDS=5120:5121 bash scripts/hypothesis_search/run_gpu.sh optimizer results/hypothesis_domains optimizer
SEEDS=5120:5126 bash scripts/hypothesis_search/run_gpu.sh blocks results/hypothesis_domains blocks
SEEDS=5120:5125 bash scripts/hypothesis_search/run_gpu.sh blocks72 results/hypothesis_domains blocks72
```

If calling the archived `loop.py` directly, always supply `--domains` and `--seeds`. The historical defaults include a retired domain. Use only the settings shown above for the reported comparison.
