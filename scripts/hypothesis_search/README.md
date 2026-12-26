# Self-editing search over a fixed evaluator

This is a separate experiment. The original 20-query paper, scores and programs are unchanged. The first comparison here is paired **fixed vs. rsi** at query 20 on the 1,000-row optimizer grid. The remaining domains, intermediate checkpoints and component comparisons are exploratory. The old study and this one have different interfaces, initial observations and generation budgets.

## What the agent changes

Every search starts with two randomly selected observations. They count toward the budget. At query 3 the language model writes its first executable ranking expression, decides how many ranked candidates to inspect and writes instructions for its future review process. The agent then sees the shortlist, specifies the actual comparison and predicts the direction of change **before** receiving a BPB. All three model arms share this entire first decision.

At each subsequent query the agent reads its current program, its own review instructions, previous scores and recent tests. It assesses the last prediction, proposes a hypothesis and drafts a new version. The condition determines which parts take effect.

| Arm | Candidate program and width | Instructions for the next review |
|---|---|---|
| fixed | initial | initial |
| memory | initial | agent edits |
| rsi | agent edits | agent edits |

All agents can revise their scientific hypotheses and select a test. A program acts on every remaining row. Its author can offer 1 to 16 choices, including a single deterministic recommendation. There is no menu of search strategies, handcrafted update cadence, promotion test or rollback policy. The executable language supports arithmetic, conditional expressions, configuration variables and statistics of observed trials. The evaluator interprets a checked expression tree with no file access, process execution or access to the hidden score vector. Search memory resets across seeds. The model weights, expression interpreter and evaluation protocol stay fixed.

The two algorithmic controls use uniform sampling without replacement and a Gaussian process with a lower confidence bound. They share the first two queries. Only one score is disclosed per query. Review, formula repair and choice calls are metered separately. Failed calls and incomplete trajectories remain available for audit.

## Data and comparisons

| Table | Candidate count | Queries | Training seeds per candidate |
|---|---:|---:|---:|
| optimizer | 1,000 | 20 | 1 |
| blocks | 1,080 | 20 | 1 |
| blocks72 | 72 | 20 | 1 |
| schedule | 90 | 20 | 3 |
| text | 20 | 10 | 3 |
| depth | 9 | 4 | 3 |

The smaller text and depth tables are pilot checks. Independent RTX 4090 sweeps target 46 depth designs and 52 vocabulary/context designs. Filter models exceeding 16,000,000 bytes, require at least 40 valid candidates and use 20 queries per run. Each new model receives 730 updates of 32,768 targets with training seed 42. Keep these sweeps separate from the team measurements.

The architecture tables use [YU Zhouliang's archived measurements](https://github.com/XjunLi/CSCI5120-GP/tree/33da9725f75c32bd3cad4928dbfb322141ada4be/results/blocks). The wider grid reuses all 72 original seed-42 configurations. We restore design order before constructing either table and do not expose the score ranking. The 72-cell comparison is a sensitivity analysis with overlapping measurements. Run `python scripts/hypothesis_search/build_blocks.py --check` and launch `bash scripts/hypothesis_search/run_gpu.sh blocks,blocks72 results/hypothesis_domains architecture` to run both.

The model is Qwen3-4B-Instruct-2507 Q4_K_M, temperature 0.6, top-p 0.9, top-k 20. Use search seeds 5120 through 5129. Mean paired gain is best fixed BPB minus best rsi BPB. Report wins, ties, losses and the two-sided sign-flip test across complete pairs. Separately report formula changes, ties in ranking, predictions and how often selected trials would be missing under the original program with the same observed history. This last check measures opportunity, not the outcome of a different search.

These runs select on development BPB. The designers have seen the original tables. No confirmation or fresh scores are shown to agents. A new claim about generalization requires a separate evaluation after freezing the winners. Preserve complete comparisons even when a method loses.

## Reproduction

Use Python 3.12 and NumPy 2.5.5. The four archived JSON tables include their source revisions. With team git history available, run `python scripts/hypothesis_search/build_domains.py --check`. Run `python -m unittest discover -s scripts/hypothesis_search` to check the interpreter, tables and matched trajectories. Tests use mock decisions and a temporary output directory.

On the allocated node, set WORK to a private scratch directory and PY to the Python executable. Run `bash scripts/hypothesis_search/prepare.sh` for the pinned model and CUDA build. Run `bash scripts/hypothesis_search/run_gpu.sh optimizer,schedule,text,depth` under Slurm. Training a new table uses `EXPAND_ROOT=... bash scripts/hypothesis_search/expand.sh "$PWD" depth4090 "$WORK/tables"` with the prepared training environment. Use `text4090` for the vocabulary grid. Pass the domain, table directory and study name to run_gpu.sh for each new table.

The output folder contains tables, per-seed runs, environment logs and summary files. To recompute results run `python scripts/hypothesis_search/analysis.py STUDY/runs --tables STUDY/tables --seeds 5120:5130 --out STUDY/summary`. Only the score table and recorded trajectories are required for this analysis.
