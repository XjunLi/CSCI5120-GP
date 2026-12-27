# Depth recurrence and parameter sharing

[Full report in Chinese](../../docs/depth/README.md) · [Training and reproduction guide](https://github.com/XjunLi/CSCI5120-GP/blob/17bd23f0ec57379decce0160f5c2c86d4f4c139b/docs/DEPTH_PLUS.md) · [Data checksums](SHA256SUMS)

We trained 117 small language models on the team's ClimbMix subset. Each model received 730 updates and 23,920,640 target tokens on one H200. All exports fit the 16,000,000-byte cap. All scores here are **development** bits per UTF-8 byte after int8 compression and reload. Lower is better. Confirmation is pending team-wide selection freeze.

## Findings

At eight executed blocks, reusing four blocks twice reduced trainable parameters by 35.19% relative to eight independent blocks. The mean development improvement was 0.002351 BPB, with mixed signs across seeds. At exactly 11,272,336 parameters and shared attention, spending the extra capacity on independent MLPs instead of independent value tables lowered BPB by 0.020673 on average. All three paired differences favored independent MLPs.

Each stage compared six fixed-policy and six adaptive-policy proposals per seed, starting from one shared baseline. Both policies used feedback. Only the adaptive arm enforced the proposed rule after round two. Positive differences favor the adaptive arm.

| Stage | Runs | Search baseline | Fixed − adaptive, mean ± sample SD | Adaptive wins |
|---|---:|---|---:|---:|
| [Original](../../docs/depth/tables/depth/) | 51 | 6×1 | +0.002569 ± 0.004266 | 2/3 |
| [Extended](../../docs/depth/tables/depth_plus/) | 66 | 4×2, all tied | +0.001009 ± 0.002216 | 1/3 |

Seed 43 accounts for most of the average advantage in each stage. The paired trajectories can diverge before the rule takes effect. These results do not establish a consistent adaptive-search benefit. The stages reuse seeds 42–44 and differ in baseline, code and search space. Analyze them separately.

![Sharing pattern, parameter count and development BPB in the nine eight-block controls](../../docs/depth/figures/plus-ablation.png)

## Public tables

Each stage has the same six tables. The two input tables contain measurements and the search history. Four additional tables can be rebuilt from them.

| Contents | Original | Extended |
|---|---|---|
| One row per completed training run | [51 rows](../../docs/depth/tables/depth/development_runs.csv) | [66 rows](../../docs/depth/tables/depth_plus/development_runs.csv) |
| Round 0–6 for each arm and seed | [Trajectories](../../docs/depth/tables/depth/trajectory.csv) | [Trajectories](../../docs/depth/tables/depth_plus/trajectory.csv) |
| Best candidate per arm and paired BPB difference | [Pairs](../../docs/depth/tables/depth/search_pairs.csv) | [Pairs](../../docs/depth/tables/depth_plus/search_pairs.csv) |
| Independent ablations only | [4 architectures](../../docs/depth/tables/depth/architectures.csv) | [9 architectures](../../docs/depth/tables/depth_plus/architectures.csv) |
| Within-seed comparisons, left minus right | [Contrasts](../../docs/depth/tables/depth/contrasts.csv) | [Contrasts](../../docs/depth/tables/depth_plus/contrasts.csv) |
| Matched retraining gaps within each seed | [15 pairs](../../docs/depth/tables/depth/repeatability.csv) | [10 pairs](../../docs/depth/tables/depth_plus/repeatability.csv) |

- In `development_runs.csv` the `shared` row is counted once per seed. Round zero appears twice in the trajectory, once for each arm. The 84 trajectory rows across both stages describe 78 actual trainings including six shared baselines. Independent controls account for the other 39.
- `config` encodes U×R. A, M and V mark shared attention including gates, MLPs and value embeddings. A single pass has no reuse, even though its canonical flags are true. `pairs` repeats adjacent two-block groups. Training time excludes evaluation and proposing. Size includes the compressed export and counted source. Memory is peak allocated MiB.
- `parent_round` identifies the incumbent before a proposal. `kept` indicates strict improvement. `route` is the active policy and `next_route` applies after the observation. For adaptive rounds 3–6, `open_choices` counts legal edits under the same history without policy restrictions, and `allowed_choices` counts the remaining options. Blank cells indicate inapplicable fields.
- The data omit credentials, infrastructure metadata, prompts, raw replies, corpora and weights. The public check covers exported measurements, protocol consistency and arithmetic. It cannot rescore a checkpoint or reproduce a proprietary proposer's sampling.

## Reproduce the numbers

Run from the repository root with Python 3.10 or later. Verification uses only the standard library and does not call a GPU or a model service.

```bash
python scripts/depth_report/verify.py
```

To regenerate the four derived tables per stage and replace the checksum list, run `python scripts/depth_report/verify.py --rebuild` in a working copy after verifying the original files. The unmodified inputs should produce the same statistics. To redraw all five figures, install Matplotlib and a CJK font such as Noto Sans CJK SC, then run the following.

```bash
python scripts/depth_report/plot.py
# Optional explicit font
python scripts/depth_report/plot.py --font /path/to/CJK-font.ttf
```

The figures are saved in [docs/depth/figures](../../docs/depth/figures/). Font metrics and rendering can vary by platform. For training, use the [original revision](https://github.com/XjunLi/CSCI5120-GP/tree/666d2d7d6d70aa3ea9ab83502498ba583a74ab33) and the [extended revision](https://github.com/XjunLi/CSCI5120-GP/tree/17bd23f0ec57379decce0160f5c2c86d4f4c139b) in separate checkouts.
