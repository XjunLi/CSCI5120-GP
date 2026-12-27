# Recorded experiments

| Study | Trained models | Data |
|---|---:|---|
| Depth and parameter sharing | 117 | [Runs](depth/) and [tables](../docs/depth/tables/) |
| Tokenization and context | 99 | [Runs](text/) |
| Attention, MLP and gates | 1,238 | [Runs](blocks/) |
| Optimizer | 1,000 | [Scores and paired searches](optimizer_harness/) |

[Search tables](hypothesis_domains/) supply the scores used by the agents. The [program edits](self_edit/records/), [architecture runs](self_edit/study/architecture-v2/runs/) and [analysis](self_edit/analysis/) document the additional 65 search trajectories. [Source commits](revisions.json)

## Replay recorded decisions

Open [the demo](../demo/index.html) locally to follow individual decisions. From the repository root, use Python 3.12 and NumPy to replay the 520 decisions shown in the demo or rebuild the archived comparisons.

```bash
python -B scripts/replay/check_rsi.py
python -B scripts/replay/check.py
```

Replay uses the recorded scores and decisions. To train models or generate fresh proposals, follow the [experiment guide](../docs/EXPERIMENTS.md) and [study instructions](../docs/RETRAIN.md).
