# Optimizer Track Experiments (`zhouliang/optimizer`)

Systematic study of optimizer search and optimizer–schedule dynamics under a strictly fixed short-horizon pretraining budget (**730 optimizer updates, 23,920,640 target tokens per model**, RTX 5090 BF16, ClimbMix `team` split, `≤ 16 MB` int8-compressed artifact constraint).

Across three progressive stages, **354 models** (**8.47B target tokens**) were trained and verified with **zero failed runs** (`354/354 ok`). All results reported here use the **development split** across paired seeds `42, 43, 44`; the **confirmation split remains unopened**.

---

## Summary of the Three Stages

| Stage | Directory | Scope | Models | Tokens | Main Takeaway |
|---|---|---|---:|---:|---|
| **Stage 1** | [`paired_search/`](paired_search/) | Course 6-turn `fixed` vs `adaptive` search (`Qwen3-8B-Q4_K_M`) | 39 | 0.93B | `Fixed` `1.469096` vs `Adaptive` `1.469072` (mean Δ = `+0.000024` BPB, 1/3 Adaptive wins; no stable advantage at 6 turns) |
| **Stage 2** | [`muon_grid/`](muon_grid/) | Controlled `Muon+AdamW` `matrix_lr_scale × warmdown` full grid (5×3×3) | 45 | 1.08B | Extending warmdown `0.50 → 0.75` improves 12/12 paired runs for LR ≥ 0.75×, but hurts at 0.50× (LR × warmdown interaction) |
| **Stage 3** | [`beyond_optimizers/`](beyond_optimizers/) | Fair 6-optimizer sweep & Muon mechanism ablation (6×5×3×3) | 270 | 6.46B | **Warmdown reversal** (44/45 vs 0/45 across optimizer families); **Polar Express** drives main gain, **NorMuon VR** helps consistently (37/45), **Cautious WD** stabilizes high LR |

---

## Key Visuals

### Stage 1 — Paired 6-Turn Course Search (`fixed` vs `adaptive`)

![Paired search curves](paired_search/search_curves.png)

| Seed | Baseline | Fixed | Adaptive | Fixed − Adaptive |
|---:|---:|---:|---:|---:|
| 42 | 1.467712 | **1.462902** | 1.463822 | −0.000920 |
| 43 | 1.478307 | **1.472969** | 1.473549 | −0.000580 |
| 44 | 1.479390 | 1.471418 | **1.469845** | +0.001573 |
| **Mean** | **1.475136** | **1.469096** | **1.469072** | **+0.000024** |

### Stage 2 — Muon+AdamW Learning Rate × Warmdown Interaction

![LR and warmdown interaction](muon_grid/interaction.png)

- Best cell: `matrix_lr_scale = 1.5` (`lr = 0.06`), `warmdown = 0.75`, `weight_decay = 0.2` → **1.468808** mean dev BPB (−0.518% vs fresh-retrained baseline `1.476459`).

### Stage 3 — Beyond Muon and AdamW (6 Optimizers, 270 Runs)

![6-optimizer comparison](beyond_optimizers/optimizer_comparison.png)

![Optimizer-schedule warmdown reversal](beyond_optimizers/warmdown_reversal.png)

![Muon mechanism ablation](beyond_optimizers/muon_ablation.png)

| Rank | Optimizer | Best LR | Best Warmdown | Best 3-Seed Mean ± SD | Held-Seed Mean | Median Time | Peak VRAM | Boundary Note |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **NorMuon** | `0.04` | `0.75` | **1.469109 ± 0.004663** | **1.471473** | 66.8 s | 1270.5 MiB | WD at upper bound |
| 2 | **Enhanced Muon** | `0.08` | `0.75` | **1.469199 ± 0.002863** | 1.471975 | 67.6 s | 1270.5 MiB | WD at upper bound (`lr=0.06`: `1.469230`) |
| 3 | **Muon (PE)** | `0.04` | `0.75` | 1.472767 ± 0.002673 | 1.472767 | 67.0 s | 1358.9 MiB | WD at upper bound |
| 4 | **SOAP\*** | `0.01` | `0.25` | 1.533571 ± 0.014035 | 1.533571 | 75.8 s | 1407.1 MiB | **LR at upper bound** & WD at lower bound |
| 5 | **AdamW** | `0.006` | `0.25` | 1.540645 ± 0.012111 | 1.548249 | 67.6 s | 1285.5 MiB | WD at lower bound |
| 6 | **Lion** | `0.001` | `0.25` | 1.648180 ± 0.062931 | 1.689413 | 66.1 s | 1305.0 MiB | WD at lower bound (shared WD=0.2) |

See [`beyond_optimizers/SUMMARY.md`](beyond_optimizers/SUMMARY.md) for the complete paired statistical breakdown, mechanism ablation numbers, and explicit boundary caveats.

---

## Reproducibility Notes

- Model checkpoints (`.ptz`) and raw ClimbMix shards stay on the training workstation and are excluded from Git per [`docs/TEAM_RUNBOOK.md`](../../docs/TEAM_RUNBOOK.md).
- Full SHA-256 digests, step/token counts, and exact run specs for Stage 1 are preserved in [`paired_search/records/`](paired_search/records/).
- Stage 3 experimental harness (`methods.py`, `search.py`, `report.py`, `check.py`) and plotting scripts (`plot_search_curves.py`, `analyze.py`, `analyze_beyond.py`) are included for direct reproduction.
