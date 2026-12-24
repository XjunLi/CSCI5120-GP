# Beyond Muon and AdamW: 6-Optimizer Matrix Ablation Summary (Seeds 42–44)

## Experiment Setup & Verification

- **Budget**: Strictly fixed at **730 optimizer updates** and **23,920,640 target tokens** per model (`micro_batch = 4,096`, `total_batch = 32,768`).
- **Grid**: 6 matrix optimizers × 5 optimizer-specific matrix learning rates × 3 warmdown fractions (`0.25, 0.50, 0.75`) × 3 paired seeds (`42, 43, 44`) = **270 models** (~6.46B total tokens, **5.20 GPU-hours** across 2× RTX 5090).
- **Controlled design**: Non-matrix parameters (embeddings, LM head, residual scalars) always use pinned upstream AdamW; matrix weight decay starts at `0.2` and decays linearly. All three Muon variants (`muon_pe`, `normuon`, `enhanced`) share the exact same Nesterov momentum ramp and Polar Express orthogonalization to isolate NorMuon variance reduction and cautious weight decay cleanly.
- **Integrity checks**: **270 / 270 `ok`** (zero nonfinite/oversize/failed runs), **90 / 90 complete 3-seed cells**, artifact sizes `9.03–10.07 MB` (all well under the `16 MB` limit), all `.ptz` SHA-256 digests verified. **Confirmation split remains untouched.**

---

## 1. Overall Ranking (Development BPB, Lower Is Better)

| Rank | Optimizer | Best LR | Best Warmdown | Best 3-Seed Mean ± SD | Held-Seed Mean (LOO) | Median Time | Peak VRAM | Boundary Note |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | **NorMuon** | `0.04` | `0.75` | **1.469109 ± 0.004663** | **1.471473** | 66.8 s | 1270.5 MiB | WD at upper bound |
| 2 | **Enhanced Muon** | `0.08` | `0.75` | **1.469199 ± 0.002863** | 1.471975 | 67.6 s | 1270.5 MiB | WD at upper bound (`lr=0.06`: 1.469230) |
| 3 | **Muon (PE)** | `0.04` | `0.75` | 1.472767 ± 0.002673 | 1.472767 | 67.0 s | 1358.9 MiB | WD at upper bound |
| 4 | **SOAP\*** | `0.01` | `0.25` | 1.533571 ± 0.014035 | 1.533571 | 75.8 s | 1407.1 MiB | **LR at upper bound** & WD at lower bound |
| 5 | **AdamW** | `0.006` | `0.25` | 1.540645 ± 0.012111 | 1.548249 | 67.6 s | 1285.5 MiB | WD at lower bound |
| 6 | **Lion** | `0.001` | `0.25` | 1.648180 ± 0.062931 | 1.689413 | 66.1 s | 1305.0 MiB | WD at lower bound (shared WD=0.2) |

---

## 2. Core Research Findings

### Finding A — Optimizer–Schedule Coupling: Complete Warmdown Direction Reversal (44/45 vs 0/45)

Previously, single-optimizer Muon sweeps suggested that extending warmdown to `0.75` universally helps short-budget training. The 6-optimizer study **refutes** that generalization and uncovers a clean **family-level regime reversal**:

| Family | Optimizer | `wd=0.75` beats `wd=0.25` | Mean `(BPB₀.₂₅ − BPB₀.₇₅)` | Mean `(BPB₀.₅₀ − BPB₀.₇₅)` |
|---|---|---:|---:|---:|
| Muon family | `normuon` | **15 / 15** | `+0.01406` | `+0.00426` |
| Muon family | `enhanced` | **15 / 15** | `+0.01054` | `+0.00287` |
| Muon family | `muon_pe` | **14 / 15** | `+0.01428` | `+0.00611` |
| Adaptive / Sign | `soap` | **0 / 15** | `−0.03493` | `−0.02104` |
| Adaptive / Sign | `adamw` | **0 / 15** | `−0.03247` | `−0.02019` |
| Adaptive / Sign | `lion` | **0 / 15** | `−0.04018` | `−0.02249` |

- **Spectral-orthogonalized updates (Muon family)** consistently improve when entering linear decay early (`warmdown = 0.75`: **44 / 45** wins over `0.25`).
- **Coordinate/eigenbasis adaptive & sign optimizers (AdamW, SOAP, Lion)** consistently degrade under early decay and prefer late decay (`warmdown = 0.25`: **45 / 45** wins over `0.75`).

### Finding B — Decomposing Enhanced Muon (`muon_pe` → `normuon` → `enhanced`)

1. **Matrix orthogonalization (`adamw` → `muon_pe`) drives the dominant gain**: Even after giving AdamW a fair 15-cell sweep (improving AdamW from ~1.63 to `1.5406`), Polar Express orthogonalization alone drops best mean BPB to **`1.4728` (`−0.0679` BPB)**.
2. **NorMuon variance reduction (`muon_pe` → `normuon`) is robustly beneficial**: Wins **37 / 45** paired runs overall (mean `+0.006025` BPB) and **34 / 36** for `lr ≥ 0.04` (`9/9` at `0.06` and `0.10`, `8/9` at `0.04` and `0.08`). Improves best 3-seed mean from `1.472767` to **`1.469109` (`−0.003658` BPB)**.
3. **Cautious weight decay (`normuon` → `enhanced`) acts as a high-LR stabilizer rather than an optimum improver**:
   - At optimal settings, `normuon` (`1.469109`) and `enhanced` (`1.469199`) are effectively tied (and `normuon` slightly leads on held-seed mean: `1.471473` vs `1.471975`).
   - Across LRs, cautious WD shows a clear crossover: it **hurts at low LR** (`lr=0.02`: 2/9, `−0.0035`; `lr=0.04`: 1/9, `−0.0025`), but **consistently helps at high LR** (`lr=0.06`: 7/9, `+0.0022`; `lr=0.08`: 7/9, `+0.0040`; `lr=0.10`: 8/9, `+0.0044`; **15 / 18** for `lr ≥ 0.08`). Thus cautious WD shifts the optimal LR rightward (`0.04 → 0.06–0.08`) and widens high-LR tolerance.

### Finding C — SOAP, AdamW, Lion, and Wall-Clock Efficiency

- **SOAP vs AdamW**: At `lr=0.01, wd=0.25`, SOAP reaches `1.533571` (held-seed `1.533571`), outperforming AdamW's best `1.540645` (held-seed `1.548249`) by `−0.0071` BPB (`−0.0147` held-seed), at a cost of **+12% runtime** (`75.8 s` vs `67.6 s`) and **+122 MiB VRAM** (`1407` vs `1286 MiB`).
- **Fixed-token vs fixed-wall-clock ranking**: Because all three Muon variants run at essentially the same speed (`66.8–67.6 s`) and VRAM (`1270–1359 MiB`) as AdamW (`67.6 s`, `1286 MiB`), **the Muon family dominates under both fixed-token and fixed-wall-clock budgets**.
- **Lion**: Peaks cleanly inside its LR grid (`lr=0.001, wd=0.25`) at `1.648180`, with much higher cross-seed variance (`SD = 0.0629`).

---

## 3. Explicit Caveats & Potential Next Steps

1. **Search-boundary caveats**:
   - `SOAP` optimal LR (`0.01`) hit the upper boundary of its LR grid (and SOAP only surpassed AdamW at `0.01`), so higher LRs (`0.02, 0.03`) remain untested.
   - `warmdown` hit `0.75` (upper boundary) for all 3 Muon variants and `0.25` (lower boundary) for SOAP/AdamW/Lion; testing `0.0 / 0.1` (non-Muon) and `0.85 / 0.90` (Muon) would bound the true schedule optima.
   - `Lion` used the shared `weight_decay = 0.2`, whereas Lion often pairs smaller LR with larger WD.
2. **Confirmation / fresh-seed validation (Phase 3)**: All results above are on the development split across seeds 42–44. The confirmation split has **not** been opened yet.
3. **GitHub status**: Branch `zhouliang/optimizer` currently has no committed results yet (`666d2d7`, synced with `main`).

## Generated Figures

- `optimizer_comparison.png` — Best 3-seed mean, held-seed mean, and wall-clock/VRAM efficiency frontier.
- `warmdown_reversal.png` — 2×3 LR × warmdown curves showing the 44/45 vs 0/45 schedule reversal.
- `muon_ablation.png` — Muon variant curves at `wd=0.75` and marginal paired component gains by LR.
