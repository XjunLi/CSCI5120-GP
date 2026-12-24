# Matrix optimizer ablation

This exploratory study is separate from the six-turn course comparison. Use the development split only. The original run specifications are in ../optimizer-{42,43,44}. Load them through research.load_run for code, data and hardware checks. The local dependency is pytorch-optimizer==4.1.1 installed without transitive dependencies in deps. Use the existing .venv-gpu in the repository root.

Each method gets 15 configurations with three paired seeds each. Five method-specific matrix learning rates cross warmdown fractions 0.25, 0.5 and 0.75. The file plan.json freezes the execution order. Matrix weight decay starts at 0.2 and decreases linearly. The non-matrix groups (including embeddings and head) always use upstream AdamW. All results are development BPB after int8 export and reload. Each successful run uses 730 updates with 32,768 target tokens each. The byte count adds search.py and methods.py to the project convention. Installed dependencies are excluded.

- muon_pe uses upstream Nesterov momentum and Polar Express with unconditional decay and no variance reduction. It is a controlled variant, not the historical Muon implementation.
- normuon adds upstream variance reduction to muon_pe.
- enhanced additionally switches to upstream cautious weight decay.
- adamw uses the course matrix betas (0.8, 0.95) and eps 1e-10.
- soap uses library defaults (betas 0.95 and 0.95, refresh every 10 updates). Its first gradient initializes the basis and supplies the first parameter update. The initial covariance contribution is counted once.
- lion uses library defaults (betas 0.9 and 0.99).

From the repository root run bash runs/beyond/run.sh GPU_INDEX with one worker per free device. File locks distribute jobs. Restarting uses the same plan and skips recorded results. Run python3 runs/beyond/report.py --watch for periodic summaries. Raw records and compressed models stay in raw. The report checks hashes at completion. trials.csv retains failures. grid.csv includes settings with three valid results. by_method.csv selects the smallest mean over the three seeds. held_seed.csv selects using two seeds and scores the third in turn, on the same development split. This measures sensitivity to seed selection and does not establish out-of-sample generalization. Timing reflects local implementations. No confirmation data is scored.
