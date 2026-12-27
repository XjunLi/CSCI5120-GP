# Optimizer search evidence

The [experiment guide](../../docs/EXPERIMENTS.md) explains how to retrain the grid and run new searches. The [replay instructions](../../scripts/optimizer_harness/README.md) describe the scorer, the seven rule choices and the CLI setup. The original [training protocol](../../docs/OPTIMIZER_LOOKUP.md) is unchanged. The new held-out evaluation ran after all winners were locked.

## Experiment groups

Every trajectory contains 20 unique queries. The 10 search seeds are 5120 through 5129. These seeds change the action labels, ordering and decoding. Model training always used seed 42. The policy designers had previously seen the grid summary. Agents did not have access to unqueried scores. All language-model arms used the same local Qwen3-4B-Instruct-2507 Q4_K_M model. Algorithmic controls do not call a language model.

| Group | Search runs | Purpose |
|---|---:|---|
| `step` | 170 | Six real CLIs, seven controller conditions and four algorithmic controls, each with ten search seeds. Optimizer methods are represented by shuffled letters. |
| `native` | 18 | Six persistent CLI sessions per seed for seeds 5120 to 5122. Each query goes through the client's actual MCP tool loop. |
| `named` | 130 | Replace the method letter with its optimizer name, leaving the two other codes in place. Run all six CLIs and seven controller conditions. |
| `named_gp` | 60 | Apply the fixed Gaussian-process shortlist to each of the six CLIs, with names visible. Each client uses its own query history. |

The last two groups were specified after inspection of the first four coded runs per CLI showed that each stayed within one optimizer family. Treat them as exploratory sensitivity checks. A real CLI supplied the client instructions and API request. The adapter constrained each output to a valid, previously unqueried action with a prediction and two branches. No arm had access to unrestricted shell, network or repository tools. The local model is the same across clients. Each group measures a particular interface.

## Files

| File | Contents |
|---|---|
| [Design](design.csv) and [measurements](measurements.csv) | The public choices and the private evaluator table, published here for retrospective reproducibility. Do not expose the evaluator table to competing agents. |
| [Protocol](protocol.json), [session protocol](sessions.json), [follow-up](followup.json) | Recorded model identity, command versions, seeds, study decisions and provenance digests. Digests refer to the files used in the original experiment. |
| [Query history](queries.csv), [inference log](inference.csv) and [policy events](policy_events.csv) | 7,560 individual decisions, including 6,760 constrained model calls. The inference file stores only final actions, versions, hashes, token counts and receipt counts. Join by group, seed, arm and turn. |
| [Trajectories](trajectories.csv), [summary](summary.csv) and [curves](curves.csv) | Per-run winners, aggregate results and best-so-far BPB at each budget. `hit10` is the fraction of runs that visit a top-ten development configuration. |
| [Paired estimates](paired.csv), [sensitivity](sensitivity.csv) and [sessions](session_pairs.csv) | The first method minus the comparison method. Lower BPB favors the first method. Inference uses paired samples, with 50,000 paired bootstrap draws and all sign flips. The primary comparison is `evolve` versus `fixed` at 20 queries in `step`. Other comparisons are exploratory. |
| [Nominations](nominees.csv), [lock](locked_nominees.json), [splits](holdout.json) and [held-out measurements](holdout_scores.csv) | Winners were locked before rescoring. The fresh score weights eight subsequent ClimbMix document blocks by byte count. `confirm` is the older confirmation text used in previous team work. It is reported separately. |
| [Coverage](coverage.csv) | Count of distinct configurations, logged training cost and counterfactual cost using an on-demand cache. Times exclude language-model inference. |
| [SHA256SUMS](SHA256SUMS) | Checksums of the exported CSV and JSON files in this directory, with LF line endings. |

## Interpreting the comparisons

- `plain` uses the direct model and all observed scores. `blind` hides those scores. `fixed` always ranks the global candidate set with the surrogate. `evolve` adds trial, promotion and rollback. `route_only` omits the surrogate. `no_rollback` always accepts the proposed rule. `random_rules` samples a rule instead of following the model's branch.
- `uniform` draws without replacement. `evolution` uses an aging population with mutation of one field. `gp_ei` and `gp_lcb` choose the acquisition optimum directly.
- Histories and ranking summaries exclude setup time. One Pi cache-cleanup error after a validated response was recovered using the original response and its request digest. That decision's time uses model inference time only. No trial was redrawn.
- For each model, 730 updates × 32,768 targets = 23,920,640 target tokens. The score is evaluated after int8 export and reload. This is a team ClimbMix benchmark inspired by Parameter Golf. Scores do not transfer to the official competition leaderboard.
- All 20-query winners and the primary 6-query winners were locked. The 6-query column is a prefix of this experiment. The earlier team six-turn protocol allowed a single parameter change and a different starting point. Its results should be cited separately.

With the original model artifacts and validation shard, `python scripts/optimizer_harness/rescore.py --shard PATH --artifacts DIR --output NEW.csv` reruns model evaluation. It requires the pinned autoresearch submodule, the research dependencies and one compatible GPU. Model weights, raw text, host information, user profiles and full CLI session contents are excluded.
