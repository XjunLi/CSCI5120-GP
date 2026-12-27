# Optimizer pilot adapters

These are portable adaptations of the programs used for the DeepSeek and Astra comparisons on optimizer search seed 5120. They use the bundled evaluation table and archived search interpreter under `scripts/hypothesis_search/`. The adaptations remove machine-specific configuration, require explicit consent for new calls and keep new trajectories separate from the recorded ones.

## Offline reproduction

From the extracted package root, using the same Python 3.12 and NumPy environment as the main verifier, run

```sh
python -B adapters/pilots/pilot.py
```

The default mode recomputes the search using the recorded replies. It rebuilds each prompt, looks up its digest, and compares the resulting full trajectory against the archived record. A missing reply stops the check. This mode does not run Codex, contact an API, request credentials or train any models. Temporary replay files are discarded. For a single provider, add `--provider astra` or `--provider deepseek`.

The program checks three DeepSeek arms (editable program, frozen program and instructions only) and two Astra arms (editable program and direct choice). Each arm has 20 queries. Within a provider, the arms share the two initial random choices and first model decision. The direct arm can choose any remaining combination starting at query 4.

## Optional live replication

Live mode sends prompts and observed experiment histories to the selected provider and can incur charges. It requires all three arguments below. Choose a new, nonexisting output directory outside the submission. Use a separate output directory for each provider. New results depend on current model availability, sampling, provider versions and account access. They can differ from the historical trajectories. The search seed governs the initial observations and tie breaks. It does not fix provider decoding.

For DeepSeek, set `DEEPSEEK_API_KEY` in your private process environment. The original request used the `deepseek-flash` alias in non-thinking mode, recorded as V4.1 Flash 1214. The alias can change. The adapter rejects unexpected model names, but an alias alone cannot guarantee the original weights. A local usage ledger applies the historical estimate of CNY 2 per run as a stopping rule. This estimate is not a billing guarantee. Set any required spending limits at the provider before opting in.

```sh
python -B adapters/pilots/pilot.py --live --provider deepseek --out ../new-deepseek-run
```

For Astra, set `CODEX_CLI` to a compatible native Codex CLI executable with an authenticated account and access to the recorded model. Each call uses a new temporary working directory, medium reasoning effort and the original read-only, tool-disabled options. The program rejects unexpected tool events. A CLI or account that lacks the required model or options cannot reproduce that live condition.

```sh
python -B adapters/pilots/pilot.py --live --provider astra --out ../new-astra-run
```

Live runs write provider replies under `calls/` and decisions under `runs/optimizer/5120/` in the specified output directory. This workflow uses measured scores from the supplied grid. It does not repeat Transformer training or validate new weights.
