# Running the optimizer search benchmark

## Replay the published decisions

From the repository root, use Python 3.12 and NumPy 2.5.5. No model runtime, GPU, network, or API key is needed to check the published comparison.

```sh
python scripts/optimizer_harness/replay.py
```

The checker verifies the file hashes, recomputes the candidate set available at every step, validates the 20 distinct choices per run, replays the precommitted rule changes, checks the original nominations, and recomputes the byte-weighted scores and group means. Independent verification of a model's forward pass requires the corresponding weights, which stay off Git.

To test another agent, keep one process of `python scripts/optimizer_harness/oracle.py --budget 20` alive for the entire run. Write a candidate index from 0 to 999 on each line and read one JSON response. Serve the [public design](../../results/optimizer_harness/design.csv) to the agent in an isolated workspace. Keep the score table, model hashes, reports and prior trajectories on the evaluator side.

## What evolves

[search.py](search.py) maps a training configuration to three fields and constructs a grammar from the remaining pool. [study.py](study.py) exposes a single legal choice, a prediction and two contingent rules per round. Model sampling and the candidate order vary by search seed. The underlying training measurements use a single fixed seed.

The fixed controller scores configurations with a Gaussian process using an equal mixture of method identity, log-rate similarity, setting identity and their product. It selects up to 16 candidates by posterior mean minus one standard deviation, then presents them in a seed-dependent order. The adaptive controller applies the same scorer after changing which candidates are eligible.

- `ANY` allows every untried configuration.
- `OPT`, `RATE` and `SET` vary a single axis around the incumbent. `LOCAL` allows any single-axis move.
- `COVER` takes the 100 least-covered combinations according to marginal visit counts weighted by the number of levels.
- `MIX` recombines levels from the four best trials so far. Empty pools fall back to `ANY`.

On queries 2, 6, 10, 14 and 18, the controller executes the model’s success or failure branch according to whether that query beat the incumbent. The selected rule runs for two queries. If it helped, the controller keeps it. Otherwise it restores the previous policy. The last trial ends when the budget is exhausted. No weights are updated. [supplement.py](supplement.py) repeats the comparison with actual method names, then gives each CLI the same fixed shortlisting procedure using only its own observations.

The [shared implementation](../shared_harness/search_core.py) defines rule updates, coverage, Gaussian process ranking and algorithmic baselines for both experiments. Their field names, code alphabets and coverage sizes are in [domains.json](../shared_harness/domains.json). The optimizer prompt includes a codebook. The named follow-up also uses optimizer names in the output and history.

## Running new model calls

The live adapters target Windows. The published scripts use repository-relative paths and a fresh `runs/optimizer_harness/` directory. The recorded protocol hashes describe the frozen study files before this path change and removal of machine-specific measurement fields. The portable runner records its own protocol hashes. Search logic is unchanged.

Set `HARNESS_TOOLS` to a local tool directory containing the following dependencies. The recorded [protocol](../../results/optimizer_harness/protocol.json) lists executable and sampling details.

- `local-inference/runtime/llama-server.exe` from [llama.cpp b12359](https://github.com/ggml-org/llama.cpp/releases/tag/b12359) and `local-inference/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` from [the pinned quantization](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/tree/a06e946bb6b655725eafa393f4a9745d460374c9).
- `node_modules` with `@earendil-works/pi-coding-agent@1.6.0`, `@opencode/cli@2.4.1` and `@anthropic-ai/claude-code@2.1.331`. The third-party [Claw Code 0.1.13](https://github.com/ultraworkers/claw-code/releases/tag/v0.1.13) executable goes under `claw/claw.exe`.
- Codex CLI 0.177.1 on PATH and the Windows DeepSeek Harness runtime reporting 0.2.1-rc.3. See [runtime.py](runtime.py) for the expected executable locations.

Start `python scripts/optimizer_harness/runtime.py` in one terminal. In a second terminal, run the following in order.

```sh
python scripts/optimizer_harness/bridge.py
python scripts/optimizer_harness/study.py
python scripts/optimizer_harness/native_loop.py --live
python scripts/optimizer_harness/supplement.py
```

The bridge test is a transport check. Without `--live` the native loop uses fixed test responses, does not access measurements, and writes no scored trajectories. The live native mode runs one persistent CLI per session with an MCP evaluation tool. The adapter forces the evaluation function, transmits the model-generated argument and verifies every feedback receipt. A fixed end-of-budget event closes the session.

For the primary mode, each CLI starts afresh with its own public history. The adapter retains the client’s instruction text, normalizes temporary paths and serializes requests through one local Chat Completions endpoint. It removes other tool declarations. This tests bounded decision making under a common model. CLI versions, operating system details and GPU kernels can affect a live rerun. The saved decision log is the reference for score reproduction.
