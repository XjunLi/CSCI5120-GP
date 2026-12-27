# Reproducing the text experiments

Run the commands from the repository root. The offline replay checks each recorded training manifest against the hashes in the [original protocol](../../results/text/protocol.json). It uses the supplied scores and does not require the original Git history.

## Check the recorded results

```bash
(cd results/text && shasum -a 256 -c SHA256SUMS)
python -B scripts/text/rebuild.py
python -B scripts/text/make_figures.py --out runs/text-plots
```

The checksum command is also available as `sha256sum -c SHA256SUMS` on Linux. Use Python 3.12 with the course dependency `filelock` for the table checks. The figure script uses matplotlib. Neither step trains models or opens the confirmation split. Without `--out`, the table script rebuilds into a temporary directory and checks the published tables. Use `--out runs/text-tables` to inspect a separate copy.

For the local scheduler and grid tests, initialize the pinned submodule and run `python -m unittest discover -s scripts/text/text_lab -t scripts/text`.

The original search records include agent hypotheses and SHA-256 links across trials. The grid input `measurements.jsonl` retains model hashes, configuration, budget, timing, memory and score for each training. Host-specific device UUIDs, process IDs and paths are omitted. These records support reanalysis. Checking the numerical BPB of a saved artifact from scratch also requires the original weights and data.

## Repeat training on a separate working copy

For the historical training environment, use a clean checkout of `f8f65e9` (trainer `666d2d7`) with two free BF16 GPUs at physical indices 2 and 3, the CUDA 12.8 build of PyTorch 2.9.1 and access to the upstream archives and data. The proposer uses the CPU. The launcher runs the search first and schedules a separate grid only when requested.

```bash
git submodule update --init --recursive
bash scripts/text/run.sh auto
bash scripts/text/run.sh logs
```

After `search_finished`, exit log following with Ctrl+C. Then run the next stage.

```bash
bash scripts/text/run.sh grid check
bash scripts/text/run.sh grid start --minutes 90
bash scripts/text/run.sh grid logs
bash scripts/text/run.sh grid status
bash scripts/text/run.sh grid show
```

This writes new files under `runs/`. Do not use the published grid as feedback for any live search. Repeated GPU measurements may vary even at a fixed seed. Use the original paired results when reporting the original search. Any future confirmation run requires a separate team decision to freeze selection.
