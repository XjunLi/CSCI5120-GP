GitHub: <https://github.com/XjunLi/CSCI5120-GP>

# When Does Adaptive Search Help?

CSCI5120 · Group 15

We study recursive self-improvement in the software that guides a language model’s experiments. The model observes validation loss and can revise either the rule that selects candidates or the program that ranks them. Its weights stay fixed.

We trained 2,454 Transformers across four studies. On the 1,000-configuration optimizer grid, adaptive selection won eight of ten paired searches. On the 72-design block grid, eight pairs tied. Each pair shared the same scores and 20-query budget. [Results](results/README.md) · [Interactive demo](demo/index.html) (open locally)

## Run the CPU demo

Install Git, Python 3 and [uv](https://docs.astral.sh/uv/). The launcher prepares an isolated Python 3.12 environment if necessary.

```bash
git clone --recursive https://github.com/XjunLi/CSCI5120-GP.git
cd CSCI5120-GP
python run.py
```

This trains nine small Transformers for eight updates each on local text. Random search and Gaussian process search each query four designs. The launcher reloads their winners and scores them on separate text. See `runs/demo-depth/program/summary.json` and `held_out.csv`. The demo uses no language model or API and produces development scores.

## Run the agent experiments

Install [llama-server and the Qwen3-4B weights](docs/EXPERIMENTS.md#start-the-proposer). The launcher starts and stops its own local server. To train the optimizer grid on one RTX 4090, run both search protocols and evaluate their winners, use

```bash
python run.py team --model /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
```

To run new agent decisions on the published optimizer scores, use

```bash
python run.py search --model /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --seeds 5120
```

Add `--study blocks72` for the architecture comparison. Each run saves its choices and scores under `runs/`. Repeat a command to resume it or pass a fresh `--run` directory.

- [Data, individual training commands, search protocols and evaluation](docs/EXPERIMENTS.md)
- [Original training studies and six coding clients](docs/RETRAIN.md)
- [Training configs](configs/training/) · [Search settings](configs/studies.json) · [Earlier NAS pilot](NAS.md)
