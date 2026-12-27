GitHub: <https://github.com/XjunLi/CSCI5120-GP>

# Harness-Level Self-Improvement in Language Model Agents

CSCI5120 · Group 15 · *When Does Adaptive Search Help?*

A language model proposes Transformer experiments, observes validation loss and revises the software that selects its next candidates. We study two forms of harness improvement with the proposer weights fixed. In **rule selection**, the agent tries a rule for two queries, then keeps or reverses it. In **program editing**, the agent can rewrite the ranking function itself.

We completed 2,454 training runs across depth and sharing, tokenization, block design and optimization. With coded optimizer choices, adaptive rules won eight of ten paired searches. The prompt included a key to the codes. On the 72-design block grid, eight pairs tied. [Results by study](results/README.md) · [Interactive demo](demo/index.html) (open locally)

## Train models and run the harness

Use Python 3.12, [uv](https://docs.astral.sh/uv/), Linux and one BF16 CUDA GPU. The optimizer study uses an RTX 4090. Clone the repository and run the commands from its root.

```bash
git clone --recursive https://github.com/XjunLi/CSCI5120-GP.git
cd CSCI5120-GP
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install --torch-backend cu128 -r requirements-research.txt
python research.py prepare --profile team
python experiment.py train optimizer --profile team --run runs/opt
```

Training produces 1,000 checkpoints and a new score table. Start [the local Qwen server](docs/EXPERIMENTS.md#start-the-proposer) in another terminal, then run the two experiments against **your new table**.

```bash
python experiment.py rules optimizer --run runs/opt --seeds 5120:5130
python experiment.py program optimizer --run runs/opt --seeds 5120
```

Read `runs/opt/rules/summary.json` and `runs/opt/program/summary.json`. Each run also saves the proposals and scores. [Score the winners on held-out text](docs/EXPERIMENTS.md#score-the-selected-models) after selection.

- [CPU example, full grids and harness options](docs/EXPERIMENTS.md)
- [Individual training studies, paired runs and six coding clients](docs/RETRAIN.md)
- [Training configs](configs/training/) · [Search settings](configs/studies.json) · [Earlier NAS pilot](NAS.md)
