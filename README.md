# CSCI5120 · 用有限的训练预算检验 agent 的搜索策略

**同一个 agent 有六次实验机会。让它根据结果改写接下来的搜索规则，能否比始终自由选题找到更好的小语言模型？**

我们以 [Karpathy 的 autoresearch](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117) 为训练起点，固定优化器更新次数和模型体积上限。每位同学负责一组变量，在自己的方向上独立跑固定策略与自适应策略。四个方向是同一个问题的四次检验。

## 四个人各做什么

| 方向 | 本人和 agent 可以改的设置 | 第一条可检验的猜想 |
| --- | --- | --- |
| [`depth`](examples/depth.json) | 独立层数、共享层的循环次数 | 在相同 token 预算下，同一组层重复两遍能否降低 BPB？ |
| [`optimizer`](examples/optimizer.json) | Muon+AdamW 或 AdamW、矩阵学习率倍率、权重衰减、退火区间 | 矩阵学习率降至基线的 0.75 倍，能否改善短训练的收敛？ |
| [`blocks`](examples/blocks.json) | KV 头数、注意力窗口、MLP、值嵌入门控 | 用 GELU 保留负激活，能否降低压缩后的 BPB？ |
| [`text`](examples/text.json) | BPE 词表大小、训练上下文长度 | 词表从 8192 缩到 4096，输出层节省的成本能否抵消序列变长？ |

示例供人工联调用。正式比较让 agent 独立提出第一条假设。每轮只改当前最优配置的一个白名单字段，从头训练并压缩回读。开发集 BPB 严格下降且满足约束才保留，否则从原配置继续。无效、重复和超限的提案都占一次机会。[字段和可选值](lab/protocol.py)由运行器校验，agent 只提交 JSON。

## 我们的 harness 改变了什么

| 轮次 | 固定版 `fixed` | 自适应版 `adaptive` |
| --- | --- | --- |
| 1–2 | 读取本组历史，自由选未试过的相邻配置。第 2 轮预写成功和失败两条分支 | 同左 |
| 3–4 | 记录规则，继续自由选择 | 按第 2 轮结果执行对应分支，聚焦某字段或优先尝试探索最少的字段 |
| 5–6 | 继续自由选择 | 第 3–4 轮至少改善一次则沿用新规则，否则回退 |

例如第 2 轮尝试增大学习率，同时约定“若改善就继续细调，若失败就换到探索更少的变量”。失败后，固定版仍可试其他学习率，自适应版可能转向权重衰减。两边都能读到自己完整的实验结果。**允许演化的是选题规则，训练器、计分器、数据和预算始终固定。** 这是一次受限的策略更新。采用规则后表现好坏要通过两组配对实验判断。

## 第一次运行

从仓库根目录执行。已有克隆在更新 `main` 后运行 `git submodule update --init --recursive`。有未提交工作时另建目录。

```bash
git clone --branch main --recurse-submodules https://github.com/XjunLi/CSCI5120-GP.git CSCI5120-GP-main
cd CSCI5120-GP-main
uv venv --python 3.12 .venv
uv pip install --torch-backend cpu -r requirements-research.txt
```

激活虚拟环境。Linux 用 `source .venv/bin/activate`，PowerShell 用 `.\.venv\Scripts\Activate.ps1`。以下示例在 CPU 上训练基线，读取当前状态，提交一条假设并检查结果。

```bash
python research.py init runs/demo --track optimizer --profile smoke --agent manual --model manual
python research.py brief runs/demo fixed
python research.py step runs/demo fixed examples/optimizer.json
python research.py summary runs/demo
```

`smoke` 使用上游说明文本和 8 步 CPU 训练，只验证流程。[团队运行手册](docs/TEAM_RUNBOOK.md)给出了单卡数据准备、自动连续提案、外部 CLI 接入、恢复和汇总命令。人工示例与自动运行要用不同的目录。

本地模型服务就绪后，用下面一条命令完成两组搜索。每人替换目录和 `--track`，全组统一 `--agent` 版本和 `--model` 别名。命令默认跑 CPU，停在查看确认集之前。

```bash
python run_pair.py runs/optimizer-42 --track optimizer --seed 42 --agent llama.cpp-b12359 --model team-model
```

## 怎样判断实验成功

- `team` 使用固定 ClimbMix 子集、单张 BF16 CUDA GPU。每个模型执行 730 次优化器更新，每步 32,768 个目标 token，共 23,920,640 个。耗时单独记录。模型、配置、分词器和计入的代码合计最多 16,000,000 字节。压缩回读后在同一段原始文本上计算每字节比特数（BPB），越低越好。
- 同方向、同 agent、同模型版本、同种子的一对实验共享基线。每组各 6 次机会。两组结束后，按开发集锁定获胜模型，再在独立的确认文本上复评。主指标为 **固定版确认 BPB − 自适应版确认 BPB**，正值支持自适应版。保留所有种子和失败记录。
- 先在一个方向跑完一对，再铺开四个方向。每个方向每个种子最多训练 13 次，共 9,490 次更新。耗时随配置变化，按先导实验的实测单步耗时估算。固定步数版请新建实验目录，和旧计时版分开汇总。
- 比较 Codex、Pi、OpenCode、DeepSeek Harness 和 Claude Code 时，先让它们在同一方向、同一模型和同一预算下做题。不同方向的最高分不能用来给 agent 排名。

当前 `main` 采用课程实验协议。ClimbMix 子集、单卡预算及评分实现与官方 Parameter Golf 榜单不同。先前的 [Parameter Golf 查表和搜索实验](https://github.com/XjunLi/CSCI5120-GP/tree/feat/parameter-golf) 和 [早期 NAS 实验](NAS.md)保留在各自入口，分数分开报告。

## Joint search over BPE vocabulary size and training context

本节报告 `text` 方向 99 次训练的开发集结果，尚未在确认集复评。[单独查看实验报告](results/text/README.md)

After six rounds, adaptive search achieved lower development loss than fixed search on all three seeds. Most of the gap preceded the rule change. In an exploratory grid comparison, shortening context from 1,024 to 512 tokens lowered loss at 4,096 vocabulary entries and raised it at 6,144.

### Experimental design

We trained 99 models on ClimbMix (39 in paired searches and 60 in a factorial grid). Each received 730 updates of 32,768 target tokens, totaling 23,920,640 per model. All met the 16,000,000-byte limit. After int8 compression and reload, we measured bits per UTF-8 byte (BPB, lower is better) on the same development text.

### Paired search

For each seed, both policies shared a baseline with 8,192 BPE entries and a context of 1,024 tokens. Qwen2.5-7B-Instruct proposed one change per round. The fixed policy allowed any untested neighbor. Both policies retained only strict improvements.

The two policies separately trained the same first proposal, 6,144 × 1,024 (vocabulary × context). Their best scores differed by 0.002389 BPB on average after round 1. Rejection of the second proposal triggered a precommitted rule in all three adaptive runs, restricting rounds 3 and 4 to context changes. Neither policy improved during these rounds. All adaptive runs reverted to unrestricted search.

![Mean incumbent BPB and within-seed differences across six rounds.](results/text/paired_search/search_curves.png)

*Figure 1. Search trajectories. Round 0 denotes the shared baseline. Shading marks the intervention. The dashed line in (b) gives the paired difference after rescoring the observed proposals on the grid.*

*Table 1. Best development BPB after six rounds. The paired differences have a sample SD of 0.001272.*

| Seed | Baseline | Fixed | Adaptive | Fixed − adaptive |
|---:|---:|---:|---:|---:|
| 42 | 1.471819 | 1.471819 | 1.468880 | 0.002939 |
| 43 | 1.483248 | 1.478242 | 1.474703 | 0.003538 |
| 44 | 1.483343 | 1.476000 | 1.474901 | 0.001098 |
| Mean | 1.479470 | 1.475353 | 1.472828 | 0.002525 |

We rescored each proposal using the grid measurement for its configuration and seed. With proposal order held fixed, the running minima matched at every round for each seed. Different feedback could have altered later proposals. The data provide little evidence that adaptation caused the observed gap.

### Vocabulary and context length

We crossed five vocabulary sizes with four context lengths and trained each configuration from scratch on the same three seeds. Shortening context from 1,024 to 512 reduced mean BPB by 0.005074 at vocabulary size 4,096 and increased it by 0.007292 at 6,144. The direction reversed in all three seeds. The paired contrast (6,144 minus 4,096) averaged 0.012366 BPB (SD 0.007444). We selected this contrast after inspecting the grid.

![Development BPB for all 20 configurations and paired changes at vocabulary sizes 4,096 and 6,144.](results/text/tokenizer_context_grid/heatmap.png)

*Figure 2. Vocabulary and training context. (a) Darker cells indicate lower mean BPB. (b) Lines connect changes in BPB (512 minus 1,024 tokens) for the same seed. Diamonds denote means.*

*Table 2. The two lowest grid means and the baseline. SD is the sample standard deviation across training seeds.*

| Vocabulary | Context | Mean BPB | SD | Parameters |
|---:|---:|---:|---:|---:|
| 6,144 | 1,024 | 1.473622 | 0.004190 | 9,830,604 |
| 4,096 | 512 | 1.473808 | 0.003738 | 7,995,596 |
| 8,192 | 1,024 | 1.481672 | 0.001896 | 11,665,612 |

The two lowest grid means differed by 0.000186 BPB. The smaller model used 18.7% fewer parameters and achieved lower BPB on two seeds. Neither policy visited 4,096 × 512. Reaching it required changing both variables, and both policies rejected every proposal at 4,096 × 1,024.

### Limitations

Vocabulary size changes both parameter count and the amount of text seen at a fixed token budget. Evaluation used blocks of at most 1,024 tokens, limiting inference about longer dependencies. The confirmation split remains unevaluated.

### Supplementary material

[Search trials](results/text/paired_search/trials-42-44.csv) · [Paired scores](results/text/paired_search/dev-42-44.csv) · [Rescoring](results/text/paired_search/common-scores.csv) · [Full grid](results/text/tokenizer_context_grid/grid.csv) · [Training costs](results/text/tokenizer_context_grid/trials.csv)

[Context contrasts](results/text/tokenizer_context_grid/interaction.png) · [Marginal effects](results/text/tokenizer_context_grid/effects.png) (mean ± paired SD) · [Protocol](results/text/protocol.json) · [Reproduction](scripts/text/README.md) · [Checksums](results/text/SHA256SUMS)
