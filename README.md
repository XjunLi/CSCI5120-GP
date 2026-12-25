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

## 深度循环与参数共享的实验结果

[完整课程报告](docs/depth/README.md) · [117 次训练的表格与复核方法](results/depth/README.md) · [扩展实验代码](https://github.com/XjunLi/CSCI5120-GP/tree/17bd23f0ec57379decce0160f5c2c86d4f4c139b)

原版 51 次训练比较基础层数和循环次数，扩展版 66 次训练进一步比较注意力、MLP、值嵌入共享及复用顺序。固定执行八层时，4×2 整组循环比 8×1 少用 35.19% 参数。在相同参数量且注意力共享的条件下，优先让 MLP 独立的模型在三个种子上都获得更低的开发 BPB。两阶段各自报告六轮搜索轨迹、假设与成本。确认结果待全组冻结选型后补充。
