# 四人实验手册

## 先跑一对，再扩大规模

1. 全组先用同一提交、同一份数据和同一个提案模型。优化器方向先跑 `seed=42` 的完整配对，观察每轮耗时、显存、无效提案和真实改动。其余三人可同时做 CPU 联调。
2. 定好正式版本后，每人负责一个方向。按 42、43、44 三个种子分别建目录。奇偶种子交替先跑 `fixed` 或 `adaptive`。一张卡不要同时启动两次训练。推理服务放在 CPU 或另一张卡上。
3. 各组先完成两条搜索轨迹。全组冻结选型后统一执行 `confirm`。如果根据先导结果调整了规则，另建实验，先导结果单列。确认集一旦用于修订方法，下一次检验需要新留出数据。
4. 每位同学交一张六轮曲线、一条成功或失败的假设链、确认集配对差值和实际开销。报告两组的所有结果，包括退回基线的情形。最后再研究能否合并四人的发现，组合实验单独从头训练，不能直接相加各方向的收益。

## 训练和评分

[上游版本](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117)固定为 Git 子模块。课程运行器复用 GPT、MuonAdamW 和分词预处理，用 PyTorch SDPA 实现因果与局部注意力。数据读取、训练、压缩回读和搜索由本仓库管理。根目录旧的 `pyproject.toml` 与 `requirements.txt` 供 [NAS](../NAS.md) 使用。

| 设置 | `team` | `smoke` |
| --- | --- | --- |
| 训练数据 | ClimbMix 的 `shard_00000.parquet`，每篇最多 10,000 字符，合计 3,200 万字符 | 上游 README 文本 |
| 开发与确认 | `shard_06542.parquet` 两组互不复用的文档，各取 131,072 字符后用换行拼接 | 上游 program 的首尾各 1,500 字符 |
| 设备及每次训练预算 | 一张支持 BF16 的 CUDA GPU，730 次优化器更新，共 23,920,640 个目标 token | CPU，8 步，共 2,048 个目标 token |
| 宽度、总批量、微批量 | 256、32,768 tokens、4,096 tokens | 64、256 tokens、128 tokens |
| 初始词表、上下文、评估窗口 | 8192、1024、1024 | 416、64、64 |

默认 6 层、每层用一次、4 个查询头、2 个 KV 头、SSSL 窗口、ReLU²、可学习的值门控，使用 Muon+AdamW。模型每次用同一训练种子重新初始化，不续训父模型。每次更新累积 8 个微批，学习率和权重衰减按已完成步数占总步数的比例调度，Muon 动量在前 300 步爬升。训练耗时从优化器就绪后计起，包含抽样、前后向和更新，仅用于成本分析。提案服务超时和模型大小上限仍然有效。

### 为什么选 730 步

用 [ClimbMix 的训练分片](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/blob/915333b4f8b8684f39aeaafea600fea6f43fb703/shard_00000.parquet) 按上述规则截取 32,000,000 字符。参考词表 8192 下得到 7,966,391 个 token（含 BOS）。以约三倍语料量为目标，向上取整得到 `ceil(3 × 7,966,391 / 32,768) = 730`。固定这个值用于四个方向和全部种子。随机窗口有重复，不能视为完整遍历三轮。不同深度只要种子、语料、上下文和词表一致，就会抽到同一批序列。text 方向改变分词或上下文时，相同 token 数不保证相同原文。

核对 `spec.json` 的 `fixed.steps` 和每次完成训练后的 `steps`、`tokens`、`training_seconds`。每对最多执行 9,490 次更新，三个种子最多执行 28,470 次。按实测耗时付费，旧的计时实验须保留在不同目录。先导与正式实验若使用不同预算或源码，也要分开报告。

| 方向 | `team` 允许的字段和取值 |
| --- | --- |
| `depth` | `unique_layers` ∈ {2, 4, 6, 8, 10, 12}，`repeats` ∈ {1, 2, 3}。循环复用整组块和对应值嵌入，各次的残差标量独立。 |
| `optimizer` | `optimizer` ∈ {muon_adamw, adamw}，`matrix_lr_scale` ∈ {0.5, 0.75, 1.0, 1.25, 1.5}，`weight_decay` ∈ {0.0, 0.1, 0.2}，`warmdown` ∈ {0.25, 0.5, 0.75}。矩阵基础学习率随优化器分别为 0.04 和 0.001。 |
| `blocks` | `kv_heads` ∈ {1, 2, 4}，`window_pattern` ∈ {L, SL, SSSL, SSSSLL}，`mlp` ∈ {relu2, gelu, swiglu}，`value_gate` ∈ {learned, constant}。 |
| `text` | `vocab_size` ∈ {2048, 3072, 4096, 6144, 8192}，`context` ∈ {256, 512, 1024, 2048}。CPU 演示采用更小的候选值。 |

只在训练文本上学一次 BPE，各词表共用合并序列的对应前缀和一个 BOS。验证时使用相同的原始 UTF-8 文本和固定分块长度，检查可逆编码。逐个张量对称量化为 int8，用 zlib 压缩权重、配置和分词器，再重建模型。BPB 为目标 token 负对数似然之和除以 ln(2) 和原文总字节数。大小计入压缩包、上游训练和准备脚本、`research.py` 与 `lab/*.py`，不计 Python 依赖和提案服务。

## 准备 GPU 环境

Linux 示例。新克隆方法见[首页](../README.md)。使用独立的 Python 3.12 环境，以下以可运行 CUDA 12.8 版 PyTorch 的主机为例。

```bash
git submodule update --init --recursive
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python --torch-backend cu128 -r requirements-research.txt
source .venv-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=0
python research.py prepare --profile team
```

已有两个分片时改用 `python research.py prepare --profile team --source-dir /path/to/shards`，否则从[上游数据集](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)下载至上游缓存。预处理结果保存在 `data/research-team`。共享一次准备好的目录或核对 `manifest.json` 中的摘要。重复执行会验证已有缓存并直接复用。

## 连续六轮

示例使用本机独立的 llama.cpp 服务，提前准备可信的 GGUF 和 `llama-server`。在另一个终端将模型以固定别名载入，记录真实的权重摘要和服务版本。CPU 运行用 `smoke`，正式运行改为 `team`。

```bash
llama-server --model /path/to/model.gguf --alias team-model --host 127.0.0.1 --port 18421 --n-gpu-layers 0 --ctx-size 16384 --parallel 1 --temp 0 --seed 42 --offline --no-webui
```

在仓库根目录的虚拟环境中执行。将 `--track` 换成自己的方向，`--agent` 换成实际版本。入口自动按种子奇偶交替两组的先后顺序。

```bash
python run_pair.py runs/optimizer-42 --track optimizer --profile smoke --seed 42 --agent llama.cpp-b12359 --model team-model
```

如需逐组控制，也可以用下列底层命令。两个组共用一次 `init`，同一对只能使用一种输入模式。脚本调用的路径使用绝对路径。

```bash
track=optimizer
profile=smoke
seed=42
agent=llama.cpp-b12359
run="runs/$profile-$track-$agent-$seed"
py="$(command -v python)"
adapter="$PWD/agents/llama.py"
"$py" research.py init "$run" --track "$track" --profile "$profile" --seed "$seed" --agent "$agent" --model team-model
"$py" research.py loop "$run" fixed -- "$py" "$adapter" --port 18421
"$py" research.py loop "$run" adaptive -- "$py" "$adapter" --port 18421
"$py" research.py summary "$run"
```

`summary` 只输出开发集结果。两条轨迹完成后，用以下命令锁定模型并在确认文本上复评。相同目录重复确认会复用第一次的结果。

```bash
python research.py confirm "$run"
python team_report.py "$run"
```

- 如果训练中断，运行 `python research.py resume "$run" fixed`（或 `adaptive`）完成挂起的提案，然后重新执行对应的 `loop`。提案进程启动失败或超时没有收到答复时，原命令可以重跑。
- 如果想逐轮人工操作，另开目录。`brief` 打印 [program.md](../program.md) 与当前状态。把 agent 的单个 JSON 原样存入 `proposals/` 后交给 `step`。第 2 轮额外提供 `"rule": {"if_kept": "focus:matrix_lr_scale", "if_rejected": "broaden"}`，两个值都必须来自当前 `rule_choices`。
- 第 2 轮提交无效则沿用开放策略。聚焦字段耗尽时改选探索最少的字段。重复按完整配置去重。固定组记录但不执行规则，两组各自只看自己的历史。
- 运行器会拒绝跨组改参、修改预算、重复提交和实验中途更换受控源码。每人能新建不同方向的实验，分工由实验目录绑定。文件校验用于发现漂移。对有文件访问能力的 agent，需把推理进程放到独立环境，只转发标准输入输出，避免其接触评分器、模型文件和确认文本。

## 横向比较其他 agent

`loop` 可在 `--` 后接任何受信任的命令。该命令从 stdin 接收 UTF-8 提示和状态，从 stdout 只输出一个 JSON。每轮在全新的临时工作目录中调用一次，超时 180 秒。运行器只执行用户指定的命令，提案本身不执行代码。

[原生 CLI 适配器](../agents/native.py)使用本地端点，为每轮生成独立的配置与会话，检查版本并提取最终答复。先安装目标 CLI，在上面的命令中同时修改 `agent`、`adapter` 并重新计算 `run`。例如用 `agent=pi@1.6.0` 和 `adapter="$PWD/agents/native.py"`。可选前缀为 `codex@`、`pi@`、`opencode@`、`dsh@`（DeepSeek Harness）、`claude@`（Claude Code）、`claw@`（第三方 Claw Code），后接实际的完整版本号。需要指定可执行文件时在两条 `loop` 命令末尾都加 `--executable /absolute/path/to/cli`。

这是单轮提案能力对照。服务需要支持各自的接口，含 Responses、Chat Completions 或 Messages。不同 CLI 版本的命令参数可能变化，先在 `smoke` 上检查有效提案数。原生 CLI 与直接使用 JSON 约束解码的 `llama.py` 具有不同的格式保障，分开报告格式失败率。要单独归因于 harness，先固定方向、底座模型、解码参数和预算，按同一套协议比较。更换模型后只能比较整套系统。

## 交付和汇总

每对实验保留 `spec.json`、`input.json`、`baseline.json`、两个组的 `trial-*.json`、`winners.json` 和 `confirmation.json`，保留原目录层次。可在本地合并这些小文件，量化模型留在原运行机备查。`runs/`、`data/` 和 `proposals/` 不进入版本库。

```bash
python team_report.py runs/optimizer-42 runs/optimizer-43 runs/optimizer-44
python -m unittest discover -s tests -p 'test_research*.py' -v
```

`team_report.py` 检查记录链、锁定结果和实验条件，逐对列出开发和确认差值，多个种子时按方向给出均值与样本标准差。画图时，横轴为第 0–6 轮，纵轴为截至当轮最佳开发 BPB。无效轮沿用上一轮的最佳值。标出第 2 轮写规则、第 4 轮保留或回退的位置。复评使用已训练模型，衡量的是换文本后的表现。若要证明重新训练也稳定，需另用新种子重训锁定配置。
