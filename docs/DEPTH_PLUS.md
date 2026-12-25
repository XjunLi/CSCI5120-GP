# Depth recurrence 与参数共享扩展实验

**研究问题**　在相同训练 token 数和相同执行深度下，哪些模块可以共享，哪些模块值得独立建模？在参数量相同的情况下，共享顺序是否也影响压缩回读后的开发 BPB？

## 版本和原有结果

[提交 666d2d7](https://github.com/XjunLi/CSCI5120-GP/tree/666d2d7d6d70aa3ea9ab83502498ba583a74ab33) 的 `depth` 只允许修改 U 和 R，共 18 种组合。原有 51 次训练合并去重后覆盖 15 种。其中 4×2 相比 8×1 节省 35.19% 的参数，两个种子的 BPB 更低，一个更高。原实验把三个模块一起共享，单凭这组结果无法判断应当优先共享哪个模块。

新增的 `depth_plus` 是独立的探索性实验。两条搜索轨迹共享 **4×2、全部共享、stack** 的基线，六个字段首轮都有合法变化。原 `depth` 的基线仍为 6×1。修改训练源码后，受控源码摘要和计入大小的代码字节会变化。请保留原版工作目录用于原结果的确认，扩展版使用新目录、重新训练对照，独立报告。

## 六个搜索维度

| 字段 | 值 | 含义 |
|---|---|---|
| `unique_layers` | 2、4、6、8、10、12 | U，为共享部分定义的基础层数 |
| `repeats` | 1、2、3 | R，前向执行 D = U × R 层 |
| `share_attention` | true / false | 是否复用注意力投影和对应的值门控 |
| `share_mlp` | true / false | 是否复用前馈网络 |
| `share_values` | true / false | 是否复用交替出现的 value embedding 表 |
| `layout` | stack / pairs | 4×2 时分别为 ABCDABCD 和 ABABCDCD |

在 4×2 中，关闭某个共享开关意味着相应的部分会有 8 份独立模块，value embedding 则为 4 张独立表。其余共享组件仍按选定顺序复用。每个执行位置的残差标量独立，注意力窗口按执行位置保持 SSSL 模式。以相邻两层为一组可保留上游奇偶位置的 value embedding 与门控结构。

**去重与限制**　R=1 时不实际复用权重，配置统一使用三个 true 和 stack，CSV 中的 none 对应这一情况。R>1 至少共享一项，三个开关全关时用 R=1 的同深度独立模型作对照，独立层数上限为 12。U=2 时两种顺序等价，只保留 stack。由此得到 6 + 2 × 7 × (1 + 5 × 2) = **160 种结构**。这是结构空间的大小。压缩包及计入源码合计必须不超过 16,000,000 字节，部分大模型可能超限。参数数目不能替代实际压缩字节数。

## 优先进行的九组对照

字母 A、M、V 分别指共享的注意力、MLP、value embedding。除最后一行之外，前八行覆盖这三个组件全部 2³ 种开关组合。每个模型均执行八层。

| 标记 | 配置 | 独立参数量 | 主要用途 |
|---|---|---:|---|
| AMV | 4×2 全部共享 | 9,175,184 | 循环基线 |
| AM | 4×2 仅解除 V 的共享 | 11,272,336 | 与 AV 精确匹配参数量 |
| AV | 4×2 仅解除 M 的共享 | 11,272,336 | 与 AM 比较预算分配 |
| A | 4×2 仅共享注意力 | 13,369,488 | 检验独立 M 和 V |
| MV | 4×2 仅解除 A 的共享 | 9,961,744 | 检验独立注意力 |
| M | 4×2 仅共享 MLP | 12,058,896 | 与 V 精确匹配参数量 |
| V | 4×2 仅共享 value embedding | 12,058,896 | 与 M 比较预算分配 |
| none | 8×1 全独立 | 14,156,048 | 无共享对照 |
| AMV-pairs | 4×2 全共享，按相邻两层循环 | 9,175,184 | 仅改变复用顺序 |

推荐先看以下两项，在每个种子内计算差值，最后报告三个配对差的均值、样本标准差和正值数。

1. **BPB(AM) − BPB(AV)**。正值意味着相同参数量下，将额外参数用于独立 MLP 的效果优于独立 value embedding。在本仓库的团队宽度和词表下，四个新增 MLP 和两张新增 value embedding 表都恰好增加 2,097,152 个参数。
2. **BPB(AMV) − BPB(AMV-pairs)**。正值意味着相邻两层循环更有利。该对比固定了参数量、执行层数和窗口位置。

其余结果用于观察三类组件的共享代价和交互。在同种子内固定另外两个开关，对目标组件计算共享减独立的四个差值，再按种子分别汇总。三个种子只适合描述方向与波动。两类模型参数不同的比较需同时报告字节数、训练时间、峰值显存。CPU smoke 数据只验证代码，不参与比较。

## 复现入口

两个阶段都用 seed 42、43、44，每个模型固定 730 步，每步 32,768 个目标 token。运行前按[团队手册](TEAM_RUNBOOK.md)准备 Python 3.12 和研究依赖。先从本分支根目录执行以下命令。

```bash
git submodule update --init --recursive
python -m unittest discover -s tests -p 'test_research*.py' -v
python sharing_study.py inventory
python sharing_study.py plan
python sharing_study.py run runs/share-smoke-42 --profile smoke --seed 42
python scripts/depth/pair.py runs/plus-smoke-42 --seed 42
```

前两条清单命令分别列出 160 种结构和 9 个预定对照。最后一条命令使用确定性的 CPU 测试提案器，按白名单依次取值，只检查两组六轮的流程。测试的文本来自上游说明文件，分数无研究意义。使用真实模型须提供独立提案服务。

### 第一阶段 · 固定原版源码

原版在 [666d2d7](https://github.com/XjunLi/CSCI5120-GP/tree/666d2d7d6d70aa3ea9ab83502498ba583a74ab33) 训练。为保持源码摘要一致，从本分支建立独立工作树并在原版目录内调用本分支的外部脚本。以下 Bash 示例默认使用 CPU。每个种子首先做 4×1、4×2、8×1，4×3 是追加对照。

```bash
scripts="$PWD/scripts/depth"
git worktree add --detach ../depth-original 666d2d7d6d70aa3ea9ab83502498ba583a74ab33
(
  cd ../depth-original || exit 1
  git submodule update --init --recursive
  python "$scripts/depth_tools.py" check
  python "$scripts/depth_tools.py" ablate --profile smoke --seed 42
  python "$scripts/depth_tools.py" ablate --profile smoke --seed 42 --third-only
  python "$scripts/pair.py" runs/depth-smoke-42 --track depth --seed 42
)
```

### 第二阶段 · 单卡训练与提案

每个独立工作树只需准备一次团队数据。已有团队缓存时核对 manifest 并复用，缺少时用 `python research.py prepare --profile team`。不要在已封存的目录重做预处理。每个正式任务仅可见一张支持 BF16 的 GPU。下例把 42 替换成 43 和 44，可分别提交到三张卡。

```bash
seed=42
python sharing_study.py run "runs/share-$seed" --profile team --seed "$seed"
python scripts/depth/pair.py "runs/plus-$seed" --profile team --seed "$seed" \
  --agent codex-subagent-medium-v1 --model gpt-6.3-astra \
  --mailbox "private_sessions/plus-$seed"
```

- 第一条训练命令轮换九种配置的顺序，独立于搜索。第二条需要外部提案服务。模型和 agent 标签只作记录，须与实际使用的服务一致。要在原版工作树复现第一阶段，使用上节的脚本路径、`--track depth` 和独立目录，把各命令的 profile 改为 team，给配对脚本传入同样的服务参数。
- [pair.py](../scripts/depth/pair.py) 对每个种子只初始化一次，共享基线后轮流运行两组并输出开发集汇总。偶数种子先 fixed，奇数种子先 adaptive。这便于单卡复现。第二阶段云端实测时两组在不同 GPU 上各自加锁，共用同一基线文件，启动顺序由资源池调度。各组内部保持顺序。
- [bridge.py](../scripts/depth/bridge.py) 将标准输入原样写成 `{seed}-{arm}-{round:02d}.prompt`。外部调度器只把该文件内容交给一轮独立的模型上下文，再把原样 JSON 原子写入同名 `.reply`。只允许提案器看到本轮内容，不能让它直接浏览收件目录、消融或其他组历史。仓库不包含外部模型服务、认证或原始提示。采样和 GPU 非逐位确定，复跑可能得到不同轨迹。
- 每对实验独占一个权限受限的收件目录。等待超过 165 秒时桥接进程退出，可让调度器完成原请求后重跑同一命令。配对脚本在中断的候选存在时先恢复，已写入的轮次不会重新提案。消融也可用原参数重跑并核对已有文件。不要更换受控源码、解释器、命令路径或提案服务后沿用旧目录。
- 运行止于开发集。团队冻结前不锁定胜者或做确认评估。原版与扩展版的模型、代码体积和基线不同，须分开汇总。
