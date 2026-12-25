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

## 执行与预算

每个正式模型沿用 730 步 × 32,768 = 23,920,640 个目标 token，microbatch 为 4,096 token，固定词表 8192、上下文 1024、宽度 256。种子 42、43、44 分别轮换九组的执行顺序。共 27 次训练，19,710 次更新，645,857,280 个训练目标 token。以上一次 4×2 和 8×1 每次约 103–106 秒为参考，粗估纯训练约 0.8 H200 卡时。启动、评估、抢占和空闲另计，真实耗时以新实验为准。

### 独立副本与本地检查

在已有 `666d2d7` 提交的仓库旁新建干净副本。压缩包中的补丁应用于新副本。若已使用包含改动的独立分支，跳过应用补丁的步骤。

```bash
git worktree add --detach ../CSCI5120-depth-plus 666d2d7d6d70aa3ea9ab83502498ba583a74ab33
cd ../CSCI5120-depth-plus
git submodule update --init --recursive
git apply --check /path/to/depth-plus.patch
git apply /path/to/depth-plus.patch
python -m unittest discover -s tests -p 'test_research*.py' -v
python sharing_study.py inventory
python sharing_study.py plan
python sharing_study.py run runs/sharing-smoke-42 --profile smoke --seed 42
```

### 阿里云正式消融

在已配置原研究依赖及单卡 PyTorch 的新副本中运行。三张 H200 可以分别分配三个种子。每个 DLC 作业只看见一张卡，三个作业共同使用已验证的同一份 team 数据。可在新副本中将原有只读数据目录链接为 `data/research-team`。若没有数据缓存，先单独执行 `python research.py prepare --profile team` 并核对 manifest。

```bash
# 在三个单卡作业中分别设置 SEED 为 42、43、44
python sharing_study.py run "runs/sharing-team-$SEED" --profile team --seed "$SEED"
```

重复同一命令会核对并复用完整记录，未完成的候选从头训练。此脚本只评估开发集。它既不向提案模型提供消融结果，也不读取确认集分数。

### 可选的六轮 RSI 扩展

沿用原有每轮只改一项、两臂共享基线、第二轮写规则、第三至四轮试用、第五至六轮保留或回退的协议。每个种子最多 13 次训练，三个种子合计另需 39 次。六轮只覆盖空间中的一小部分。若目的是比较共享组件，优先做九组对照。

```bash
python research.py init runs/plus-smoke-42 --track depth_plus --profile smoke --seed 42 --agent manual --model manual
python research.py brief runs/plus-smoke-42 fixed
python research.py step runs/plus-smoke-42 fixed examples/depth_plus.json
```

上例是手工接口联调。正式 RSI 应使用独立目录和真实提案器。原版云端适配器只接受 depth，需为 depth_plus 使用独立通道并放行新增的 `sharing` 状态。不要把原来的提示或胜者复制到新版本，当前扩展包不包含 Astra 服务。全组冻结前继续封存确认集。
