"""Paired development-only analysis of a fresh tokenizer and context grid."""

import csv
import math
from itertools import product
from pathlib import Path
from statistics import mean, stdev


TRIAL = ("seed vocab_size context status val_bpb delta_bpb steps tokens training_seconds "
         "elapsed_seconds tokens_per_second parameters artifact_bytes peak_vram_mib gpu model_sha256").split()
CELL = ("vocab_size context n_ok n_oversize n_pending mean_bpb sd_bpb n_pairs delta_bpb "
        "delta_sd_bpb interaction_bpb interaction_sd_bpb mean_training_seconds "
        "mean_tokens_per_second mean_parameters mean_artifact_bytes max_vram_mib").split()
EFFECT = "factor level reference mean_bpb sd_bpb delta_bpb delta_sd_bpb".split()


def stats(values):
    return mean(values) if values else None, stdev(values) if len(values) >= 2 else None


def fmt(value, signed=False):
    return "—" if value is None else format(value, "+.6f" if signed else ".6f")


def key(config):
    return config["vocab_size"], config["context"]


def analyze(plan, rows):
    seeds, vocabs, contexts = (plan[k] for k in ("seeds", "vocabularies", "contexts"))
    if any(not x or len(set(x)) != len(x) for x in (seeds, vocabs, contexts)):
        raise ValueError("Grid axes must be nonempty and unique")
    base = key(plan["baseline"])
    groups = {p: {} for p in product(vocabs, contexts)}
    if base not in groups:
        raise ValueError("Grid must contain the baseline")
    if len({(r["steps"], r["tokens"]) for r in rows}) > 1:
        raise ValueError("Mixed training budgets")
    for row in rows:
        v, c = p = key(row["config"])
        seed = row["seed"]
        if p not in groups or seed not in seeds or seed in groups[p]:
            raise ValueError(f"Duplicate or unexpected training result {seed}, {p}")
        trial = {k: row.get(k) for k in TRIAL}
        if row["status"] == "oversize":
            trial["val_bpb"] = None
        elif row["status"] != "ok" or not (0 < row["val_bpb"] < math.inf):
            raise ValueError(f"Invalid status or BPB for {seed}, {p}")
        seconds = row["training_seconds"]
        trial.update(vocab_size=v, context=c, delta_bpb=None,
                     tokens_per_second=row["tokens"] / seconds if seconds else None)
        groups[p][seed] = trial

    trials, cells = [], {}
    for (v, c), group in groups.items():
        ordered = [group[s] for s in seeds if s in group]
        trials.extend(ordered)
        scores, deltas = [], []
        for trial in ordered:
            if trial["status"] == "ok":
                scores.append(trial["val_bpb"])
                reference = groups[base].get(trial["seed"], {}).get("val_bpb")
                if reference is not None:
                    trial["delta_bpb"] = trial["val_bpb"] - reference
                    deltas.append(trial["delta_bpb"])
        cell = dict(vocab_size=v, context=c, n_ok=len(scores), n_oversize=len(group) - len(scores),
                    n_pending=len(seeds) - len(group), n_pairs=len(deltas))
        cell["mean_bpb"], cell["sd_bpb"] = stats(scores)
        cell["delta_bpb"], cell["delta_sd_bpb"] = stats(deltas)
        for k in ("training_seconds", "tokens_per_second", "parameters", "artifact_bytes"):
            cell["mean_" + k] = stats([r[k] for r in ordered if r[k] is not None])[0]
        cell["max_vram_mib"] = max((r["peak_vram_mib"] for r in ordered if r["peak_vram_mib"] is not None),
                                   default=None)
        cells[v, c] = cell

    effects = []
    if all(cell["n_ok"] == len(seeds) for cell in cells.values()):
        # Average within seed first to preserve the pairing of all contrasts.
        scores = {p: [group[s]["val_bpb"] for s in seeds] for p, group in groups.items()}
        grand = list(map(mean, zip(*scores.values())))
        marginals = []
        for axis, (name, levels) in enumerate((("vocab_size", vocabs), ("context", contexts))):
            margins = {}
            for level in levels:
                series = [values for p, values in scores.items() if p[axis] == level]
                margins[level] = list(map(mean, zip(*series)))
            marginals.append(margins)
            for level, values in margins.items():
                ref = base[axis]
                deltas = [x - y for x, y in zip(values, margins[ref])]
                effect = dict(factor=name, level=level, reference=ref)
                effect["mean_bpb"], effect["sd_bpb"] = stats(values)
                effect["delta_bpb"], effect["delta_sd_bpb"] = stats(deltas)
                effects.append(effect)
        for (v, c), cell in cells.items():
            residual = [y - a - b + g for y, a, b, g in
                        zip(scores[v, c], marginals[0][v], marginals[1][c], grand)]
            cell["interaction_bpb"], cell["interaction_sd_bpb"] = stats(residual)
    return trials, cells, effects


def heatmap(plan, cells):
    vocabs, contexts = plan["vocabularies"], plan["contexts"]
    n = len(plan["seeds"])
    vals = [r["mean_bpb"] for r in cells.values() if r["n_ok"]]
    low, high = min(vals, default=0), max(vals, default=0)
    width, height = 920, 222 + 78 * len(vocabs)
    step = 752 / len(contexts)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
           '<title id="title">BPE 词表与训练上下文的开发集 BPB 均值</title>',
           '<defs><linearGradient id="scale"><stop stop-color="#0a5264"/>'
           '<stop offset="1" stop-color="#e9f5f1"/></linearGradient></defs>',
           f'<rect width="{width}" height="{height}" fill="#fff"/>',
           '<g font-family="Inter, Arial, PingFang SC, Microsoft YaHei, sans-serif" '
           'fill="#153347" style="font-variant-numeric:tabular-nums">']

    def label(x, y, value, size=15, weight=400, color="#153347", anchor="middle"):
        svg.append(f'<text text-anchor="{anchor}" x="{x}" y="{y}" fill="{color}" '
                   f'font-size="{size}" font-weight="{weight}">{value}</text>')

    mode = "CPU 联调" if plan["profile"] == "smoke" else "独立训练"
    label(34, 43, f"{mode}  /  开发集 BPB 均值", 23, 700, anchor="start")
    label(34, 75, "行按 BPE 词表大小排列，列为训练上下文长度。颜色越深，BPB 越低。", anchor="start")
    if low < high:
        svg.append('<rect x="672" y="30" width="210" height="10" rx="5" fill="url(#scale)"/>')
        label(672, 62, f"{low:.5f}", 14, anchor="start")
        label(882, 62, f"{high:.5f}", 14, anchor="end")
    label(76, 119, "词表", 15, 700)
    for j, c in enumerate(contexts):
        label(136 + (j + 0.5) * step, 119, c, 17, 700)
    for i, v in enumerate(vocabs):
        y = 135 + i * 78
        label(76, y + 42, v, 17, 700)
        for j, c in enumerate(contexts):
            x = 136 + j * step
            r = cells[v, c]
            value = r["mean_bpb"]
            ratio = (value - low) / (high - low) if value is not None and low < high else 0.5
            fill = "#" + "".join(f"{round(a + ratio * (b - a)):02x}"
                                 for a, b in zip((10, 82, 100), (233, 245, 241)))
            fg = "#fff" if ratio < 0.3 else "#062333"
            if value is None:
                fill, fg = "#f1f4f6", "#586e7b"
            mark = ' stroke="#cc691d" stroke-width="3"' if (v, c) == key(plan["baseline"]) else ""
            svg.append(f'<rect x="{x}" y="{y}" width="{step - 7}" height="71" rx="7" fill="{fill}"{mark}/>')
            center = x + (step - 7) / 2
            label(center, y + 32, fmt(value), 20, 700, fg)
            note = f"{r['n_ok']}/{n} 有效"
            if r["n_oversize"]:
                note += f" · {r['n_oversize']} 超限"
            label(center, y + 55, note, 13, 400, fg)
    label(34, height - 34, "橙框为新训练的基线。灰色表示尚无可用评分。样本未齐时，各格的种子集合可能不同。", 14,
          color="#415f70", anchor="start")
    return "\n".join(svg + ["</g></svg>", ""])


def summary(plan, trials, cells, effects):
    n = len(plan["seeds"])
    total = len(cells) * n
    valid = sum(r["n_ok"] for r in cells.values())
    v0, c0 = key(plan["baseline"])
    mode = "CPU 联调，不能用于课程结论" if plan["profile"] == "smoke" else "团队训练预算"
    lines = ["# BPE 词表与训练上下文的双因素消融", "",
             f"**{mode}**　完成 {len(trials)}/{total} 次训练，{valid} 次有效，"
             f"{len(trials) - valid} 次超限，{total - len(trials)} 次待完成。", "",
             f"种子为 {'、'.join(map(str, plan['seeds']))}，基线为词表 {v0}、上下文 {c0}。"
             "每个配置和种子都从头训练，基线也单独重训。这里只汇总本次网格的开发集评分，"
             "不复用原搜索的训练结果，也不使用确认集。", ""]
    if trials:
        seconds = sum(r["training_seconds"] for r in trials)
        lines += [f"每次训练 {trials[0]['steps']:,} 步，共 {trials[0]['tokens']:,} 个目标 token。"
                  f"已完成任务累计训练 {seconds / 3600:.2f} 小时，含超限模型。"
                  "多卡并行时累计训练时间会与实际经过时间不同。", ""]
    if effects:
        lowest = min(r["mean_bpb"] for r in cells.values())
        winners = [r for r in cells.values() if math.isclose(r["mean_bpb"], lowest, rel_tol=0, abs_tol=1e-12)]
        names = "、".join(f"{r['vocab_size']} × {r['context']}" for r in winners)
        delta = lowest - cells[v0, c0]["mean_bpb"]
        lines += [f"**最低平均开发 BPB 为 {lowest:.6f}**，对应 {names}（词表 × 上下文），"
                  f"相对基线差值为 {delta:+.6f}。"
                  "在同一开发集上选优可能高估收益，差值只作描述。", ""]
    else:
        lines += ["**各格尚未取得所有计划种子的有效评分。** 仅展示已有数据，不选全局最优，"
                  "不估计主效应和交互项。超限记录只计入进度和成本。", ""]
    lines += ["![开发集评分热图](heatmap.svg)", "", "## 同种子对照", "",
              "BPB 按量化回读后的每个 UTF-8 字节计算，越低越好。配对差为每个种子的配置 BPB 减去"
              "同种子基线 BPB，再对有效配对取均值。负值表示改善。所有 SD 均为跨种子的样本标准差，"
              "样本不足两个时留空。", "",
              "| 词表 | 上下文 | 有效 | BPB 均值 | SD | 配对数 | 配对差 | 差值 SD | 交互项 |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (v, c), r in cells.items():
        lines.append(f"| {v} | {c} | {r['n_ok']}/{n} | {fmt(r['mean_bpb'])} | {fmt(r['sd_bpb'])} "
                     f"| {r['n_pairs']} | {fmt(r['delta_bpb'], True)} | {fmt(r['delta_sd_bpb'])} "
                     f"| {fmt(r.get('interaction_bpb'), True)} |")
    if effects:
        lines += ["", "## 主效应与交互", "",
                  "对每个种子先等权平均另一个因素的全部水平，再与本因素的基线水平配对相减。"
                  "例如词表的差值平均了各个上下文中的词表变化。", "",
                  "| 因素 | 水平 | 参照水平 | 边际 BPB | SD | 平均差 | 差值 SD |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in effects:
            name = "词表" if r["factor"] == "vocab_size" else "上下文"
            lines.append(f"| {name} | {r['level']} | {r['reference']} | {fmt(r['mean_bpb'])} "
                         f"| {fmt(r['sd_bpb'])} | {fmt(r['delta_bpb'], True)} | {fmt(r['delta_sd_bpb'])} |")
        lines += ["", "交互项按每个种子的「本格 BPB − 同词表均值 − 同上下文均值 + 全网格均值」计算，再跨种子平均。"
                  "负值表示该组合的 BPB 低于两个主效应相加后的预测。少量种子的均值和 SD 不能证明统计显著性。"]
    lines += ["", "## 解读与复核", "",
              "- 固定 token 数时，不同词表覆盖的原文字节数和模型参数量都可能变化。"
              "同一词表下延长上下文会减少每步序列数。统一评估窗口衡量的是固定分块条件下的压缩表现。",
              "- [训练明细](trials.csv) 包含每次训练的目标数、耗时、吞吐量、显存和模型摘要。"
              "[组合统计](cells.csv) 中的成本涵盖全部完成记录，评分仅涵盖有效记录。"
              "[边际统计](effects.csv) 在网格不完整时仅含表头。"]
    return lines


def generate(root: Path, plan: dict, rows: list[dict]) -> Path:
    trials, cells, effects = analyze(plan, rows)
    out = root / "report"
    out.mkdir(exist_ok=True, parents=True)
    for name, fields, data in (("trials", TRIAL, trials), ("cells", CELL, cells.values()), ("effects", EFFECT, effects)):
        with (out / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)
    (out / "heatmap.svg").write_text(heatmap(plan, cells), encoding="utf-8")
    lines = summary(plan, trials, cells, effects)
    if (out / "search.md").is_file():
        lines.append("- [用本次网格复核原搜索轨迹](search.md)")
    path = out / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
