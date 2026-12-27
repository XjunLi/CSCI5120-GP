"""Compare historical search decisions with a new, development-only grid."""

import csv
import math
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean


def key(config):
    return config["vocab_size"], config["context"]


def random_open(scores, start, rounds=6):
    """Integrate all uniform open-policy paths, including ties and dead ends."""
    optimum = min(scores.values())
    neighbors = {p: [q for q in scores if (p[0] == q[0]) != (p[1] == q[1])] for p in scores}

    @lru_cache(None)
    def visit(best, seen):
        if scores[best] == optimum:
            return optimum, 1.0
        if len(seen) > rounds:
            return scores[best], 0.0
        children = [visit(q if scores[q] < scores[best] else best, seen | {q})
                    for q in neighbors[best] if q not in seen]
        if not children:
            return scores[best], 0.0
        return tuple(fmean(values) for values in zip(*children))

    result = visit(start, frozenset([start]))
    visit.cache_clear()
    return result


FIELDS = ("seed arm winner_round vocab_size context original_bpb rerun_bpb grid_min_bpb "
          "gap_bpb rank coverage grid_size open_expected_bpb open_hit_probability "
          "open_minus_rerun_bpb").split()


def transfer_table(out, results, scores, start):
    """Score each original winner on every *other* training seed, with no reselection."""
    lines = []
    with (out / "transfer.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["selection_seed", "arm", "vocab_size", "context", "evaluation_seed",
                         "winner_bpb", "baseline_bpb", "winner_minus_baseline_bpb"])
        if len(scores) < 2:
            return lines
        lines = ["", "## 换训练种子后，原胜出配置是否仍有改善", "",
                 "固定原胜出配置，在其余训练种子的网格中查分。逐个减去对应种子的新基线后取平均，"
                 "负值表示改善。开发文本仍相同，且多个对照会共享测量，不能当成独立样本或确认集结果。", "",
                 "| 选型种子 | 组别 | 词表 × 上下文 | 其余种子平均差 | 改善次数 |",
                 "|---|---|---:|---:|---:|"]
        for seed, arm, _, v, c, *_ in results:
            deltas = []
            for other, grid in scores.items():
                if other == seed:
                    continue
                delta = grid[v, c] - grid[start]
                deltas.append(delta)
                writer.writerow([seed, arm, v, c, other, grid[v, c], grid[start], delta])
            lines.append(f"| {seed} | {arm} | {v} × {c} | {fmean(deltas):+.7f} | "
                         f"{sum(d < 0 for d in deltas)}/{len(deltas)} |")
    return lines + ["", "[逐对换种子结果](transfer.csv)"]


def generate(root: Path, plan: dict, rows: list[dict]) -> Path:
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    grid = set(product(plan["vocabularies"], plan["contexts"]))
    results, references, checks, skipped = [], [], [], []
    complete_scores = {}
    start = key(plan["baseline"])
    for seed in plan["seeds"]:
        history = plan.get("history", {}).get(str(seed))
        if not history:
            skipped.append(f"{seed} 缺少原搜索记录")
            continue
        runs = [r for r in rows if r["seed"] == seed]
        scores = {key(r["config"]): r["val_bpb"] for r in runs if r["status"] == "ok"
                  and math.isfinite(r["val_bpb"]) and r["val_bpb"] > 0}
        if len(runs) != len(grid) or scores.keys() != grid:
            skipped.append(f"{seed} 未满足每个配置恰好有一份有效结果（有效配置 {len(scores)}/{len(grid)}）")
            continue
        complete_scores[seed] = scores
        optimum = min(scores.values())
        expected, hit = random_open(scores, start)
        references.append(f"| {seed} | {optimum:.7f} | {expected:.7f} | {hit:.3%} |")
        old = {}
        for arm in ("fixed", "adaptive"):
            trials = history[arm]
            winner = max((r for r in trials if r.get("kept")), key=lambda r: r["round"],
                         default=history["baseline"])
            old[arm] = {key(r["config"]): r["val_bpb"] for r in trials if r["status"] == "ok"}
            point = key(winner["config"])
            score = scores[point]
            rank = 1 + sum(s < score for s in scores.values())
            results.append([seed, arm, winner["round"], *point, winner["val_bpb"], score, optimum,
                            score - optimum, rank, len(old[arm].keys() | {start}), len(grid),
                            expected, hit, expected - score])
        fixed, adaptive = old["fixed"], old["adaptive"]
        overlap = fixed.keys() & adaptive.keys()
        paired = [abs(fixed[p] - adaptive[p]) for p in overlap]
        drift = [abs(history["baseline"]["val_bpb"] - scores[start])]
        drift += [abs(s - scores[p]) for data in old.values() for p, s in data.items()]
        delta = f"{max(paired):.3g}" if paired else "—"
        size = len(fixed.keys() | adaptive.keys() | {start})
        checks.append(f"| {seed} | {size}/{len(grid)} | {len(paired)} | {delta} | {len(drift)} | "
                      f"{fmean(drift):.3g} | {max(drift):.3g} |")

    with (out / "search.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(results)
    transfer = transfer_table(out, results, complete_scores if not skipped else {}, start)
    lines = ["# 原六轮搜索在重训网格中的表现", "",
             "仅用开发集 BPB，越低越好。沿用原种子，按原搜索最后一次保留的配置计分，"
             "从未改善则用共享基线（第 0 轮）。重训分数不参与重新选型。", ""]
    if skipped:
        lines += ["本次未计入的种子", "", *["- " + reason for reason in skipped], ""]
    if results:
        lines += ["## 原搜索结果", "",
                  "差距为重训 BPB 减去同种子网格最低值。名次为严格更优的配置数加一。"
                  "覆盖只计原搜索评分成功的不同配置，含基线。", "",
                  "| 种子 | 组别 | 原胜出轮 | 词表 × 上下文 | 原 BPB | 重训 BPB | 差距 | 名次 | 覆盖 |",
                  "|---|---|---:|---|---:|---:|---:|---:|---:|"]
        for seed, arm, n, v, c, score, rerun, _, gap, rank, count, size, *_ in results:
            lines.append(f"| {seed} | {arm} | {n} | {v} × {c} | {score:.7f} | {rerun:.7f} | "
                         f"{gap:.7f} | {rank} | {count}/{size} |")
        lines += transfer
        lines += ["", "## 随机搜索的反事实参照", "",
                  "在同一张重训分数表上，从基线开始，每轮在当前最佳配置只改一个字段的所有未试配置中等概率抽取，"
                  "严格改善才更新，最多 6 轮。穷举各路径并按概率加权，命中包括并列最低分。"
                  "这项计算没有调用提案模型，也没有增加训练种子。", "",
                  "| 种子 | 网格最低 BPB | 随机期望 BPB | 命中最低分概率 |", "|---|---:|---:|---:|",
                  *references, "", "## 相同配置的复现差异", "",
                  "两组重叠只比较同种子、同配置且均评分成功的提案，不含共享基线。"
                  "重训对照逐次匹配原成功记录，基线只计一次。各差值均为 BPB 绝对差，配对数不代表独立样本数。", "",
                  "| 种子 | 合计覆盖 | 两组重叠 | 两组最大差 | 重训配对数 | 重训平均差 | 重训最大差 |",
                  "|---|---:|---:|---:|---:|---:|---:|", *checks, "", "[下载逐组数据](search.csv)"]
    path = out / "search.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
