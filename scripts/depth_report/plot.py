"""Render all five public graphs from the CSVs. Requires Matplotlib and a CJK font."""

import argparse
from pathlib import Path
from statistics import mean

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

from verify import TABLES, read

out = TABLES.parent / "figures"


def set_font(path):
    if path:
        fm.fontManager.addfont(str(path))
        font = fm.FontProperties(fname=str(path)).get_name()
    else:
        available = {item.name for item in fm.fontManager.ttflist}
        font = next(
            (
                name
                for name in (
                    "Microsoft YaHei",
                    "Noto Sans CJK SC",
                    "PingFang SC",
                    "Source Han Sans SC",
                    "SimHei",
                )
                if name in available
            ),
            None,
        )
    if not font:
        raise SystemExit("Pass --font /path/to/a/CJK-font.ttf")
    mpl.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 11})


ink = "#122D3B"
muted = "#456273"
grid = "#DCE7EB"
blue = "#2B6697"
green = "#097560"
orange = "#B75828"


def header(fig, title, sub):
    fig.text(0.052, 0.925, title, weight="bold", fontsize=23, color=ink)
    fig.text(0.052, 0.87, sub, fontsize=12, color=muted)
    for y in (0.826, 0.094):
        fig.add_artist(Line2D([0.052, 0.95], [y, y], transform=fig.transFigure, color=grid, lw=1.4))


def strip(a):
    for spine in a.spines.values():
        spine.set_visible(False)
    a.tick_params(axis="both", length=0, pad=8, colors=muted)
    a.set_axisbelow(True)


def save(fig, name):
    fig.savefig(out / (name + ".png"), dpi=155, facecolor="white")
    plt.close(fig)


def components():
    rows = read(TABLES / "depth_plus", "architectures")
    bycase = {r["case"]: r for r in rows}
    order = ["AMV", "AMV-pairs", "MV", "AM", "AV", "M", "V", "A", "none"]
    rows = [bycase[k] for k in order]
    assert len(rows) == 9
    fig = plt.figure(figsize=(15, 8.3))
    header(
        fig,
        "执行八层时，哪些参数值得共享？",
        "ClimbMix    /    730 步    /    每组 3 个种子    /    27 次独立训练    /    int8 压缩回读后的开发 BPB，越低越好",
    )
    ax = fig.add_axes([0.338, 0.19, 0.364, 0.56])
    strip(ax)
    ax.grid(color=grid, axis="x")
    ax.set_yticks([])
    ax.set_ylim(8.5, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.tick_params(axis="x", labelsize=10)
    xs = [0.053, 0.161, 0.21, 0.258, 0.302, 0.735, 0.826, 0.913]
    for j, t in enumerate(["配置", "A", "M", "V", "参数 M", "均值", "大小 MB", "训练秒数"]):
        fig.text(
            xs[j], 0.778, t, ha="left" if j == 0 else "center", fontsize=11.5, color=ink, weight="bold"
        )
    for i, r in enumerate(rows):
        key = r["case"]
        y = 0.75 - (i + 0.5) * 0.56 / 9
        color = green if float(r["mean_bpb"]) == min(float(q["mean_bpb"]) for q in rows) else ink
        fig.text(xs[0], y, key, fontsize=12, color=color, weight="bold", va="center")
        for j, letter in enumerate("AMV"):
            on = letter in key
            fig.add_artist(
                Line2D(
                    [xs[1 + j]],
                    [y],
                    transform=fig.transFigure,
                    marker="o",
                    ms=8,
                    color=green if on else "#C7D6DB",
                    mfc=green if on else "white",
                    mew=1.5,
                )
            )
        for j, t in zip(
            [4, 5, 6, 7],
            [
                f"{int(r['parameters']) / 1e6:.2f}",
                f"{float(r['mean_bpb']):.6f}",
                f"{float(r['mean_bytes']) / 1e6:.2f}",
                f"{float(r['mean_seconds']):.1f}",
            ],
        ):
            fig.text(
                xs[j],
                y,
                t,
                fontsize=11,
                ha="center",
                va="center",
                color=color,
                weight="bold" if j == 5 else "normal",
            )
        vals = [float(r[f"seed{s}"]) for s in (42, 43, 44)]
        ax.plot([min(vals), max(vals)], [i, i], lw=2.0, color="#B9CED6")
        for j, (v, c) in enumerate(zip(vals, [blue, orange, green])):
            ax.scatter(
                [v],
                [i + (j - 1) * 0.113],
                s=36,
                color=c,
                zorder=3,
                label=f"Seed {42 + j}" if i == 0 else None,
            )
        ax.scatter(
            [float(r["mean_bpb"])],
            [i],
            s=50,
            marker="D",
            color=ink,
            edgecolor="white",
            lw=0.8,
            zorder=4,
            label="均值" if i == 0 else None,
        )
        if i in [1, 2, 4, 6, 7]:
            line = 0.75 - (i + 1) * 0.56 / 9
            fig.add_artist(
                Line2D([0.052, 0.95], [line, line], transform=fig.transFigure, color=grid, lw=0.75)
            )
    ax.legend(
        ncol=4,
        fontsize=10,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.006),
        frameon=False,
        handletextpad=0.22,
        columnspacing=1.1,
    )
    fig.text(
        0.052,
        0.119,
        "实心圆表示共享。A 为注意力，M 为 MLP，V 为 value embedding。AMV-pairs 按相邻两层循环，其余共享组按整组循环。",
        color=muted,
        fontsize=10.5,
    )
    fig.text(
        0.052,
        0.044,
        "每一行的三个点对应相同的训练种子。总大小包含压缩模型、分词器和计入的源码。训练时间不含评估和提案。",
        fontsize=10.5,
        color=muted,
    )
    save(fig, "plus-ablation")


def search(track):
    rows = read(TABLES / track, "trajectory")
    pairs = read(TABLES / track, "search_pairs")
    assert len(rows) == 42 and len(pairs) == 3
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(15, 7.8), facecolor="white")
    fig.subplots_adjust(left=0.087, right=0.951, top=0.69, bottom=0.292, wspace=0.17)
    plus = track == "depth_plus"
    title = "六维搜索空间中的逐轮最佳分数" if plus else "深度与循环次数的逐轮最佳分数"
    baseline = "4×2" if plus else "6×1"
    header(
        fig,
        title,
        f"每个种子共享一份 {baseline} 基线。第 2 轮提出规则，第 4 轮决定是否保留。各候选独立训练 730 步。",
    )
    for ax, p in zip(axes, pairs):
        seed = p["seed"]
        strip(ax)
        ax.set_title("Seed " + seed, loc="left", pad=17, fontsize=14, color=ink, weight="bold")
        ax.set_xticks(range(7))
        ax.set_xlim(-0.15, 6.15)
        ax.grid(axis="y", color=grid)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        for n in [2, 4]:
            ax.axvline(n, ls=":", color="#91A8B4", lw=1.5)
        for j, arm in enumerate(["fixed", "adaptive"]):
            data = [r for r in rows if r["seed"] == seed and r["arm"] == arm]
            vals = [float(r["best_bpb"]) for r in data]
            ax.plot(
                range(7),
                vals,
                color=[blue, orange][j],
                ls=["-", "--"][j],
                marker=["o", "D"][j],
                lw=[2.5, 2][j],
                ms=[8, 4.8][j],
                mfc=["white", orange][j],
                mew=1.4,
                label=["固定策略", "自适应策略"][j],
            )
        ax.margins(y=0.12)
        delta = float(p["fixed_minus_adaptive"])
        ax.text(
            0,
            -0.235,
            f"固定 − 自适应    {delta:+.6f}",
            transform=ax.transAxes,
            fontsize=12,
            weight="bold",
            color=ink,
        )
        for j, k in enumerate(["fixed_config", "adaptive_config"]):
            ax.text(
                0,
                -0.345 - j * 0.09,
                ("固定组    " if j == 0 else "自适应    ") + p[k].replace("x", "×"),
                transform=ax.transAxes,
                color=[blue, orange][j],
                fontsize=11,
            )
    axes[0].set_ylabel("开发 BPB，越低越好", color=muted, labelpad=11)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.96, 0.955),
        frameon=False,
        fontsize=12,
        ncol=2,
    )
    footnote = "横轴为提案轮次。配置按基础层数 × 循环次数标记。"
    if plus:
        footnote += "后缀 A、M、V 分别表示共享注意力、MLP、value embedding。"
    else:
        footnote += "整组循环时，复用每个 Transformer 块和对应的 value embedding。"
    fig.text(0.052, 0.041, footnote, fontsize=10.5, color=muted)
    save(fig, "plus-search" if plus else "depth-search")


def sharing():
    groups = read(TABLES / "depth", "architectures")
    g = {row["case"]: row for row in groups}
    ink = "#152F3B"
    muted = "#456574"
    grid = "#E1EBED"
    colors = ["#0C676B", "#2E7087", "#514984", "#AA593B", "#687648", "#874456", "#415975", "#6E5442"]
    fig = plt.figure(figsize=(14, 7.8), facecolor="white")
    ft = fig.text
    ft(
        0.055,
        0.93,
        "循环复用如何改变参数量、训练耗时和开发集表现",
        fontsize=23,
        weight="bold",
        color=ink,
    )
    ft(
        0.055,
        0.872,
        "U × R 表示独立层数 × 循环次数。每种架构从头训练 730 步，按种子 42、43、44 取均值。",
        size=12,
        color=muted,
    )
    for y in [0.833, 0.095]:
        fig.add_artist(Line2D([0.055, 0.95], [y, y], transform=fig.transFigure, color=grid, lw=1.5))
    ft(0.055, 0.765, "01    哪些层复用了权重？", fontsize=15, color=ink, weight="bold")
    ft(0.55, 0.765, "02    存储、质量与训练时间", fontsize=15, color=ink, weight="bold")
    ft(0.055, 0.699, "相同字母代表一次前向中重复调用同一块参数", fontsize=11, color=muted)
    for i, (cfg, seq) in enumerate(
        [("4x1", "ABCD"), ("4x2", "ABCDABCD"), ("8x1", "ABCDEFGH"), ("4x3", "ABCDABCDABCD")]
    ):
        y = 0.607 - i * 0.129
        row = g[cfg]
        ft(0.055, y, cfg.replace("x", " × "), weight="bold", size=13, va="center", color=ink)
        for j, c in enumerate(seq):
            x = 0.13 + j * 0.0305 + (j // 4) * 0.006
            box = FancyBboxPatch(
                (x, y - 0.024),
                0.025,
                0.048,
                boxstyle="round,pad=.0005,rounding_size=.004",
                transform=fig.transFigure,
                facecolor=colors[ord(c) - 65],
                lw=0,
            )
            fig.add_artist(box)
            ft(x + 0.0125, y, c, size=11.5, weight="bold", color="white", va="center", ha="center")
        ft(
            0.13,
            y - 0.066,
            f"执行 {len(seq)} 层    /    {int(row['parameters']):,} 个参数",
            color=muted,
            size=10.5,
        )
    ax = fig.add_axes([0.60, 0.227, 0.338, 0.438])
    ax.set_title("平均开发 BPB，越低越好", loc="left", pad=13, fontsize=11, color=muted)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8, colors=muted)
    ax.set_axisbelow(True)
    ax.grid(color=grid, axis="both")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("计入总大小（十进制 MB）", color=muted, labelpad=10)
    for key, color in zip(["4x1", "4x2", "4x3", "8x1"], [muted, colors[0], colors[1], colors[3]]):
        row = g[key]
        x = float(row["mean_bytes"]) / 1e6
        y = float(row["mean_bpb"])
        ax.scatter(x, y, s=110, marker="o", color=color, zorder=5)
        txt = key.replace("x", " × ") + f"    {y:.5f}\n{float(row['mean_seconds']):.1f} 秒"
        ax.annotate(
            txt,
            (x, y),
            xytext=((-12 if key == "8x1" else 12), 0),
            textcoords="offset points",
            ha="right" if key == "8x1" else "left",
            va="center",
            color=color,
            fontsize=10.5,
        )
    ax.margins(x=0.10, y=0.19)
    ft(
        0.055,
        0.046,
        "整组 Transformer 块及对应的 value embedding 共享，各执行位置的残差标量独立。总大小包含压缩模型、分词器和计入的源码。",
        fontsize=10.4,
        color=muted,
    )
    save(fig, "depth-sharing")


def depth_ablation():
    groups = read(TABLES / "depth", "architectures")
    records = read(TABLES / "depth", "development_runs")
    cols = ["#4180B2", "#197865", "#BB6B42"]
    ink = "#152F3B"
    muted = "#456574"
    grid = "#E1EBED"
    g = {row["case"]: row for row in groups}
    index = {
        (row["config"], int(row["seed"])): float(row["dev_bpb"])
        for row in records
        if row["experiment"] == "ablation"
    }
    fig = plt.figure(figsize=(14, 7.8), facecolor="white")
    fig.text(0.055, 0.93, "固定训练量下的深度循环与参数共享", fontsize=23, weight="bold", color=ink)
    fig.text(
        0.055,
        0.872,
        "ClimbMix    /    单张 H200    /    每个模型 730 步 · 23,920,640 个目标 token    /    int8 压缩回读后评估",
        size=12,
        color=muted,
    )
    fig.add_artist(Line2D([0.055, 0.95], [0.833, 0.833], transform=fig.transFigure, color=grid, lw=1.6))
    ax = fig.add_axes([0.072, 0.242, 0.368, 0.466])
    bx = fig.add_axes([0.553, 0.242, 0.388, 0.466])
    fig.text(0.055, 0.765, "01    独立层数固定为 4，增加循环次数", fontsize=15, color=ink, weight="bold")
    fig.text(
        0.54, 0.765, "02    同样执行 8 层，共享与独立权重的差异", fontsize=15, color=ink, weight="bold"
    )
    for a in ax, bx:
        for side in a.spines.values():
            side.set_visible(False)
        a.set_axisbelow(True)
        a.tick_params(axis="both", length=0, pad=9, colors=muted)
        a.grid(axis="y", color=grid)
    ax.set_xticks([1, 2, 3], ["4 × 1", "4 × 2", "4 × 3"])
    ax.set_xlim(0.89, 3.11)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_title("开发 BPB，越低越好", loc="left", pad=11, fontsize=11, color=muted)
    for i, seed in enumerate([42, 43, 44]):
        vals = [index[f"4x{r}", seed] for r in (1, 2, 3)]
        ax.plot([1, 2, 3], vals, "o-", color=cols[i], ms=7, lw=1.7, label=f"Seed {seed}", alpha=0.83)
    ys = [float(g[f"4x{r}"]["mean_bpb"]) for r in (1, 2, 3)]
    ax.plot([1, 2, 3], ys, "D--", color=ink, ms=6, lw=2, label="均值")
    ax.margins(y=0.13)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=4,
        frameon=False,
        fontsize=10,
        columnspacing=1.15,
        handlelength=1.7,
    )
    bx.set_title(
        "开发 BPB 差值（8 × 1 减 4 × 2），正值有利于共享", loc="left", pad=11, fontsize=11, color=muted
    )
    diff = [index["8x1", s] - index["4x2", s] for s in (42, 43, 44)]
    bars = diff + [mean(diff)]
    bx.bar(range(4), bars, color=cols + [ink], width=0.56)
    bx.axhline(0, color=muted, lw=1)
    bx.set_xticks(range(4), ["Seed 42", "Seed 43", "Seed 44", "均值"])
    bx.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    bx.yaxis.set_major_locator(MaxNLocator(nbins=5))
    span = max(max(bars), 0) - min(min(bars), 0)
    bx.set_ylim(min(min(bars), 0) - 0.18 * span, max(max(bars), 0) + 0.2 * span)
    for j, v in enumerate(bars):
        bx.text(
            j,
            v + (0.035 if v >= 0 else -0.035) * span,
            f"{v:+.5f}",
            ha="center",
            va="bottom" if v >= 0 else "top",
            color=ink,
            size=11,
        )
    sizes = {
        (r["seed"], r["config"]): int(r["artifact_bytes"])
        for r in records
        if r["experiment"] == "ablation"
    }
    byte_saving = mean(1 - sizes[s, "4x2"] / sizes[s, "8x1"] for s in ("42", "43", "44"))
    param_saving = 1 - int(g["4x2"]["parameters"]) / int(g["8x1"]["parameters"])
    fig.text(
        0.54,
        0.143,
        f"与 8 × 1 相比，4 × 2 少 {param_saving:.2%} 参数，平均节省 {byte_saving:.2%} 存储空间。",
        size=11,
        color=ink,
    )
    fig.add_artist(Line2D([0.055, 0.95], [0.095, 0.095], transform=fig.transFigure, color=grid, lw=1.4))
    fig.text(
        0.055,
        0.046,
        "独立架构消融  ·  3 个训练种子，共 12 次训练  ·  仅开发集  ·  U × R 表示独立层数 × 循环次数",
        fontsize=10.5,
        color=muted,
    )
    save(fig, "depth-ablation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, help="Path to a CJK font file")
    set_font(parser.parse_args().font)
    out.mkdir(parents=True, exist_ok=True)
    sharing()
    depth_ablation()
    components()
    search("depth")
    search("depth_plus")
