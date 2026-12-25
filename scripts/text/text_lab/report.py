"""Summarize native records without loading datasets or running evaluation."""

import argparse
import contextlib
import csv
import html
import io
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab.protocol import PROFILES, ROUNDS, SEEDS, identity, read
from research import ARMS, records_for
import team_report


FIELDS = (
    "profile seed arm round status kept parent_round changed_field parent_vocab_size parent_context "
    "vocab_size context parameter_delta artifact_bytes_delta "
    "val_bpb parent_minus_trial_bpb best_bpb best_round steps tokens training_seconds "
    "tokens_per_second elapsed_seconds agent_seconds peak_vram_mib parameters model_bytes "
    "code_bytes artifact_bytes policy if_kept if_rejected next_policy decision "
    "prediction hypothesis reason"
).split()
STATUS = {"ok": "未改善", "failed": "失败", "invalid": "无效", "oversize": "超限"}
DECISIONS = {"try": "试用", "promote": "保留", "rollback": "回退", "no_rule": "无规则"}


def plain(value):
    """Keep free-form agent responses inside one Markdown table cell."""
    text = html.escape(" ".join(str(value).split()))
    for char in "\\|[]\x60*_":
        text = text.replace(char, "\\" + char)
    return text


def csv_value(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def trajectory(spec, base, arm, trials):
    """Add a single arm's running winner and parent-relative changes."""
    best = base
    rows = []
    budget = spec["fixed"]
    for trial in [base, *trials]:
        n = trial["round"]
        if n > ROUNDS or (n and trial["parent_round"] != best["round"]):
            raise ValueError(f"Unexpected parent or round in seed {spec['seed']} {arm} round {n}")
        status = trial["status"]
        if status in ("ok", "oversize"):
            if (trial["steps"] != budget["steps"] or
                    trial["tokens"] != budget["steps"] * budget["batch_tokens"]):
                raise ValueError(f"Training budget mismatch in seed {spec['seed']} {arm} round {n}")
        gain = None
        if status == "ok":
            if not math.isfinite(trial["val_bpb"]) or trial["val_bpb"] <= 0:
                raise ValueError("Invalid development BPB")
            if n:
                gain = best["val_bpb"] - trial["val_bpb"]
        if n and trial["kept"] != (gain is not None and gain > 0):
            raise ValueError("Trial retention inconsistent with development BPB")
        if trial.get("kept"):
            best = trial
        proposal = trial.get("proposal", {})
        policy = trial.get("next_policy", {})
        seconds = trial.get("training_seconds")
        row = {key: trial.get(key) for key in FIELDS}
        row.update(profile=spec["profile"], seed=spec["seed"], arm=arm if n else "baseline",
                   best_bpb=best["val_bpb"], best_round=best["round"], parent_minus_trial_bpb=gain,
                   tokens_per_second=trial["tokens"] / seconds if seconds else None,
                   policy=trial.get("policy", {}).get("route"), next_policy=policy.get("route"),
                   decision=policy.get("decision") if policy.get("since") == n else None,
                   changed_field=next(iter(proposal.get("change", {})), None),
                   prediction=proposal.get("prediction"), hypothesis=proposal.get("hypothesis"))
        for key in ("vocab_size", "context"):
            row[key] = trial.get("config", {}).get(key)
        if n and trial.get("config"):
            parent = rows[row["parent_round"]]
            for key in ("vocab_size", "context"):
                row["parent_" + key] = parent[key]
            if [k for k in ("vocab_size", "context") if parent[k] != row[k]] != [row["changed_field"]]:
                raise ValueError("Text trial must change exactly the proposed field")
            for field, delta in (("parameters", "parameter_delta"), ("artifact_bytes", "artifact_bytes_delta")):
                if row.get(field) is not None and parent.get(field) is not None:
                    row[delta] = row[field] - parent[field]
        row.update(proposal.get("rule", {}))
        rows.append(row)
    return rows


def chart(seed, arms):
    """Use distinct markers and dashes when both arms take identical paths."""
    points = [r["best_bpb"] for rows in arms.values() for r in rows]
    low, high = min(points), max(points)
    pad = max((high - low) * 0.13, 0.00001 if low != high else high * 0.005)
    low -= pad
    high += pad
    digits = min(9, max(4, 2 - math.floor(math.log10(high - low))))

    def x(i):
        return 118 + 107 * i

    def y(bpb):
        return 315 - 216 * (bpb - low) / (high - low)

    colors = {"fixed": "#174b8a", "adaptive": "#ae460e"}
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 828 388" width="828" height="388">',
           '<rect width="828" height="388" fill="#fff"/>',
           '<g font-family="Arial, Microsoft YaHei, sans-serif" font-size="14" fill="#203046">',
           f'<text x="30" y="36" font-size="19" font-weight="bold">种子 {seed} · 截至当轮最佳开发集 BPB ↓</text>',
           '<text x="30" y="63" fill="#52627a">第 2 轮预写规则，第 4 轮后决定是否沿用。红色 × 表示无效、失败或超限。</text>']
    for i in range(5):
        tick = low + (high - low) * i / 4
        cy = y(tick)
        svg += [f'<path d="M118 {cy} H760" stroke="#dce3eb"/>',
                f'<text text-anchor="end" x="105" y="{cy + 5:.1f}">{tick:.{digits}f}</text>']
    for i, label in enumerate(["基线", "1", "2 · 预写", "3", "4 · 决策", "5", "6"]):
        if i in (2, 4):
            svg.append(f'<path d="M{x(i)} 85 V315" stroke="#939eac" stroke-dasharray="3 4"/>')
        svg.append(f'<text x="{x(i)}" y="344" text-anchor="middle">{label}</text>')
    svg.append('<text x="439" y="374" text-anchor="middle">提案轮次</text>')
    for arm, sx in [("adaptive", 638), ("fixed", 508)]:
        rows = arms[arm]
        color = colors[arm]
        line = " ".join(f'{x(r["round"])},{y(r["best_bpb"]):.2f}' for r in rows)
        dash = ' stroke-dasharray="7 5"' if arm == "fixed" else ""
        svg += [f'<g fill="none" stroke="{color}" stroke-width="2.8"{dash}>',
                f'<polyline points="{line}"/><path d="M{sx} 30 h32"/></g>',
                f'<text x="{sx + 42}" y="35" fill="{color}">{arm}</text>']
        for r in rows:
            cx, cy = x(r["round"]), y(r["best_bpb"])
            if arm == "fixed":
                svg.append(f'<rect x="{cx-3}" y="{cy-3}" width="6" height="6" fill="{color}"/>')
            else:
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="6" fill="white" stroke="{color}" stroke-width="2"/>')
            if r["status"] != "ok":
                cy += 14 if arm == "fixed" else -14
                svg.append(f'<path d="M{cx-4} {cy-4} l8 8 m0 -8 l-8 8" stroke="#b42335" stroke-width="2"/>')
    return "\n".join(svg + ["</g></svg>", ""])


def describe(spec, arms):
    seed = spec["seed"]
    budget = spec["fixed"]
    mode = "smoke（仅 CPU 联调）" if spec["profile"] == "smoke" else "team"
    base = arms["fixed"][0]
    lines = [f"## 种子 {seed}", "",
             f"{mode} · {plain(spec['agent'])} · {plain(spec['model'])}。"
             f"每次完整训练 {budget['steps']} 步 × {budget['batch_tokens']:,} = "
             f"{budget['steps'] * budget['batch_tokens']:,} 个目标 token，"
             f"评估窗口为 {budget['eval_context']}。", "",
             f"![种子 {seed} 的开发集曲线](seed-{seed}.svg)", "",
             "| 组别 | 提案进度 | 最佳轮 | 词表 | 训练上下文 | 最佳 BPB | 无效或失败 | 训练秒 | 提案秒 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rows in [("共享基线", [base]), *arms.items()]:
        trials = rows[1:] if name in ARMS else rows
        count = f"{len(trials)}/{ROUNDS}" if name in ARMS else "—"
        best = rows[rows[-1]["best_round"]]
        failures = sum(r["status"] != "ok" for r in trials)
        training = sum(r["training_seconds"] or 0 for r in trials)
        agent = sum(r["agent_seconds"] or 0 for r in trials)
        lines.append(f"| {name} | {count} | {best['round']} | {best['vocab_size']} | {best['context']} "
                     f"| {best['val_bpb']:.6f} | {failures} | {training:.1f} | {agent:.1f} |")
    if all(len(rows) == ROUNDS + 1 for rows in arms.values()):
        diff = arms["fixed"][-1]["best_bpb"] - arms["adaptive"][-1]["best_bpb"]
        lines += ["", f"开发集差值 **{diff:+.6f}**（fixed − adaptive）。"]
    for arm, rows in arms.items():
        if len(rows) == 1:
            continue
        lines += ["", f"### {arm} 假设与结果", "",
                  "| 轮次 ← 父轮 | 单项变化 | 词表 × 上下文 | 开发 BPB | 父轮 − 本轮 | 结果 | 预测与假设或失败原因 |",
                  "|---|---|---|---:|---:|---|---|"]
        for r in rows[1:]:
            config = f"{r['vocab_size']} × {r['context']}" if r["vocab_size"] else "—"
            bpb = f"{r['val_bpb']:.6f}" if r["val_bpb"] is not None else "—"
            gain = r["parent_minus_trial_bpb"]
            delta = f"{gain:+.6f}" if gain is not None else "—"
            result = "保留" if r["kept"] else STATUS[r["status"]]
            detail = " · ".join(plain(r[k]) for k in ("prediction", "hypothesis", "reason") if r[k])
            key = r["changed_field"]
            label = {"context": "长度", "vocab_size": "词表"}.get(key)
            change = f"{label} {r['parent_'+key]} → {r[key]}" if label else "—"
            lines.append(f"| {r['round']} ← {r['parent_round']} | {change} | {config} | {bpb} | "
                         f"{delta} | {result} | {detail} |")
        if len(rows) > 2 and rows[2]["if_kept"]:
            rule = rows[2]
            lines += ["", f"第 2 轮约定改善后用 {rule['if_kept']}，否则用 {rule['if_rejected']}。"
                      + ("固定组只记录规则。" if arm == "fixed" else "")]
        for r in rows[1:]:
            if r["decision"]:
                lines += ["", f"第 {r['round']} 轮后，{DECISIONS[r['decision']]}，下一轮策略为 {r['next_policy']}。"]
    return lines + [""]


def generate(root):
    if not root.is_dir():
        raise ValueError(f"无此实验目录 {root}")
    out = root / "report"
    out.mkdir(exist_ok=True)
    lines = ["# Text 实验记录", "",
             "曲线越低越好。每轮相对当前最优配置仅改一项，严格改善才保留。失败也占一次机会。"
             "各组开销不含共享基线，按已落盘记录相加，未记时的失败与中断不计，不能直接当作墙钟耗时。", "",
             "[逐轮明细](trials.csv) 中每个种子的基线只列一次。BPB 改善量为父轮减本轮，正值代表改善。"
             "参数量和总字节变化为本轮减父轮。单项变化取自实际配置，模型的假设和预测原样列出。", ""]
    roots, all_rows = [], []
    if (root / "tokenizers.csv").is_file():
        lines += ["[训练语料和开发集分词统计](../tokenizers.csv) · 训练 token 数含文档 BOS。", ""]
    planned = read(root / "plan.json")["seeds"] if (root / "plan.json").is_file() else None
    for seed in planned or SEEDS:
        run = root / f"seed-{seed}"
        if not run.is_dir() and not planned:
            continue
        roots.append(run)
        if not (run / "baseline.json").exists():
            lines += [f"## 种子 {seed}", "", "尚无已完成的基线。", ""]
            continue
        spec, base = read(run / "spec.json"), read(run / "baseline.json")
        if (spec["track"] != "text" or spec["seed"] != seed or spec["rounds"] != ROUNDS
                or spec["fixed"] != PROFILES[spec["profile"]] or base["spec_id"] != identity(spec)
                or base["status"] != "ok" or base["config"] != spec["baseline"] or base["round"] != 0):
            raise ValueError(f"配置与基线不一致 {run}")
        arms = {arm: trajectory(spec, base, arm, records_for(run / arm, base)) for arm in ARMS}
        all_rows.extend(arms["fixed"] + arms["adaptive"][1:])
        (out / f"seed-{seed}.svg").write_text(chart(seed, arms), encoding="utf-8")
        lines += describe(spec, arms)
    if roots and all((r / "confirmation.json").is_file() for r in roots):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            team_report.report(roots)
        (out / "team.md").write_text(buf.getvalue(), encoding="utf-8")
        lines[2:2] = ["[确认集配对结果](team.md) · fixed − adaptive 为正表示自适应组更好。", ""]
    else:
        lines[2:2] = ["当前仅展示开发集记录。确认集复评尚未全部完成。", ""]
    with (out / "trials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: csv_value(v) for k, v in row.items()})
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return out / "README.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="汇总 text 轨迹，不触发训练或确认集复评")
    parser.add_argument("runs_dir", type=Path)
    try:
        print(generate(parser.parse_args().runs_dir))
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
