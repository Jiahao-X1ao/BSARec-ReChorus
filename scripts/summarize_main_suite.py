# -*- coding: utf-8 -*-
"""Summarize the main experiment suite (18 runs: 3 models x 2 datasets x 3 seeds).

Scans runs/main/*/result.json (only status == "completed"), aggregates test and
validation metrics per (dataset, model), and writes:
  reports/main_suite_summary_v1/阶段报告.md
  reports/main_suite_summary_v1/summary.json

Re-runnable: intended to be re-invoked after each automation round so the stage
report always reflects the latest completed runs. Partial snapshots are clearly
marked. No GPU usage; safe to run alongside the training suite.

Usage:
  ./.venv/Scripts/python.exe scripts/summarize_main_suite.py
"""

import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs" / "main"
OUT_DIR = ROOT / "reports" / "main_suite_summary_v1"

PLAN_RUNS_TOTAL = 18
METRICS = ["HR@5", "NDCG@5", "HR@10", "NDCG@10", "HR@20", "NDCG@20"]
MODEL_ORDER = ["BSARec", "SASRecCE", "GRU4RecCE"]
MODEL_LABELS = {
    "BSARec": "BSARec",
    "SASRecCE": "SASRec-CE",
    "GRU4RecCE": "GRU4Rec-CE",
}
DATASET_ORDER = ["Grocery_and_Gourmet_Food", "MovieLens_1M"]
DATASET_LABELS = {
    "Grocery_and_Gourmet_Food": "Grocery（课程切分）",
    "MovieLens_1M": "MovieLens_1M",
}


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def mean_std(vals):
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], None
    return mean(vals), pstdev(vals)


def load_completed():
    rows = []
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir():
            continue
        rj = d / "result.json"
        if not rj.exists():
            continue
        try:
            data = json.loads(rj.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"[warn] failed to parse {rj}: {e}", file=sys.stderr)
            continue
        if data.get("status") != "completed":
            continue
        if data.get("kind") != "formal":
            continue
        rows.append(data)
    return rows


def protocol_note(protocol: str) -> str:
    if protocol and protocol.startswith("course-ce-v1"):
        return "course-ce-v1（课程统一 CE 协议：全物品候选、前缀历史、保留重复目标、并列按物品ID稳定排序、交互均值）"
    return protocol or "未记录"


def main() -> int:
    rows = load_completed()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()

    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset"], r["model"])].append(r)

    n_done = len(rows)
    complete = n_done >= PLAN_RUNS_TOTAL

    lines = []
    lines.append("# 主实验 18 组矩阵 · 阶段汇总报告")
    lines.append("")
    lines.append(
        f"- 生成时间：{now.strftime('%Y-%m-%d %H:%M:%S')}（由 `scripts/summarize_main_suite.py` 自动汇总，可重复生成）"
    )
    lines.append(
        f"- 进度：**{n_done} / {PLAN_RUNS_TOTAL}** 个 run 已完成"
        + ("" if complete else "（**部分快照**，矩阵未跑完，下表数值仅反映已完成种子，勿据此下模型优劣结论）")
    )
    lines.append(
        "- 实验设计：3 模型（BSARec / SASRec-CE / GRU4Rec-CE）× 2 数据集（Grocery 课程切分、MovieLens_1M）× 3 种子（2024/2025/2026），统一超参（d=64、L=2、H=2、batch=256、lr=1e-3、dropout=0.5、history=50、全物品 CE、最多 200 轮、验证 NDCG@10 早停 patience=20）"
    )
    lines.append("")
    lines.append("## 口径与阅读须知（必须随表转引）")
    lines.append("")
    lines.append("1. **只在同一数据集内比较模型**。两个数据集的切分协议不同（Grocery 为课程统一 CE 留一法切分；MovieLens_1M 为框架官方预处理流程：评分≥4 视为正反馈、5-core、按总时间跨度 80%/90% 切点划分，详见 `实验实施计划.md` §4），评估用户集与候选口径不同，**跨数据集数值不可直接比较**。")
    lines.append("2. **训练目标统一为全物品交叉熵（CE）**：ReChorus 框架对 SASRec/GRU4Rec 默认使用 BPR 类损失，本主实验将其统一改为全物品 CE，以消除训练目标混杂。因此 SASRec-CE / GRU4Rec-CE **不是框架原生默认配置**，报告引用时必须标注此调整。")
    lines.append("3. **选型与早停只看验证集 NDCG@10**，测试集指标仅在训练完全结束后读取一次；本表不参与任何超参或种子选择（审查原则：不读 test 做选型、不挑种子）。")
    lines.append("4. 三种子均值给出标准差（n=3，按总体标准差计算）仅为刻画三次运行的离散度，**样本量 3 不做显著性检验、不称显著**。")
    lines.append("")
    lines.append("## 分 run 明细（测试集指标）")
    lines.append("")

    for ds in DATASET_ORDER:
        ds_rows = [r for r in rows if r["dataset"] == ds]
        if not ds_rows:
            continue
        lines.append(f"### {DATASET_LABELS[ds]}（{ds}）")
        lines.append("")
        lines.append(f"评估协议：{protocol_note(ds_rows[0].get('protocol', ''))}；切分 train/dev/test = {ds_rows[0].get('split_sizes', {}).get('train', '?')}/{ds_rows[0].get('split_sizes', {}).get('dev', '?')}/{ds_rows[0].get('split_sizes', {}).get('test', '?')}")
        lines.append("")
        header = "| 模型 | 种子 | best epoch | 训练轮数 | NDCG@5 | HR@5 | NDCG@10 | HR@10 | NDCG@20 | HR@20 | 参数量 | 训练耗时(s) |"
        sep = "|---|---|---|---|---|---|---|---|---|---|---|---|"
        lines.append(header)
        lines.append(sep)
        for model in MODEL_ORDER:
            for r in sorted(
                [x for x in ds_rows if x["model"] == model],
                key=lambda x: x["seed"],
            ):
                t = r["test"]
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:,} | {:.0f} |".format(
                        MODEL_LABELS[r["model"]],
                        r["seed"],
                        r.get("best_epoch", "?"),
                        r.get("epochs_ran", "?"),
                        fmt(t["NDCG@5"]),
                        fmt(t["HR@5"]),
                        fmt(t["NDCG@10"]),
                        fmt(t["HR@10"]),
                        fmt(t["NDCG@20"]),
                        fmt(t["HR@20"]),
                        r.get("parameter_count", 0),
                        r.get("training_seconds", 0.0),
                    )
                )
        lines.append("")

    lines.append("## 汇总表（测试集，种子均值 ± 标准差（n=3，总体）；n=3 或部分种子）")
    lines.append("")
    lines.append("注：按数据集分块呈现，**不同数据集行之间不可比较**。")
    lines.append("")
    for ds in DATASET_ORDER:
        ds_groups = {m: groups[(ds, m)] for m in MODEL_ORDER if groups.get((ds, m))}
        if not ds_groups:
            continue
        lines.append(f"### {DATASET_LABELS[ds]}")
        lines.append("")
        lines.append("| 模型 | 种子数 | NDCG@10 | HR@10 | NDCG@5 | HR@5 | NDCG@20 | HR@20 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for model in MODEL_ORDER:
            rs = groups.get((ds, model), [])
            if not rs:
                continue
            cells = [MODEL_LABELS[model], str(len(rs))]
            for met in ["NDCG@10", "HR@10", "NDCG@5", "HR@5", "NDCG@20", "HR@20"]:
                vals = [r["test"][met] for r in rs]
                m, s = mean_std(vals)
                if s is None or not math.isfinite(s):
                    cells.append(fmt(m))
                else:
                    cells.append(f"{fmt(m)} ± {fmt(s)}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## 验证集参考（选型口径，仅供交叉核对早停行为）")
    lines.append("")
    for ds in DATASET_ORDER:
        ds_rows = [r for r in rows if r["dataset"] == ds]
        if not ds_rows:
            continue
        lines.append(f"### {DATASET_LABELS[ds]}")
        lines.append("")
        lines.append("| 模型 | 种子 | best epoch | 验证 NDCG@10 | 验证 HR@10 |")
        lines.append("|---|---|---|---|---|")
        for model in MODEL_ORDER:
            for r in sorted(
                [x for x in ds_rows if x["model"] == model],
                key=lambda x: x["seed"],
            ):
                v = r["best_validation"]
                lines.append(
                    f"| {MODEL_LABELS[r['model']]} | {r['seed']} | {r.get('best_epoch','?')} | {fmt(v['NDCG@10'])} | {fmt(v['HR@10'])} |"
                )
        lines.append("")

    lines.append("## 覆盖情况")
    lines.append("")
    lines.append("| 数据集 × 模型 | 已完成种子 |")
    lines.append("|---|---|")
    for ds in DATASET_ORDER:
        for model in MODEL_ORDER:
            rs = groups.get((ds, model), [])
            seeds = "/".join(str(r["seed"]) for r in sorted(rs, key=lambda x: x["seed"]))
            lines.append(f"| {DATASET_LABELS[ds]} × {MODEL_LABELS[model]} | {seeds if seeds else '—'} |")
    lines.append("")
    if not complete:
        lines.append(
            "矩阵尚未跑完；本报告为部分快照，最终版将在 18/18 全部完成后重新生成本文件。"
        )
    else:
        lines.append("18/18 全部完成，本报告为最终汇总版。")

    md_path = OUT_DIR / "阶段报告.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # machine-readable summary
    summary = {
        "generated_at": now.isoformat(timespec="seconds"),
        "completed_runs": n_done,
        "total_runs": PLAN_RUNS_TOTAL,
        "complete": complete,
        "groups": {
            f"{ds}|{m}": {
                "seeds": [r["seed"] for r in rs],
                "test": {
                    met: mean([r["test"][met] for r in rs]) for met in METRICS
                },
                "test_std": {
                    met: (pstdev([r["test"][met] for r in rs]) if len(rs) > 1 else None)
                    for met in METRICS
                },
                "parameter_count": rs[0].get("parameter_count"),
                "mean_training_seconds": mean(
                    [r.get("training_seconds", 0.0) for r in rs]
                ),
            }
            for (ds, m), rs in groups.items()
        },
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[ok] {n_done}/{PLAN_RUNS_TOTAL} completed; wrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
