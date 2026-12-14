"""Render the course-report figures from the archived comparison summaries."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import fontManager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FormatStrFormatter

REPORT = Path(__file__).resolve().parent
EVIDENCE = REPORT.parents[1] / "reference_results"
FUSION = EVIDENCE / "cosine_frequency_blend"
WIDTH = 6.25
INK = "#192b3d"
MUTED = "#52667a"
GRID = "#dbe5e9"
SEEDS = (2024, 2025, 2026)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def apply_style():
    available = {font.name for font in fontManager.ttflist}
    family = next(
        (name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei")
         if name in available),
        None,
    )
    if family is None:
        raise RuntimeError("Install a Chinese font such as Microsoft YaHei or Noto Sans CJK SC.")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family, "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "font.weight": "regular",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.65,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 7.9,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "legend.frameon": False,
    })


def protocol_figure():
    # Time to Split, Fig. 1, redrawn for the course splits and Successive target.
    fig, ax = plt.subplots(figsize=(WIDTH, 1.62))
    fig.subplots_adjust(left=.004, right=.996, bottom=.06, top=.96)
    ax.set(xlim=(0, 100), ylim=(0, 24))
    ax.set_axis_off()
    light, valid, test = "#ffc5c4", "#ffb37f", "#f48447"
    holdout, future, paper = "#dc5b62", "#ffe9e8", "#fdf8f0"

    def rect(x, y, width, height, fill):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor="none"))

    def time_axis(start, end):
        ax.annotate("", (end, 4.2), (start, 4.2),
                    arrowprops={"arrowstyle": "-|>", "color": INK, "lw": .7, "mutation_scale": 7})
        ax.text(end - .55, 3.25, "时间", fontsize=6.8, ha="right", va="top")

    rect(.4, 4.4, 33.0, 16.2, paper)
    rows = (17.9, 15., 12.1, 9.2, 6.3)
    users = (r"$u_1$", r"$u_2$", r"$u_3$", r"$u_4$", r"$u_5$")
    for user, y, start, end in zip(users, rows,
                                   (22, 16, 4, 11, 3.5), (31.2, 26.2, 13.9, 19, 27.8), strict=True):
        ax.text(start - .4, y + .82, user, fontsize=7.5, ha="right", va="center")
        rect(start, y, end - start - 3, 1.64, light)
        rect(end - 3, y, 1.49, 1.64, valid)
        rect(end - 1.5, y, 1.50, 1.64, test)
    time_axis(.6, 33.4)
    ax.text(16.9, .5, "(a) Grocery 用户留一", fontsize=8, ha="center", va="bottom")

    rect(36.9, 4.4, 32.4, 16.2, paper)
    rect(57, 4.4, 12.3, 16.2, "#ffeddf")
    for user, y, start, end in zip(users, rows,
                                   (50, 44.1, 41.4, 45, 40.3), (68, 66.2, 53.8, 56, 64.9), strict=True):
        ax.text(start - .4, y + .82, user, fontsize=7.5, ha="right", va="center")
        rect(start, y, min(end, 54) - start, 1.64, light)
        if end < 54:
            for stripe in np.arange(start - 1.6, end, 2.5):
                x0 = max(start, stripe)
                x1 = min(end, stripe + 1.6)
                ax.plot((x0, x1), (y + x0 - stripe, y + x1 - stripe),
                        color="white", linewidth=.75, solid_capstyle="butt")
        if end > 54:
            rect(54, y, min(end, 57) - 54, 1.64, valid)
        if end > 57:
            rect(57, y, end - 57, 1.64, holdout)
    ax.vlines((54, 57), 4.2, 20.6, color=INK, linestyle="--", lw=.7)
    ax.text(53.6, 21.2, "80%", fontsize=6.9, ha="right")
    ax.text(57.3, 21.2, "90%", fontsize=6.9, ha="left")
    ax.text(45.4, 21.2, "训练与验证", fontsize=6.7, ha="center")
    ax.text(65.4, 21.2, "测试", fontsize=6.7, ha="center")
    time_axis(37.1, 69.3)
    ax.text(52.9, .5, "(b) MovieLens 全局切分", fontsize=8, ha="center", va="bottom")

    ax.plot([66.2, 74], [16.5, 19.2], color=INK, linestyle=(0, (2, 2)), lw=.7)
    ax.plot([66.2, 74], [15, 6.3], color=INK, linestyle=(0, (2, 2)), lw=.7)
    ax.text(78.2, 21.2, "可见历史", fontsize=6.7, ha="center")
    ax.text(89.9, 21.2, "测试窗交互", fontsize=6.7, ha="center")
    rect(74.2, 19.0, 8.0, 1.58, light)
    rect(82.7, 19.0, 13.6, 1.58, holdout)
    ax.hlines(18.1, 74.15, 96.4, color=INK, linewidth=.55)
    for step, y in enumerate((14.6, 11.3, 8.0)):
        for index in range(6):
            fill = light if index < step + 3 else holdout if index == step + 3 else future
            ax.add_patch(FancyBboxPatch((74.2 + 3.7 * index, y), 3.32, 1.97,
                                       boxstyle="round,pad=0,rounding_size=.24",
                                       facecolor=fill, edgecolor="none"))
        ax.text(96.7, y + .985, f"{step+1}", va="center", fontsize=7.0)
    ax.text(86.2, .5, "(c) 测试窗逐条预测", fontsize=8, ha="center", va="bottom")
    return fig


def architecture_figure():
    # Tricolore Fig. 2 supplies the bottom-up composition. The operations below
    # follow BSARec.py, cosine_frequency_blend.py, and cosine_itemcf.py.
    fig, ax = plt.subplots(figsize=(WIDTH, 4.23))
    fig.subplots_adjust(left=.006, right=.994, top=.995, bottom=.015)
    ax.set(xlim=(0, 100), ylim=(0, 68))
    ax.set_axis_off()
    rose, violet, coral = "#875674", "#625479", "#92604d"
    neutral, fine, text_ink = "#696573", "#dedbe1", "#302c36"
    rose_fill, violet_fill, coral_fill = "#f7f1f4", "#f2eff6", "#f8f0eb"

    def box(cx, cy, width, height, face, edge, lw=.68, layer=2):
        ax.add_patch(FancyBboxPatch(
            (cx - width / 2, cy - height / 2), width, height,
            boxstyle="round,pad=0,rounding_size=.65",
            facecolor=face, edgecolor=edge, linewidth=lw, zorder=layer,
        ))

    def label(x, y, text, size=7.5, color=text_ink, weight="normal", align="center"):
        ax.text(x, y, text, fontsize=size, color=color, weight=weight,
                ha=align, va="center", math_fontfamily="stixsans", zorder=5)

    def node(cx, cy, width, height, title, color, face="white", detail=None):
        box(cx, cy, width, height, face, color)
        if detail is None:
            label(cx, cy, title)
        else:
            label(cx, cy + 1.22, title)
            label(cx, cy - 1.27, detail, size=8.0)

    def arrow(start, stop, color=neutral, lw=.78):
        ax.add_patch(FancyArrowPatch(
            start, stop, arrowstyle="-|>", mutation_scale=7,
            color=color, linewidth=lw, shrinkA=0, shrinkB=0, zorder=1,
        ))

    def fork(x, bottom, y, left, right, top):
        ax.plot((x, x), (bottom, y), color=neutral, lw=.76, zorder=1)
        ax.plot((left, right), (y, y), color=neutral, lw=.76, zorder=1)
        ax.scatter([x], [y], s=4, color=neutral, zorder=3)
        arrow((left, y), (left, top))
        arrow((right, y), (right, top))

    def matrix(x, y, cells, tint, cell=.62):
        for row, values in enumerate(cells):
            for col, value in enumerate(values):
                ax.add_patch(Rectangle(
                    (x + col * cell, y - row * cell), cell * .89, cell * .89,
                    facecolor=tint if value else "#e9e6eb", edgecolor="none",
                    alpha=.24 + .62 * value if value else 1, zorder=3,
                ))

    def bars(x, y, values, tint, *, step, height, split=0):
        if min(values) < 0:
            ax.hlines(y, x - .1, x + len(values) * step, color=fine, linewidth=.48, zorder=3)
        maximum = max(abs(value) for value in values)
        for i, value in enumerate(values):
            extent = height * value / maximum
            ax.add_patch(Rectangle(
                (x + i * step, min(y, y + extent)), step * .76, abs(extent),
                facecolor=tint, edgecolor="none",
                alpha=.84 if (i < split or (split == 0 and value > 0)) else .32, zorder=3,
            ))

    # Shared input; the two checkpoints use the same architecture.
    box(30.0, 4.7, 54.8, 6.0, "#f5f4f6", fine, layer=0)
    label(17.4, 4.65, "当前前缀 · 最近最多 50 项", size=7.9, weight="bold")
    for center, width, token in ((35.75, 6.1, r"$i_{t-\ell+1}$"), (42.05, 4.7, r"$\cdots$"),
                                 (47.2, 4.7, r"$i_{t-1}$"), (52.25, 4.7, r"$i_t$")):
        box(center, 4.7, width, 2.7, "#eeebf1", "#ded7e3", lw=.45)
        label(center, 4.67, token, size=8.15)
    node(30.0, 11.0, 34.6, 3.4, "物品嵌入 + 位置嵌入", neutral)
    arrow((30.0, 7.7), (30.0, 9.3))

    box(30.0, 24.1, 57.2, 17.0, "#f9f8f9", fine, layer=0)
    label(3.2, 31.55, "BSA 编码块 ×2", size=7.2, weight="bold", align="left")
    label(56.8, 31.55, "两套独立参数", size=7.1, color=neutral, align="right")
    box(16.7, 18.5, 23.4, 4.7, rose_fill, rose)
    label(16.7, 19.64, "频域重加权", size=7.25)
    # There are 26 rFFT bins for length 50. The first three are the low band.
    frequency = np.arange(26)
    spectrum = .38 + .32 * np.cos(frequency * 1.41) ** 2 + 1.90 / (1 + frequency)
    bars(6.15, 16.90, spectrum, rose, step=.80, height=1.55, split=3)
    box(43.3, 18.5, 23.4, 4.7, violet_fill, violet)
    label(46.4, 19.34, "因果自注意力", size=7.25)
    label(46.4, 17.55, "掩码 → Softmax", size=6.3, color=neutral)
    attention = np.tri(7) * (.48 + .52 * np.eye(7))
    matrix(33.1, 19.57, attention, violet, cell=.46)
    fork(30.0, 12.7, 14.1, 16.7, 43.3, 16.15)
    node(30.0, 24.3, 26.6, 3.55, r"$\alpha F+(1-\alpha)A$", neutral)
    arrow((16.7, 20.85), (23.5, 22.525), rose)
    arrow((43.3, 20.85), (36.5, 22.525), violet)
    node(30.0, 29.0, 32.0, 3.5, "前馈、残差与归一化", neutral)
    arrow((30.0, 26.075), (30.0, 27.25))

    # The score and normalization columns represent distinct trained weights.
    arrow((20.5, 30.75), (15.0, 35.6), rose)
    arrow((39.5, 30.75), (45.0, 35.6), violet)
    for cx, branch, score, standard, color, face, example in (
        (15.0, "点积检查点", r"$h_{\mathrm{d}}^{\top}e_{j,\mathrm{d}}$",
         r"$z_{\mathrm{dot}}(j)$", rose, rose_fill, (1.7, .3, 1.4, .2, .9, 1.1, .64, 1.8)),
        (45.0, "余弦检查点", r"$16\,\cos(h_{\mathrm{c}},e_{j,\mathrm{c}})$",
         r"$z_{\mathrm{cos}}(j)$", violet, violet_fill, (.21, .5, .22, .63, .78, .16, .27, .62)),
    ):
        box(cx, 38.5, 26.4, 5.8, face, color)
        label(cx - 4.1, 39.7, branch, size=7.05)
        label(cx - 4.1, 37.3, score, size=8.0)
        bars(cx + 4.75, 37.2, example, color, step=.83, height=2.45)
        box(cx, 45.4, 26.4, 5.8, face, color)
        label(cx - 4.1, 46.6, "逐前缀标准化", size=7.05)
        label(cx - 4.1, 44.2, standard, size=8.0)
        raw_score = np.asarray(example)
        standardized = (raw_score - raw_score.mean()) / raw_score.std()
        bars(cx + 4.75, 45.15, standardized, color, step=.83, height=1.65)
        arrow((cx, 41.4), (cx, 42.5), color)
    box(30.0, 52.2, 38.0, 5.1, "#eae3f2", violet, lw=.86)
    label(30.0, 52.2, r"等权基础分  $0.5\,z_{\mathrm{dot}}(j)+0.5\,z_{\mathrm{cos}}(j)$",
          size=8.2)
    arrow((15.0, 48.3), (23.8, 49.65), rose)
    arrow((45.0, 48.3), (36.2, 49.65), violet)

    # The graph is built offline. The gray line carries only the visible prefix.
    box(83.0, 15.0, 32.0, 26.4, "#fcf8f5", "#e9ddd6", layer=0)
    label(69.0, 26.5, "训练集构图", size=7.3, color=coral, weight="bold", align="left")
    box(83.0, 5.1, 28.0, 4.8, coral_fill, coral)
    interactions = np.array(((1, 0, 1, 0, 1), (0, 0, 1, 1, 0),
                             (1, 1, 0, 1, 0), (0, 1, 0, 0, 1)))
    matrix(71.0, 5.96, interactions, coral, cell=.72)
    label(85.25, 5.1, "去重用户–物品交互", size=7.2)
    node(83.0, 12.8, 28.0, 5.8, "用户权重",
         coral, "white", r"$w_u=\min(1,5/d_u)$")
    box(83.0, 21.3, 28.0, 6.0, coral_fill, coral)
    gram = interactions.T @ interactions
    norm = np.sqrt(gram.diagonal())
    similarity = gram / (np.outer(norm, norm) + 5)
    np.fill_diagonal(similarity, 0)
    matrix(70.35, 22.48, gram / gram.max(), coral, cell=.75)
    matrix(91.93, 22.48, similarity / similarity.max(), coral, cell=.75)
    label(83.0, 22.6, "共现 → 相似度", size=7.2)
    label(83.0, 20.05, r"$C\ \longrightarrow\ K,\quad K_{ii}=0$", size=8.0)
    arrow((83.0, 7.5), (83.0, 9.9), coral)
    arrow((83.0, 15.7), (83.0, 18.3), coral)

    box(83.0, 35.0, 30.8, 7.65, coral_fill, coral)
    label(85.55, 36.22, "按历史位置加权")
    label(85.55, 33.65, r"$R_j=\Sigma_r\,K(i_r,j)/\sqrt{r}$", size=8.0)
    bars(69.6, 33.45, 1 / np.sqrt(np.arange(1, 7)), coral, step=.87, height=2.50)
    arrow((83.0, 24.3), (83.0, 31.175), coral)
    label(84.7, 29.6, "固定图", size=7.1, color=coral, align="left")
    ax.plot((57.4, 62.7, 62.7), (4.7, 4.7, 35.0), color=neutral, lw=.75, zorder=1)
    arrow((62.7, 35.0), (67.6, 35.0))
    node(83.0, 45.4, 30.8, 5.8, "压缩邻域分",
         coral, "white", r"$\log(1+20R_j)$")
    arrow((83.0, 38.825), (83.0, 42.5), coral)

    # The two signals meet once, before the full-history evaluation mask.
    cx, cy, radius = 61.5, 57.0, 1.53
    ax.add_patch(Circle((cx, cy), radius, facecolor="white",
                        edgecolor=violet, linewidth=.90, zorder=3))
    label(cx, cy, "+", size=8.0, color=violet)
    arrow((49.0, 52.2), (60.12, 56.38), violet, .88)
    arrow((83.0, 48.3), (62.9, 56.40), coral, .88)
    label(2.0, 63.2, "ItemCF 融合重排", size=9, weight="bold", align="left")
    box(61.5, 63.0, 27.3, 5.1, violet_fill, violet)
    label(61.5, 64.0, "排除完整历史中已见的候选", size=7.0)
    matrix(54.6, 61.45, ((0, 1, 1, 0, 1, 1, 0, 1, 1, 0),), violet, cell=1.36)
    box(88.0, 63.0, 19.0, 5.1, violet_fill, violet)
    label(88.0, 64.0, "排序取 Top-K", size=7.0)
    bars(83.7, 61.18, (1, .86, .78, .65, .57, .41, .30, .24), violet, step=1.12, height=1.55)
    arrow((61.5, 58.53), (61.5, 60.45), violet)
    arrow((75.15, 63.0), (78.5, 63.0), violet)
    return fig


def effect_figure(grocery, movielens, cosine, final):
    # LLM4DSR Fig. 2: matched, boxed twin-axis panels, blue squares and
    # pale coral bars. Axes report this experiment's score and relative gain.
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.68))
    fig.subplots_adjust(left=.10, right=.89, bottom=.21, top=.90, wspace=.37)
    ndcg = "NDCG@10"
    g, m = grocery["test"], movielens["test"]
    treatments = (
        (left, "Grocery 对照", ("点积", "余弦"), (
            (g["dot"]["interaction_mean"][ndcg]["mean"], grocery["paired_ndcg10"]["dot_itemcf_minus_dot"]),
            (g["cosine_trained"]["interaction_mean"][ndcg]["mean"],
             grocery["paired_ndcg10"]["cosine_itemcf_minus_cosine_trained"]),
        )),
        (right, "MovieLens 1M 对照", ("点积", "余弦", "SASRec-CE", "等权融合"), (
            (m["dot"]["interaction_mean"][ndcg]["mean"], movielens["paired_ndcg10"]["dot_itemcf_minus_dot"]),
            (cosine["test_means"]["trained_cosine"]["interaction_mean"][ndcg],
             cosine["itemcf_paired_test"]["trained_cosine"][ndcg]),
            (m["sasrec"]["interaction_mean"][ndcg]["mean"], movielens["paired_ndcg10"]["sasrec_itemcf_minus_sasrec"]),
            (final["test_means"]["uniform_50"]["interaction_mean"][ndcg], final["paired_test"]["uniform_50"][ndcg]),
        )),
    )
    twins = []
    for ax, title, labels, rows in treatments:
        twin = ax.twinx()
        twins.append(twin)
        twin.set_label("secondary-gain-scale")
        ax.set_zorder(twin.get_zorder() + 1)
        ax.patch.set_visible(False)
        order = np.arange(len(rows))
        values = [base + delta["interaction_mean"] for base, delta in rows]
        gain = [100 * delta["interaction_mean"] / base for base, delta in rows]
        twin.bar(order, gain, color="#ffaa99", alpha=.88, width=.44, linewidth=0)
        ax.plot(order, values, "-s", color="#58a6d3", linewidth=.92, markersize=4.6)
        ax.set(xlim=(-.48, len(rows) - .52), ylim=(0, .102))
        twin.set_ylim(0, 16.7)
        ax.set_xticks(order, labels, fontsize=7.35)
        ax.set_title(title, fontsize=9.1, weight="bold", pad=3)
        ax.set_xlabel("基础评分", fontsize=8.5, weight="bold", labelpad=4)
        ax.yaxis.set_major_locator(FixedLocator([0, .025, .050, .075, .100]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        twin.yaxis.set_major_locator(FixedLocator([0, 4, 8, 12, 16]))
        for axis in (ax, twin):
            axis.tick_params(axis="both", length=2.1, width=.55, colors=INK, labelsize=7.2, pad=2)
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#303030")
                spine.set_linewidth(.58)
    left.set_ylabel("NDCG@10", fontsize=8.4, weight="bold", labelpad=4)
    twins[-1].set_ylabel("相对增幅（%）", fontsize=8.4, weight="bold", labelpad=4)
    return fig


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT / "figures")
    parser.add_argument("--audit-tools", type=Path)
    parser.add_argument("--qa-dir", type=Path)
    args = parser.parse_args()
    if args.audit_tools:
        sys.path.insert(0, str(args.audit_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    args.output.mkdir(parents=True, exist_ok=True)
    if args.qa_dir:
        args.qa_dir.mkdir(parents=True, exist_ok=True)

    apply_style()
    grocery = read(EVIDENCE / "grocery" / "summary.json")
    movielens = read(EVIDENCE / "ml" / "summary_with_sasrec.json")
    cosine = read(FUSION / "ml_confirm" / "summary.json")
    final = read(FUSION / "fusion_itemcf" / "summary.json")
    if final["status"] != "complete" or tuple(row["seed"] for row in final["runs"]) != SEEDS:
        raise ValueError("A completed three-seed final comparison is required.")
    figures = {
        "split_protocols": protocol_figure(),
        "fusion_architecture": architecture_figure(),
        "itemcf_effects": effect_figure(grocery, movielens, cosine, final),
    }
    for name, fig in figures.items():
        fig.canvas.draw()
        if args.audit_tools:
            manifest = args.qa_dir / f"{name}.alignment.json" if args.qa_dir else None
            overlays = [ax for ax in fig.axes if ax.get_label() == "secondary-gain-scale"]
            require_matplotlib_panel_alignment(fig, json_out=manifest, tolerance_pt=1.5,
                                               exclude_axes=overlays, strict=True)
        fig.savefig(args.output / f"{name}.pdf")
        if args.qa_dir:
            fig.savefig(args.qa_dir / f"{name}.svg")
            fig.savefig(args.qa_dir / f"{name}.png", dpi=300)
            fig.savefig(args.qa_dir / f"{name}.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig)


if __name__ == "__main__":
    run()
