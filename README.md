# BSARec 复现与 ItemCF 融合重排

机器学习理论课期末作业，第 2 组。魏子翔、肖嘉豪。

本项目在 ReChorus 中复现 BSARec，并与 SASRec-CE、GRU4Rec-CE 在 Grocery 和 MovieLens 1M 上比较。改进实验在训练集上构建 ItemCF 图，并考察将独立训练的点积与余弦模型标准化、等权融合后重排的效果。

## 1. 安装与准备数据

以下命令从本 README 所在目录运行。报告中的余弦训练使用 Python 3.12 与 PyTorch 2.7.1（CUDA 12.8）。Windows PowerShell 示例：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-course.txt
python scripts/check_environment.py --require-cuda
```

Linux 用 `python3.12 -m venv .venv` 和 `source .venv/bin/activate` 创建并激活环境。仅用 CPU 时，安装 PyTorch 的 `--index-url` 改为 `https://download.pytorch.org/whl/cpu`，环境检查去掉 `--require-cuda`，下文训练命令的 `--device cuda` 改为 `--device cpu`。正式训练运行时间视设备而定。 [PyTorch 安装版本表](https://pytorch.org/get-started/previous-versions/#v271)

```shell
python scripts/prepare_data.py --dataset all
```

首次运行需要联网。脚本从固定 ReChorus 提交获取 Grocery，从 GroupLens 获取 MovieLens 1M 并预处理。数据保存在 `data/`，各数据集的 `manifest.json` 记录切分与校验值。

如果 GroupLens 下载遇到本机证书错误，从 [GroupLens 的 MovieLens 1M 页面](https://grouplens.org/datasets/movielens/1m/) 用浏览器下载 `ml-1m.zip`，保存到 `data/_raw/ml-1m.zip`，再执行 `python scripts/prepare_data.py --dataset movielens`。若 Grocery 已准备成功，可直接从此步继续。

| 数据集 | 切分 | 有历史的训练目标 | 验证目标 | 测试目标 |
| --- | --- | ---: | ---: | ---: |
| Grocery_and_Gourmet_Food | 框架提供的按用户留一 | 107,211 | 14,681 | 14,681 |
| MovieLens_1M | 评分至少为 4、迭代 5-core、UTC 日历跨度 80% / 90% 全局切分 | 562,699 | 2,589 | 2,877 |

可先跑六次小样本检查。检查分数仅用于验证软件流程。

```shell
python scripts/run_suite.py --config configs/smoke.json --device cpu --resume
```

## 2. 复现报告的统一基线（表 3）

正式矩阵包含三个模型、两个数据集、三个种子（2024、2025、2026），共 18 次。使用报告的预设参数，因此命令包含 `--allow-defaults`。三种模型共享全物品交叉熵、最近 50 项的输入和全目录评价规则，以验证 NDCG@10 选取最佳检查点。

```shell
python scripts/run_suite.py --config configs/main.json --allow-defaults --device cuda --resume
python scripts/summarize_main_suite.py
```

可先在批量命令末尾加 `--dry-run` 查看训练计划。实际运行保存在 `runs/main/`，每次的 `best.pt` 为最佳检查点。汇总输出为 `reports/main_suite_summary_v1/summary.json` 及同目录的 `阶段报告.md`。`--resume` 跳过配置、数据与源码匹配的已完成任务，并尝试恢复有 `last.pt` 的任务。

报告表 1 来自肖嘉豪的组内留一对照，使用种子 0、1、2，基线使用框架的单负例 BPR。若要按表 1 重跑，需由组员提供对应的实现和数据切分。本仓库的可运行复现对应表 3 的统一协议，两表的指标应在各自协议内解读。

## 3. 重跑改进实验（表 4–6）

先完成第 2 节。以下命令分别训练固定尺度 16 的余弦 BSARec。它有独立的训练权重，训练与选模只使用训练和验证切分。`ml` 是脚本中 MovieLens 1M 的简称。

```shell
python scripts/pilot.py --dataset grocery --arms cos16 --seeds 2024 2025 2026 --device cuda --run --resume
python scripts/pilot.py --dataset ml --arms cos16 --seeds 2024 2025 2026 --device cuda --run --resume
```

随后运行固定规则重排。此步读取本机生成的 `best.pt`，默认可在 CPU 上进行，也支持 `--device cuda`。两次命令分别从各自训练集构建图，保留三个种子的逐目标排名。

```shell
python scripts/course_improvements.py --dataset grocery --phase test --device cpu
python scripts/course_improvements.py --dataset ml --phase test --device cpu
```

查看验证集用 `--phase dev`。只试种子 2024 时，可加 `--seeds 2024 --output-dir runs/course_preview`，此时汇总标为不完整。固定配方为用户权重上限 5、相似度分母收缩 5、历史位置权重 `1/sqrt(r)`、图分 `log1p(20*R)`。融合将两路分数各自在真实物品目录上按前缀标准化，再取 `0.5:0.5` 并加入图分。评价先按完整历史过滤、保留当前目标，再按分数与物品编号排序。

| 输出目录或字段 | 用途 |
| --- | --- |
| `runs/improve_dev_1212/{grocery,ml}/cos16/` | 各种子的余弦训练日志、验证分数和最佳权重 |
| `runs/course_improvements/{grocery,ml}/{dev,test}/` | `s2024_ranks.csv` 等逐目标排名，以及含均值、总体标准差和用户等权指标的 `summary.json` |
| `dot`、`dot_itemcf`、`cosine`、`cosine_itemcf`、`mostpop`、`itemcf_only` | 对照 Grocery 消融和 MovieLens 迁移结果 |
| `sasrec`、`sasrec_itemcf` | 对照 MovieLens 跨模型重排 |
| `fusion`、`fusion_itemcf` | 查看只融合与融合后重排，MovieLens 的逐种子对照见 `paired_ndcg10.fusion_itemcf` |

最终方案使用固定的三个种子作为复现入口。原报告先查看了种子 2024，再扩至另外两个种子；最终组合在 MovieLens 的同一测试窗上验证。脚本同时输出 Grocery 的同配方对照，报告中的最终结论以 MovieLens 为范围。重跑的浮点末位和指标可能受软件版本、设备和训练实现差异影响。

## 4. 核对随包结果与重画图表

[reference_results/](reference_results) 保存报告对应的汇总快照。运行第 2–3 节会另写本地结果目录。

| 正式测试 NDCG@10 | Grocery | MovieLens 1M |
| --- | ---: | ---: |
| BSARec 点积 | 0.05913 | 0.07759 |
| SASRec-CE | 0.05392 | 0.09160 |
| GRU4Rec-CE | 0.03980 | 0.08228 |
| BSARec 点积 + ItemCF | 0.06201 | 0.08713 |
| BSARec 余弦 + ItemCF | 0.06257 | 0.08786 |
| BSARec 等权融合 + ItemCF | — | 0.09294 |

MovieLens 最终方案相对余弦 + ItemCF 提高 **5.78%**。三个种子均提高，绝对增量的 95% 用户配对区间为 `[0.00175, 0.00838]`。

```shell
python reports/course_report_tex/plot_evidence.py
```

这条命令用随包快照重画报告的三张矢量图，输出到 `reports/course_report_tex/figures/`。绘图需安装 Microsoft YaHei、Noto Sans CJK SC、Source Han Sans SC 或 SimHei 之一。

交接核查覆盖双数据集预处理、六组 CPU 小样本运行、合成数据的三种子重排与汇总，以及 MovieLens 种子 2024 的原检查点重放。正式训练得分见上述快照。

## 来源与数据许可

- 基于 [ReChorus](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5) 固定提交，保留 [MIT 许可证](LICENSE) 和 [上游 README](README.upstream.md)。
- 目标论文为 Shin 等的 *An Attentive Inductive Bias for Sequential Recommendation beyond the Self-Attention*。 [AAAI 论文](https://doi.org/10.1609/aaai.v38i8.28747)
- 本包只附代码和汇总结果。数据由准备脚本下载，检查点由训练生成。分发条款见 [第三方声明](THIRD_PARTY_NOTICES.md) 和 [MovieLens 数据说明](data/MovieLens_1M/SOURCE_README.txt)。
