# 营销增量决策引擎

**结论：在"发 20 元券、每次转化毛利 60 元"这个成本结构下，把券发给任何人群都不赚钱。**
回本需要 33.3pp 的增量转化率，而实验里最强的男装邮件实测只有 **0.68pp**（95% CI 0.50–0.86）。
这不是人群选择的问题，是单位成本的问题——正确的决策是改成本结构，而不是换目标人群。

项目用 Hillstrom MineThatData 邮件实验（64,000 客户，三臂随机对照）演示一条完整的分析链：
指标口径 → SRM → 效应与三种区间 → 多重比较 → MDE → 定价门槛 → 分段增量排序。

---

## 30 秒读懂

| 问题 | 答案 | 出处 |
|---|---|---|
| 分流可信吗 | 卡方 0.20，p=0.90，可信 | `src/metrics.py::srm_test` |
| 男装邮件有没有效 | 转化率 +0.68pp，95% CI [+0.50, +0.86] | `src/inference.py` |
| 人均带来多少收入 | +$0.77，95% CI [+$0.49, +$1.05] | 同上 |
| 校正多重比较后还成立吗 | 成立，但最弱的一条（男装 vs 女装收入）贴着 α | `src/multiplicity.py` |
| 这个实验本来能测出多大效应 | 转化率 MDE 0.258pp | `src/power.py` |
| 发券划算吗 | **不划算，差约 49 倍** | 本文件下方 |
| 精准投放能救吗 | **不能，增量曲线接近线性** | `src/analysis.py::build_targeting` |

---

## 为什么这个结论比"模型 AUC 0.86"更有价值

三个反直觉点，每一个都能在面试里深挖十分钟：

1. **实验能测出回本所需的效应，只是没测到。** MDE 是 0.258pp，回本需要 33.3pp。
   能力足够，结论是"没有效应"而不是"样本太小测不出"——这两者的决策含义完全相反。

2. **精准投放的杠杆远小于宣传。** 按历史消费段排序的增量曲线接近线性：
   触达前 15% 的人只拿到 30% 的增量，梯度很缓。
   很多案例展示的"陡峭前段"在这份数据里不存在。

3. **Wald 区间的失效是可见的。** 总体层面三种区间几乎一致，但在
   臂 × 消费段 × 城乡的 63 个细格子里，13 个格子的 Wald 下界为负，
   还有格子因零事件收缩成零宽度区间。所以本项目规定：
   **任何细分结论必须标注区间方法**。

---

## 快速开始

```bash
make data     # 从多个镜像取数，校验 64,000 行
make test     # 测试套件：口径、区间、多重比较、图表、端到端
make report   # 生成 reports/report.html
make export   # 生成 reports/results.json（机器可读的全部数字）
make app      # 打开预算决策面板（需要 streamlit）
```

无 make 的环境：

```bash
pip install -e ".[dev]"
python scripts/fetch_data.py
python -m src.main --out reports/report.html
```

输出示例：

```
rows             64,000
SRM p            0.9037
conv uplift (Mens vs control)  +0.681pp [+0.500, +0.861]
revenue per customer           +0.770 [+0.485, +1.055]
break-even uplift              33.33pp
report                         reports/report.html
```

---

## 成本门槛的算术

一张券成本 `c = 20`，每次转化毛利 `m = 60`。对单个客户发券的期望净收益：

```
净收益 = P(增量转化) × m − c
```

发送值得做，当且仅当 `P(增量转化) > c/m = 20/60 = 33.3%`。

这个阈值**与基准转化率无关**——不管客户本来会不会买，只取决于成本结构。
实测增量最好的群体是 2.0pp，差 16 倍以上（全量口径差 49 倍）。

换成本结构才会改变结论：

| 触达成本 | 回本所需增量 | 数据支持吗 |
|---|---|---|
| ¥20（一张券） | 33.3pp | 否，差 49 倍 |
| ¥1（一条短信） | 1.7pp | 否，差 2.5 倍 |
| ¥0.41（免费邮件，仅边际成本） | 0.68pp | **刚好打平** |
| ¥0 | ≤0pp | 是，纯赚增量 |

结论收束成一句可执行的话：**把 20 元的券换成 0.41 元成本的触达，同一个活动就划算了。**

---

## 三个必须主动讲的局限

1. **只测两周。** 无法区分"创造购买"与"提前购买"。长期 ROI 不可外推。
2. **收入是极端长尾。** 标准差是均值的 12–27 倍，一个订单就能移动点估计。
   所有收入类结论都给下界，不给点估计。
3. **分段层面的显著性未进多重比较校正。** Holm 只涵盖 9 个预设检验；
   7 段 × 3 臂 × 3 指标的探索性比较属"探索性发现"，不能直接引用。

完整版在 [docs/04-limitations.md](docs/04-limitations.md)。

---

## 仓库结构

```
├── sql/                     指标口径（可脱离 Python 审阅）
│   ├── 01_stg_experiment.sql
│   ├── 02_fct_experiment.sql
│   └── 03_metrics.sql
├── src/
│   ├── ingest.py            读数与清洗（含 CSV 解析陷阱的说明）
│   ├── metrics.py           口径、臂汇总、SRM 卡方
│   ├── inference.py         Wald / Wilson / Newcombe / Bootstrap
│   ├── multiplicity.py      Holm 逐步下降
│   ├── power.py             MDE、样本量、成本门槛、判定
│   ├── analysis.py          串起全部分析，产出图表
│   ├── charts.py            纯 SVG 图表（无绘图库依赖）
│   ├── report.py            一页 HTML 报告
│   ├── warehouse.py         duckdb 建仓
│   └── main.py              端到端入口
├── app/streamlit_app.py     预算决策面板
├── tests/
│   ├── test_metrics.py      口径、区间方法、bootstrap、Holm、MDE
│   ├── test_charts.py       SVG 结构（能解析、不重叠、正确处理缺失方法）
│   └── test_analysis.py     端到端不变量（区间包含点估计、曲线单调等）
├── scripts/fetch_data.py    多镜像取数并校验
├── docs/
│   ├── 00-project-design.md 选题与规格
│   ├── 01-metric-definitions.md  口径（先读这个）
│   ├── 02-methodology.md    方法学全部推导
│   ├── 04-limitations.md    局限
│   ├── 05-running.md        Docker 与无 make 环境
│   └── adr/                 三条方法学决策卡
└── reports/report.html      生成物
```

---

## 两个真实的 bug（保留为回归测试）

写这个项目时踩到两个会静默污染结论的错误，都留了测试：

**1. CSV 解析吞掉 3,167 行。** `history_segment` 的值 `"7) $1,000 +"` 含逗号。
用 `line.split(",")` 解析会让后续列整体错位：`segment` 变成渠道名，
样本从 64,000 掉到 60,833，**且不报任何错**。
`test_history_segment_parsed_with_embedded_comma` 守着这条。

**2. Bootstrap 区间不包含点估计。** 手写 32 位 LCG 时浮点乘法溢出，
生成的区间甚至不含点估计本身。
`test_bootstrap_interval_contains_point_estimate` 守着这条。

这两条是同一个教训：**统计代码的错误不会抛异常，它只会给你一个看起来合理的错数字。**

---

## 已知局限

- 只测两周窗口，无法区分"创造购买"与"提前购买"。
- 收入均值被极少数大额订单主导，标准差约为人均值的 12 倍；所有按收入做的期望值决策都应看下界。
- 无 `exposure` 字段，只能做 ITT，依从者效应（LATE）不可识别。
- 券的边际成本假设为常数；真实场景面额与兑换率相关。
- 分段增量只用单一维度（历史消费段），是后续 uplift 模型要超越的基线，不是最终模型。

---

## 下一步

见项目 roadmap。核心顺序：CUPED 降方差 → uplift 模型（DR-learner + 交叉拟合）→
决策层与预算面板 → 仿真自证（覆盖率研究）→ Criteo 大规模扩展（稀有事件、ITT/LATE）。