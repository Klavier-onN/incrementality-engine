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
| 降方差能救吗 | **不能，CUPED 只降 0.04%–2.6%** | `src/cuped.py` |
| 结论稳健吗 | 6/6 变体与主结论一致 | 下方稳健性一节 |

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

![转化率效应与三种 95% 区间对比](docs/figures/intervals_conversion.svg)

---

## 快速开始

```bash
make data     # 从多个镜像取数，校验 64,000 行
make test     # 测试套件：口径、区间、多重比较、图表、端到端
make report   # 生成 reports/report.html
make export   # 生成 reports/results.json（机器可读的全部数字）
make app      # 打开预算决策面板（需要 streamlit）
make uplift   # 固定种子打印 Qini 指标表
make dist     # 打包：dist/incrementality-engine-0.1.0.zip
```

无 make 的环境：

```bash
pip install -e ".[dev]"
python scripts/fetch_data.py
python -m src.main --out reports/report.html
python scripts/package.py          # 打包成 zip
```

打包说明见 [docs/06-packaging.md](docs/06-packaging.md)：zip 含源码、SQL、文档、
测试、已生成的报告与 MANIFEST（逐文件字节数与 sha256），排除 `.git` 与缓存。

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

![实验最小可检测效应（MDE）与回本门槛对比](docs/figures/mde_vs_breakeven.svg)

---

## 降方差与稳健性（CUPED）

CUPED 用实验前协变量（历史消费、recency、品类偏好、新客、消费段、城乡、渠道）解释掉
结果变量中与处理无关的部分。5 折交叉拟合：每折系数只用另外四折估计，再应用到本折。

| 指标 | 方差降低 | 同批拟合会多报 | MDE | MDE 调整后 |
|---|---|---|---|---|
| 访问率 | 2.65% | +0.05pp | 0.949pp | 0.935pp |
| 转化率 | 0.13% | +0.07pp | 0.258pp | 0.258pp |
| 人均收入 | 0.04% | +0.08pp | $0.407 | $0.407 |

**结论：CUPED 在这里收益极小（R² 0.04%–2.6%）。** 因为实验前协变量与两周结果
几乎无关（`history` 与 `spend` 的相关系数 0.022，与 `visit` 0.065）。
所以降方差救不了样本不足——要靠更强的实验前信号（例如历史倾向分模型）。

θ = 1.0 是 OLS 的恒等式：以同批数据拟合的 `z` 满足 cov(y, z) = var(z)，
CUPED 因此退化为残差化，方差降低即 R²。表格里 θ 均值列全为 1.0 就是这个原因。

### 六种变体的重估（都相对主结论检查）

| 变体 | 转化率效应 | 人均收入效应 | 与主结论一致 |
|---|---|---|---|
| 未调整（主口径） | +0.681pp | +$0.770 | — |
| CUPED（全协变量，交叉拟合） | +0.676pp | +$0.764 | 一致 |
| 按历史消费段分层重估 | +0.678pp | +$0.766 | 一致 |
| 收入缩尾（正值上 5%） | +0.681pp | +$0.737 | 一致 |
| 收入缩尾（正值上 10%） | +0.681pp | +$0.770 | 一致 |
| CUPED（仅数值协变量） | +0.679pp | +$0.768 | 一致 |
| CUPED（仅历史消费金额） | +0.678pp | +$0.767 | 一致 |

**判据**：符号相同 **且** 两个指标的 95% 区间都不含 0。6/6 一致。

**缩尾的坑**：99.1% 的收入是 0，P99 = 0。对原始值按 1%/99% 分位数缩尾会把
**每一个值都变成 0**，效应变 0、标准误变 0（已在浏览器里验证过）。
所以只截正值的上尾，这才是有意义的长尾扰动。

---

## 增量模型：Qini 而不是 AUC

四个 learner（S / T / X / DR，统一 5 折交叉拟合）+ 三个基线（随机发放、全量发放、
按 P(conversion) 排序），都在**同一个留出集**（按处理分层，留出 40%）上用
Qini 曲线、AUUC、uplift@10% 评分：

```
q(k)      = Y_t(k) − Y_c(k) · N_t(k)/N_c(k)     前 k 名的累计增量转化
AUUC      = ∫q(f)df / q(N)（梯形，q(0)=0）      归一化，随机 = 0.50
uplift@f  = q(fN) / (fN) × 100                  每 100 名被发放者的增量转化
```

**刻意不用 AUC**：AUC 排的是「谁会转化」，两个臂共享同一个转化模型；
一个 AUC 0.9 的模型完全可以把「谁的转化会变」排错。

`make uplift` 固定种子一键打印指标表；报告第六节给出「累计增量利润 vs 发放人数」
的多线对照图与训练/留出差距表。

**实测（原型，20,000 行子样本、单次 60/40 切分）：** 归一化 AUUC 在 0.51–0.75
之间（随机 = 0.50），按 P(conversion) 排序的前 10% uplift 为 2.8pp、随机约
3.0pp。但**在另一次 42,613 行的切分中，按 P(conversion) 排序的 uplift@10%
是 12.3pp、随机 5.2pp，方向相反**。留出集只有约 60 次增量转化，这个比较对
切分噪声敏感。

**结论**：这段数据上没有任何 learner 能稳定地把随机发放甩开；按 P(conversion)
排序有时低于随机、有时高于随机，不是策略，只能当反面基线。
详见 [docs/adr/005-qini-not-auc.md](docs/adr/005-qini-not-auc.md)。

![累计增量利润 vs 发放人数（留出集多策略对照）](docs/figures/uplift_profit.svg)

---

## 五个必须主动讲的局限

1. **只测两周。** 无法区分"创造购买"与"提前购买"，长期 ROI 不可外推。
2. **收入是极端长尾。** 标准差是均值的 12–27 倍，一个大额订单就能移动点估计；所有收入类期望值决策都应看置信下界，不看点估计。
3. **无 `exposure` 字段，只能做 ITT。** 分配不等于打开，依从者效应（LATE / CACE）不可识别。
4. **分段层面的显著性未进多重比较校正。** Holm 只涵盖 9 个预设检验；7 段 × 3 臂 × 3 指标属"探索性发现"，不能直接引用显著性。
5. **券的边际成本假设为常数。** 真实场景下面额与兑换率相关，多档位券需进背包/线性规划。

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
│   ├── cuped.py             CUPED 交叉拟合与六种稳健性变体
│   ├── uplift.py            S/T/X/DR learner、Qini/AUUC、排序对照图
│   ├── analysis.py          串起全部分析，产出图表
│   ├── charts.py            纯 SVG 图表（无绘图库依赖）
│   ├── report.py            一页 HTML 报告
│   ├── export.py            机器可读全量数字导出（results.json）
│   ├── warehouse.py         DuckDB 建仓
│   └── main.py              端到端入口
├── app/streamlit_app.py     预算决策面板
├── scripts/
│   ├── fetch_data.py        多镜像取数并校验 64,000 行
│   └── package.py           生成自包含 zip 与 SHA-256 MANIFEST
├── tests/
│   ├── test_metrics.py      口径、区间方法、bootstrap、Holm、MDE
│   ├── test_charts.py       SVG 结构（能解析、不重叠、正确处理缺失方法）
│   ├── test_cuped.py        CUPED 不改变点估计、交叉拟合的乐观度
│   ├── test_uplift.py       Qini 手算例子、已知真值下能找出增量
│   ├── test_analysis.py     端到端不变量（区间包含点估计、曲线单调等）
│   └── test_package.py      打包排除规则、清单哈希与可复现性校验
├── docs/
│   ├── 00-project-design.md 选题与规格
│   ├── 01-metric-definitions.md  口径（先读这个）
│   ├── 02-methodology.md    方法学全部推导
│   ├── 04-limitations.md    局限与方法边界
│   ├── 05-running.md        Docker 与无 make 环境
│   ├── 06-packaging.md      打包与校验说明
│   ├── adr/                 五条方法学决策卡（001–005）
│   └── figures/             README 预览用纯 SVG 图表
├── Makefile / Dockerfile    一键运行与无网络容器构建
└── reports/                 生成物（report.html、results.json）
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

## 下一步

见 [docs/00-project-design.md](docs/00-project-design.md)。后续扩展方向：仿真自证（已知真值下的区间覆盖率与细分格经验贝叶斯收缩）→ Criteo 大规模扩展（1,398 万行稀有事件、85:15 不均衡处理组与 `exposure` 工具变量 ITT/LATE 识别）。