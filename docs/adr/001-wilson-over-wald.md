# 001 · 用 Newcombe/Wilson 替代 Wald 报告比例差的区间

**状态**：已采纳（里程碑 1）

## 决策

比例类指标（访问率、转化率）的差值区间，用 Newcombe 混合得分区间（内部由两个 Wilson 区间组合），
并在报告里同时给出 Wald 与 Bootstrap 作对照。收入类指标的均值差用 Welch 标准误的 Wald 区间。

## 备选

| 方案 | 否决理由 |
|---|---|
| 全部用 Wald | 见下方证据：细分层面产生负下界与零宽度区间 |
| 全部用 Bootstrap | 极稀有事件下离散，且需固定种子才可复现；作为对照而非主口径 |
| 只用 Wilson（单臂） | 决策需要的是"差值"的区间，不是单臂的 |
| Agresti-Caffo（加 1 成功 1 失败） | 需要改动原始计数，报告里的分子会和数据对不上 |

## 证据

在 63 个细格子（臂 × 历史消费段 × 城乡，n ≥ 40）中：

- **13 个**格子的 Wald 下界为负 —— 转化率不可能为负，这是不可能的结论。
- **2 个**格子因零事件得到宽度为 0 的区间，宣称"精确等于 0"；
  Wilson 在同样数据下给出 0% – 3.66% 这样诚实的范围。
- 总体层面三者几乎重合（+0.681pp；Wald [+0.500, +0.861]、Newcombe [+0.501, +0.864]、
  Bootstrap [+0.488, +0.878]），说明样本够大时方法差异不重要。

## 取舍

- Newcombe 计算比 Wald 复杂（需要四次正态分位数），但代价可忽略。
- 它依赖 Wilson 的行为，而 Wilson 在极端小样本（n < 5）下仍偏窄；
  本项目的最小格子阈值设为 n ≥ 40 规避这一点。
- 收入指标没有对应的"比例得分区间"，所以三种方法无法统一。
  报告里明确标注"收入的 Wilson 不适用，只有两法"。这个不一致是诚实的，不是缺陷。

## 相关测试

`tests/test_metrics.py::test_wald_goes_negative_on_rare_events`、
`test_wilson_does_not_collapse_at_zero_events`、
`tests/test_analysis.py::test_wald_failures_are_found`