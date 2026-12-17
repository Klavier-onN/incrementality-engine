# 005 · 用 Qini/AUUC 而不是 AUC；没有赢家就写没有赢家

**状态**：已采纳（里程碑 3）

## 决策

1. 用 Qini 曲线、AUUC（归一化）与 uplift@10% 评估排序，**不用 AUC**。
2. 四个 learner（S/T/X/DR）全部交叉拟合；训练集指标用**折外分数**计算。
3. 三个基线：随机发放、全量发放、按 P(conversion) 排序。
4. **不在留出集上宣称排名**：把数字、训练/留出差距和噪声一起报出来。

## 备选

| 方案 | 否决理由 |
|---|---|
| 用 AUC 评估 | AUC 排的是"谁会转化"；两个臂共享同一个转化模型，AUC 0.9 也可以把"谁的转化会变"排错 |
| 用留出集 AUC 的差值（`AUC_treated − AUC_control`） | 不会给出"发谁"的名单；决策需要个体排序 |
| 训练集上算 Qini（不交叉拟合） | 有泄漏；且会高估 AUUC（见 CUPED 的教训） |
| 只报最优 learner | 留出集只有约 60 次增量转化，排名在噪声内；报赢家等于制造结论 |
| 把 Womens 当作控制组 | Womens 是第二个处理，混入控制会让控制率不纯 |

## 证据（原型，20,000 行子样本、单次 60/40 切分）

| 排序方式 | 归一化 AUUC | uplift@10% |
|---|---|---|
| S-learner | 0.51 | 3.8pp |
| T-learner | 0.70 | 6.0pp |
| X-learner | 0.69 | 2.8pp |
| DR-learner | 0.75 | 2.8pp |
| 按 P(conversion) 排序 | 0.52 | 2.8pp |
| 随机发放（线性基线） | 0.50 | 4.9pp（线性） |
| 全量发放 | 0.50 | — |

另一次切分（42,613 行，留出 17,046）上按 P(conversion) 排序的 uplift@10% 是 12.3pp，
随机是 5.2pp —— 与上表方向相反。两次结论不一致，所以报告只写"信号太弱"。

## 取舍

- 没有留出集以外的重复切分，因此没给出 Qini 的置信区间；这是刻意的范围限制，
  结论只到"不宣称排名"为止。
- 单次 60/40 切分，种子固定，可以 `make uplift` 复现。
- 利润是毛利口径（增量转化 × margin），扣成本由下一里程碑处理。

## 相关测试

`tests/test_uplift.py::test_qini_is_hand_computable`、
`test_a_ranking_that_finds_the_planted_effect_beats_random`、
`test_random_curve_is_about_the_linear_baseline`、
`test_dr_scores_centre_on_the_average_effect`、
`test_fit_uplift_returns_every_model_and_baseline`
