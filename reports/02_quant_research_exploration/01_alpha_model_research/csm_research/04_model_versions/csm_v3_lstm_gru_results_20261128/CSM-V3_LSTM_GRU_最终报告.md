# CSM-V3 LSTM / GRU 训练、测试与指标分析最终报告

生成时间：`2026-11-28T16:15:54.286584+00:00`

## 1. 最终结论

`GRU` 未通过全部升级门禁，本轮应保留为研究模型，不替换 CSM-MLP-V1 baseline。

本轮严格使用 `CSM-MLP-DATA-V1` 的 564 维输入，固定回看 20 个观测日；
V2 HOLD 日内数据未参与训练、选型、测试或回测。架构选择只读取 validation，
正式 OOS 结果没有用于回头调参。

## 2. Validation-only 架构选择

| Model | Val Legacy IC | Val Exec IC | Val Smooth L1 | Train seconds |
|---|---|---|---|---|
| gru | 0.067502 | 0.061388 | 0.445914 | 11007.9 |
| lstm | 0.058218 | 0.053221 | 0.448953 | 13415.4 |

选中架构：`GRU`。

![Validation architecture ranking](figures/validation_architecture_ranking.png)

## 3. 2022-2025 OOS 总体指标

| Model | Legacy IC | Exec IC | Legacy ICIR | Exec ICIR | Legacy L10-L1 | Exec L10-L1 |
|---|---|---|---|---|---|---|
| mlp_v1 | 0.067594 | 0.062038 | 0.505 | 0.463 | 0.063439 | 0.057333 |
| lstm | 0.062999 | 0.059152 | 0.497 | 0.468 | 0.057413 | 0.053141 |
| gru | 0.065636 | 0.060770 | 0.503 | 0.467 | 0.063657 | 0.058418 |

![Overall Rank IC](figures/overall_rank_ic.png)

## 4. 年度稳定性

| Year | V1 Legacy | V3 Legacy | V1 Exec | V3 Exec | Both >= V1 |
|---|---|---|---|---|---|
| 2022 | 0.093078 | 0.084333 | 0.082142 | 0.074598 | FAIL |
| 2023 | 0.066031 | 0.057502 | 0.059284 | 0.051155 | FAIL |
| 2024 | 0.064267 | 0.064416 | 0.056381 | 0.058639 | PASS |
| 2025 | 0.047086 | 0.056330 | 0.050098 | 0.058642 | PASS |

![Yearly Rank IC](figures/yearly_rank_ic.png)

## 5. 时序有效性诊断

扰动只用于解释模型是否使用历史，不参与模型选择。`current_only` 仅保留当前日；
`shuffle_history` 打乱前 19 日但保持当前日不变；`mask_earliest_10` 遮蔽最早 10 日。

| Perturbation | Legacy IC | Exec IC | Legacy delta | Exec delta |
|---|---|---|---|---|
| none | 0.065636 | 0.060770 | 0.000000 | 0.000000 |
| current_only | 0.046621 | 0.040454 | -0.019014 | -0.020315 |
| shuffle_history | 0.062178 | 0.057718 | -0.003457 | -0.003051 |
| mask_earliest_10 | 0.064961 | 0.060087 | -0.000674 | -0.000683 |

![Temporal perturbations](figures/temporal_perturbations.png)

## 6. Top30 / Bottom6 / 5D 回测

执行口径与 V1 一致：五个 offset 等资金组合，T 日信号、T+1 开盘成交，买入
5bp、卖出 15bp、双边各 10bp slippage，并执行 ST、停牌、新股、流动性、
涨跌停、现金和 100 股整数手约束。

| Scenario | Final NAV | Annual return | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| V3 standard cost | 1.0279 | 0.69% | 21.76% | 0.032 | -35.29% |
| V1 standard cost | 1.2251 | 5.23% | 19.20% | 0.272 | -25.92% |

| Year | Return | Sharpe | Max drawdown |
|---|---|---|---|
| 2022 | -10.28% | -0.429 | -27.61% |
| 2023 | -8.47% | -0.554 | -20.48% |
| 2024 | 8.12% | 0.270 | -19.70% |
| 2025 | 15.77% | 1.149 | -8.52% |

![NAV and drawdown](figures/top30_bottom6_nav_drawdown.png)

![Annual returns](figures/top30_bottom6_annual_returns.png)

![Offset sensitivity](figures/top30_bottom6_offset_sensitivity.png)

## 7. 升级门禁

| Gate | Result | Observed | Requirement |
|---|---|---|---|
| Legacy Rank IC | FAIL | 0.065636 | >= 0.069594 |
| Executable Rank IC | FAIL | 0.060770 | >= 0.064038 |
| Legacy ICIR | FAIL | 0.502802 | >= 0.505329 |
| Executable ICIR | PASS | 0.467363 | >= 0.463411 |
| 年度稳定性 | FAIL | 2/4 | >= 3/4 |
| 年度尾部差 | FAIL | -0.008744 | >= -0.003 |
| Legacy L10-L1 | PASS | 0.063657 | >= 0.063439 |
| Executable L10-L1 | PASS | 0.058418 | >= 0.057333 |
| 标准成本 Sharpe | FAIL | 0.032 | >= 0.272 |
| 最大回撤 | FAIL | -35.29% | >= -25.92% |
| Seed 稳定性 | FAIL | 24/24 shards; 0/3 seeds jointly >= V1 | 24/24 and >= 2/3 |
| 时序有效性 | PASS | shuffle drop Legacy=0.003457, Exec=0.003051 | both >= 0.002 |
| 工程稳定性 | PASS | peak=0.128 GiB; rows/s=13101 | 24/24 finite; peak < 80 GiB |

综合结果：`FAIL`。

其中 Seed 稳定性的可执行判定为：24/24 shard 全部完成，且至少 2/3 个 V3
对应 seed 的 Legacy/Executable IC 同时不低于 V1 同 seed；时序有效性的可执行
判定为打乱历史后双 IC 均至少下降 `0.002`。这两个数值化判定用于落实方案中的
定性要求，不参与训练或架构选择。

## 8. 训练效率与资源

- GPU worker：`1204591`，平台类型 `NVIDIA-B40`，实际 4 x
  `NVIDIA RTX PRO 6000 Blackwell Server Edition`。
- CPU worker：`1204604`，48 CPU / 200 GiB，用于序列索引与回测。
- 正式并发：4 个 GPU queue；分片 `(model, seed, fold)`，共 24 个。
- 特征：564，hash
  `a41ad6527a41046ce9a83cc570c241dc2c91371bdc8d90c47a55584861e07828`。
- Target：`legacy_label_rank_5d`；loss：日期等权 MSE。
- Seeds：`42 / 1042 / 10042`；fold：`2022 / 2023 / 2024 / 2025`。
- 平均训练吞吐：`13101` rows/s。
- 峰值显存：`0.128` GiB。
- 参数量：LSTM `456,513`；GRU `461,697`；V1 MLP `455,425`。
- 训练代码 hash：`dc263e50579ff48c89fcf7ad29aa4303899fd8fd6dd161386a36d841003b57b5`。

## 9. 数据与实验边界

- Fold 合同：6 年 train + 1 年 validation + 1 年 test，无 final refit。
- Checkpoint：对应 fold 的 validation Legacy Rank IC 最优。
- OOS：仅 2022-2025；不能据此推断更长周期稳定性。
- 5 日标签相邻日期重叠；未经 HAC 或区块 bootstrap 的普通 IID 显著性不作为证据。
- V2 日内特征版本保持 HOLD，未被间接读取。
- 历史序列不足 20 日时使用实际长度，不前向填充、不跨股票、不使用未来数据。

## 10. 审计索引

本报告附带 `22` 个小型关键原始文件的快照与 SHA256：

- [原始证据索引](raw/artifact_index.csv)
- [冻结训练方案](raw/plan.md)
- [冻结实验矩阵](raw/experiment_matrix.csv)
- [架构选型记录](raw/architecture_selection.json)
- [总体模型指标](raw/model_summary.csv)
- [逐 shard 训练诊断](raw/training_diagnostics.csv)
- [逐 shard 完整性清单](raw/training_shard_integrity.csv)
- [时序扰动汇总](raw/perturbation_summary.csv)
- [回测汇总](raw/backtest_summary.json)
- [正式训练控制器记录](raw/formal_controller_manifest.json)

大体积 checkpoint、逐行 prediction 和回测持仓明细保留在远端正式输出目录，
未复制进报告目录；其来源路径记录在原始证据索引中。
