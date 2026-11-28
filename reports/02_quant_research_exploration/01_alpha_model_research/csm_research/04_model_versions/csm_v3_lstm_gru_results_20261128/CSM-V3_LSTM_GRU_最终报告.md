# CSM-V3 LSTM / GRU 训练、测试与指标分析最终报告

生成时间：`2026-11-28T17:44:56.201452+00:00`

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

## 5. 十层分层指标

每天按 raw ensemble prediction 从低到高分为 L1-L10，再对交易日汇总。Rank
列是该预测层内实际 5 日标签 rank 的均值；return 列是该层实际 5 日收益均值。

| Model | Legacy rank mono | Exec rank mono | Legacy return mono | Exec return mono | Legacy rank L10-L1 | Exec rank L10-L1 | Legacy return L10-L1 | Exec return L10-L1 |
|---|---|---|---|---|---|---|---|---|
| mlp_v1 | 9/9 | 9/9 | 9/9 | 9/9 | 0.063439 | 0.057333 | 0.555% | 0.473% |
| lstm | 9/9 | 8/9 | 9/9 | 9/9 | 0.057413 | 0.053141 | 0.575% | 0.524% |
| gru | 9/9 | 9/9 | 8/9 | 8/9 | 0.063657 | 0.058418 | 0.599% | 0.545% |

![Ten-layer profiles](figures/decile_profiles.png)

### 5.1 CSM-MLP-V1

| Layer | Pred mean | Legacy rank | Exec rank | Legacy 5D return | Exec 5D return |
|---|---|---|---|---|---|
| L1 | -0.156212 | 0.457797 | 0.461753 | -0.248% | -0.208% |
| L2 | -0.073983 | 0.482431 | 0.483062 | 0.035% | 0.018% |
| L3 | -0.038434 | 0.489791 | 0.490049 | 0.059% | 0.049% |
| L4 | -0.013023 | 0.495651 | 0.494866 | 0.109% | 0.087% |
| L5 | 0.007907 | 0.501601 | 0.501014 | 0.156% | 0.134% |
| L6 | 0.026635 | 0.504203 | 0.503502 | 0.159% | 0.141% |
| L7 | 0.044733 | 0.507744 | 0.506733 | 0.182% | 0.155% |
| L8 | 0.063818 | 0.512626 | 0.511481 | 0.225% | 0.205% |
| L9 | 0.086600 | 0.518707 | 0.517213 | 0.276% | 0.249% |
| L10 | 0.129392 | 0.521236 | 0.519085 | 0.307% | 0.265% |

### 5.2 CSM-V3-LSTM

| Layer | Pred mean | Legacy rank | Exec rank | Legacy 5D return | Exec 5D return |
|---|---|---|---|---|---|
| L1 | -0.205076 | 0.458933 | 0.461357 | -0.280% | -0.264% |
| L2 | -0.094138 | 0.480747 | 0.481055 | 0.028% | 0.010% |
| L3 | -0.047684 | 0.490888 | 0.491058 | 0.096% | 0.082% |
| L4 | -0.015399 | 0.496929 | 0.496550 | 0.112% | 0.090% |
| L5 | 0.010582 | 0.502779 | 0.502436 | 0.151% | 0.133% |
| L6 | 0.033861 | 0.506571 | 0.505950 | 0.180% | 0.164% |
| L7 | 0.056363 | 0.509679 | 0.509038 | 0.190% | 0.168% |
| L8 | 0.080366 | 0.513068 | 0.512180 | 0.236% | 0.220% |
| L9 | 0.109955 | 0.515864 | 0.514640 | 0.252% | 0.231% |
| L10 | 0.171256 | 0.516346 | 0.514498 | 0.295% | 0.260% |

### 5.3 CSM-V3-GRU

| Layer | Pred mean | Legacy rank | Exec rank | Legacy 5D return | Exec 5D return |
|---|---|---|---|---|---|
| L1 | -0.193471 | 0.455367 | 0.458687 | -0.294% | -0.267% |
| L2 | -0.091549 | 0.480891 | 0.481381 | 0.007% | -0.014% |
| L3 | -0.048808 | 0.491870 | 0.491890 | 0.100% | 0.077% |
| L4 | -0.018614 | 0.497182 | 0.497045 | 0.123% | 0.102% |
| L5 | 0.006134 | 0.503020 | 0.502557 | 0.164% | 0.147% |
| L6 | 0.028254 | 0.507684 | 0.506885 | 0.199% | 0.183% |
| L7 | 0.049589 | 0.509157 | 0.508320 | 0.194% | 0.175% |
| L8 | 0.072037 | 0.513074 | 0.511649 | 0.224% | 0.196% |
| L9 | 0.099400 | 0.514511 | 0.513231 | 0.240% | 0.220% |
| L10 | 0.154077 | 0.519024 | 0.517105 | 0.305% | 0.277% |

GRU 的 Legacy/Executable rank 均为 `9/9` 单调上升；实际收益在
L6→L7 有一次局部回落，因此两种 return 均为 `8/9` 单调。高分层没有整体反转，
但完整分层仍未弥补总体 IC 和组合回测相对 V1 的劣势。

### 5.4 按实际收益分层：Prediction Rank 与层内 Rank IC

本节使用与 V1 报告相同的反向口径：每天先按实际 5 日收益从低到高划分
L1-L10，再观察每个实际收益层的平均 prediction percentile rank，以及该层内部
prediction 与实际收益的 Spearman Rank IC。Rank IC 误差棒为逐日均值的
`±1 SEM`。

| Model | Target | Peak pred layer | Peak pred rank | L10 pred rank | IC first <= 0 | L1 within IC | L10 within IC |
|---|---|---|---|---|---|---|---|
| mlp_v1 | legacy | L6 | 0.547409 | 0.451684 | L7 | 0.135188 | -0.113033 |
| mlp_v1 | executable | L6 | 0.546133 | 0.450600 | L7 | 0.119326 | -0.103158 |
| lstm | legacy | L6 | 0.543012 | 0.457024 | L7 | 0.134123 | -0.101707 |
| lstm | executable | L6 | 0.543277 | 0.456423 | L7 | 0.116285 | -0.093263 |
| gru | legacy | L6 | 0.547429 | 0.452514 | L7 | 0.143839 | -0.115296 |
| gru | executable | L6 | 0.545652 | 0.451821 | L7 | 0.128322 | -0.105672 |

![Prediction rank by realized-return decile](figures/actual_return_decile_pred_rank.png)

![Within-decile Rank IC by realized-return decile](figures/actual_return_decile_rank_ic.png)

选中模型 `GRU` 的逐层指标：

| Return layer | Legacy return | Legacy pred rank | Legacy within IC | Legacy IC win | Exec return | Exec pred rank | Exec within IC | Exec IC win |
|---|---|---|---|---|---|---|---|---|
| L1 | -7.057% | 0.390855 | 0.143839 | 83.49% | -7.079% | 0.395587 | 0.128322 | 81.62% |
| L2 | -3.798% | 0.464876 | 0.047021 | 66.05% | -3.818% | 0.466622 | 0.040381 | 61.79% |
| L3 | -2.472% | 0.499538 | 0.031488 | 60.58% | -2.488% | 0.501421 | 0.031825 | 61.79% |
| L4 | -1.512% | 0.525335 | 0.022838 | 57.69% | -1.523% | 0.523364 | 0.020636 | 56.91% |
| L5 | -0.676% | 0.539900 | 0.007756 | 53.35% | -0.686% | 0.539065 | 0.014025 | 52.54% |
| L6 | 0.142% | 0.547429 | 0.004934 | 52.43% | 0.139% | 0.545652 | 0.002103 | 52.02% |
| L7 | 1.046% | 0.544309 | -0.008967 | 45.72% | 1.042% | 0.543056 | -0.005700 | 46.42% |
| L8 | 2.188% | 0.532553 | -0.018328 | 44.79% | 2.180% | 0.530526 | -0.013021 | 44.24% |
| L9 | 3.956% | 0.508423 | -0.030878 | 39.83% | 3.941% | 0.508553 | -0.037458 | 36.97% |
| L10 | 9.398% | 0.452514 | -0.115296 | 19.81% | 9.325% | 0.451821 | -0.105672 | 20.04% |

该诊断直接回答“模型是否给最高实际收益组更高分”。Pred rank 若在中间层达峰、
随后在 L10 回落，且层内 IC 在高收益层转负，就表示模型对最强赢家存在顶部饱和或
局部反转；这与全横截面 Rank IC 为正并不矛盾。

## 6. 时序有效性诊断

扰动只用于解释模型是否使用历史，不参与模型选择。`current_only` 仅保留当前日；
`shuffle_history` 打乱前 19 日但保持当前日不变；`mask_earliest_10` 遮蔽最早 10 日。

| Perturbation | Legacy IC | Exec IC | Legacy delta | Exec delta |
|---|---|---|---|---|
| none | 0.065636 | 0.060770 | 0.000000 | 0.000000 |
| current_only | 0.046621 | 0.040454 | -0.019014 | -0.020315 |
| shuffle_history | 0.062178 | 0.057718 | -0.003457 | -0.003051 |
| mask_earliest_10 | 0.064961 | 0.060087 | -0.000674 | -0.000683 |

![Temporal perturbations](figures/temporal_perturbations.png)

## 7. Top30 / Bottom6 / 5D 回测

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

## 8. 升级门禁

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

## 9. 训练效率与资源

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

## 10. 数据与实验边界

- Fold 合同：6 年 train + 1 年 validation + 1 年 test，无 final refit。
- Checkpoint：对应 fold 的 validation Legacy Rank IC 最优。
- OOS：仅 2022-2025；不能据此推断更长周期稳定性。
- 5 日标签相邻日期重叠；未经 HAC 或区块 bootstrap 的普通 IID 显著性不作为证据。
- V2 日内特征版本保持 HOLD，未被间接读取。
- 历史序列不足 20 日时使用实际长度，不前向填充、不跨股票、不使用未来数据。

## 11. 审计索引

本报告附带 `28` 个小型关键原始文件的快照与 SHA256：

- [原始证据索引](raw/artifact_index.csv)
- [冻结训练方案](raw/plan.md)
- [冻结实验矩阵](raw/experiment_matrix.csv)
- [架构选型记录](raw/architecture_selection.json)
- [总体模型指标](raw/model_summary.csv)
- [逐 shard 训练诊断](raw/training_diagnostics.csv)
- [逐 shard 完整性清单](raw/training_shard_integrity.csv)
- [V1 十层分层原始指标](raw/mlp_v1_decile_metrics.csv)
- [LSTM 十层分层原始指标](raw/lstm_decile_metrics.csv)
- [GRU 十层分层原始指标](raw/gru_decile_metrics.csv)
- [V1 实际收益分层汇总](raw/mlp_v1_actual_return_decile_metrics.csv)
- [LSTM 实际收益分层汇总](raw/lstm_actual_return_decile_metrics.csv)
- [GRU 实际收益分层汇总](raw/gru_actual_return_decile_metrics.csv)
- [时序扰动汇总](raw/perturbation_summary.csv)
- [回测汇总](raw/backtest_summary.json)
- [正式训练控制器记录](raw/formal_controller_manifest.json)

大体积 checkpoint、逐行 prediction 和回测持仓明细保留在远端正式输出目录，
未复制进报告目录；其来源路径记录在原始证据索引中。
