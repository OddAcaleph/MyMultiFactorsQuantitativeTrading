# CSM-V3 LSTM / GRU 训练方案

方案日期：2026-11-28
方案状态：`APPROVED_IN_PROGRESS`
数据版本：`CSM-MLP-DATA-V1`
研究目标：只替换模型结构，检验时序模型是否优于 CSM-MLP-V1

## 1. 结论摘要

V3 建议同时预注册两个模型：

1. `CSM-V3-LSTM`：单向单层 LSTM；
2. `CSM-V3-GRU`：单向单层 GRU。

两者都读取 CSM-MLP-V1 的 564 维日级输入，不使用 V2 日内候选数据，不增加
新的行情、基本面或标签特征。每个预测样本由单日 `[564]` 改为同一股票过去
`20` 个已观测交易日的 `[20, 564]` 序列，输出仍对应当前日的 5 日标签。

hidden size 只按 V1 MLP 参数量配平，不根据标签调优。回看长度按用户确认固定为
`20` 个已观测交易日，作为约一个交易月的工程基线；本轮不执行 `5 / 20 / 60`
内层调参，也不根据正式 OOS 结果修改长度。LSTM 和 GRU 均完整运行
`3 seeds × 4 folds`。

## 2. 不变项

以下合同与 CSM-MLP-V1 完全一致：

| 项目 | V3 固定值 |
|---|---|
| 数据集 | `CSM-MLP-DATA-V1` |
| Dataset manifest SHA256 | `6a10de933516e29027a04fe160371612701de02519301c6085c2f2dda44afd1d` |
| Transform policy hash | `7e91e0ad555c02302a6e965b2d0113f5beab51438c04c18f03cdd3747a3b7119` |
| Recommended feature hash | `a41ad6527a41046ce9a83cc570c241dc2c91371bdc8d90c47a55584861e07828` |
| 单日输入 | `564 = 321 continuous + 36 binary + 207 missing mask` |
| 标签 | `y = 2 × legacy_label_rank_5d - 1` |
| Loss | 日期等权 MSE |
| Fold | 6 年 train + 1 年 validation + 1 年 test |
| OOS test | 2022–2025 |
| Purge | 沿用 V1 的 `end_5d_date` 边界 |
| Seeds | `42 / 1042 / 10042` |
| Optimizer | AdamW |
| LR / min LR | `3e-4 / 3e-5` |
| Weight decay | `1e-4` |
| Warmup / schedule | 前 5% steps warmup，之后 cosine decay |
| Gradient clip | `1.0` |
| Precision | BF16 |
| Early stopping | min 5 epochs，patience 8，IC improvement `1e-4` |
| Max epochs | 50 |
| Checkpoint | validation Legacy daily Rank IC 最优 |
| Test prediction | 直接使用 validation-best checkpoint |
| Ensemble | 三 seed raw prediction 等权平均 |

这里需要区分两版历史合同：

- 最初训练曾使用 `5 train + 1 validation + 1 test`，并做 final refit；
- 该结果后来被认定为错误 Fold 历史版，只保留审计；
- 2026-11-26 冻结的当前 V1 baseline 已修正为
  `6 train + 1 validation + 1 test`，V3 必须沿用这一正式口径才能公平比较。

V1 MLP 的冻结结果作为唯一基准，不重新训练、不修改：

| 指标 | V1 baseline |
|---|---:|
| Legacy Rank IC | 0.067594 |
| Executable Rank IC | 0.062038 |
| Legacy ICIR | 0.505329 |
| Executable ICIR | 0.463411 |
| Legacy L10-L1 rank | 0.063439 |
| Executable L10-L1 rank | 0.057333 |

## 3. 序列合同

### 3.1 序列定义

对当前预测行 `(stock, date=t)`，固定长度 `L = 20`：

```text
X_t = [x_(t-L+1), ..., x_(t-1), x_t]
shape = [L, 564]
```

- 序列只包含同一股票；
- 按 timestamp 严格升序；
- 当前日 `t` 包含在最后一个 timestep；
- 所有 timestep 日期必须 `<= t`；
- 不读取 `t` 之后的特征或标签；
- 标签仍只取当前输出行的 `legacy_label_rank_5d`；
- 序列历史允许来自较早 split，因为它只是当时已知特征，不引入未来标签；
- 当前输出行的 train/validation/test 归属和 purge 选择完全沿用 V1。

### 3.2 停牌、上市初期与缺历史

主实验使用“过去 L 个已观测股票日”，不前向填充缺失证券日，不生成虚构价格：

- 上市初期不足 L 个观测日：左侧零 padding，并记录有效长度；
- 停牌期间没有新 timestep；复牌后继续使用最近的历史观测；
- `sequence_length` 只控制 recurrent state，不作为新的经济特征；
- 保存相邻观测的市场交易日间隔分布，用于审计停牌造成的不规则时间跨度；
- validation/test 保留与 V1 完全相同的输出行，不因历史不足删除样本。

该定义属于 V1 张量的索引重排，不新增数据源。其限制是 LSTM/GRU 学到的是
“观测事件序列”，不是严格等间隔的市场日序列；报告必须单独披露长停牌样本表现。

### 3.3 存储方式

禁止物化完整序列 float32 张量。即使 `L=20`，对象也约 94 GB。

建议只生成：

- `sequence_row_indices`: `int32 [N, 20]`，约 160 MiB；
- `sequence_lengths`: `uint8 [N]`；
- 每年独立 manifest、hash 和 `_SUCCESS.json`；
- 训练时按 batch 从现有 V1 memmap gather。

索引构建按年度分片，跨年序列允许只读上一年度尾部；每个年度写独立目录，失败
分片不能被视为成功。

## 4. 模型结构

### 4.1 CSM-V3-LSTM

```text
[B, L, 564]
-> 1-layer unidirectional LSTM, hidden=152
-> last valid hidden state
-> Linear 152→128
-> LayerNorm 128
-> GELU
-> Dropout 0.10
-> Linear 128→1
```

预计参数量：`456,513`，相对 V1 MLP `455,425` 增加约 `0.24%`。

hidden `152` 的依据只是参数量配平：

```text
LSTM = 4 × h × (input + h + 2)
head = Linear(h,128) + LayerNorm(128) + Linear(128,1)
h=152 -> 456,513 parameters
```

它不是通过历史标签或 IC 搜索得到的最优 hidden size。

### 4.2 CSM-V3-GRU

```text
[B, L, 564]
-> 1-layer unidirectional GRU, hidden=192
-> last valid hidden state
-> Linear 192→128
-> LayerNorm 128
-> GELU
-> Dropout 0.10
-> Linear 128→1
```

预计参数量：`461,697`，相对 V1 MLP 增加约 `1.38%`。

hidden `192` 同样只用于参数量配平：

```text
GRU = 3 × h × (input + h + 2)
head = Linear(h,128) + LayerNorm(128) + Linear(128,1)
h=192 -> 461,697 parameters
```

LSTM 与 GRU 的 hidden 不相同，是为了让两者都接近 V1 的 455,425 参数，而不是
让 hidden 维度表面一致、实际容量相差约 4/3。

### 4.3 结构边界

- 不使用 bidirectional RNN；
- 不使用 attention、Transformer、CNN、残差 MLP 或 current-day bypass；
- 不使用 stateful 跨 batch hidden state；
- hidden/cell state 每条样本序列独立初始化；
- recurrent layer 只设 1 层，dropout 仅用于输出 head；
- 不改变输出激活，最终分数仍为无界标量。

这些限制用于确保本轮只回答“基础 LSTM/GRU 是否比 MLP 更适合 V1 数据”。

## 5. Batch 与显存方案

V1 的逻辑 batch 是 `16 dates × 最多 500 stocks/date`。直接加载长序列会
显著放大显存，因此 V3 保持相同日期采样和每日期股票采样，但拆成 GPU microbatch：

| 项目 | 方案 |
|---|---|
| 逻辑 batch | 16 dates，最多 500 rows/date |
| GPU microbatch | 每日期最多 `500 rows`，日期间做梯度累积 |
| Gradient accumulation | 累积到完整逻辑 batch 后 optimizer step |
| Loss | 先逐日 MSE，再对逻辑 batch 内日期等权 |
| Prediction | `4096 rows/batch`，目标峰值显存低于设备容量 85% |

必须验证 microbatch 拆分后的 loss 和单步梯度与未拆分小样本实现一致，最大误差
阈值为 `1e-6`。若数值不一致，不进入正式训练。

2026-11-28 smoke 后冻结的工程参数为：

- `micro_rows=500`，与每日期最大抽样行数一致；
- `predict_batch_size=4096`；
- 12 年输入张量在 worker `/dev/shm` 建立只读、哈希不变的本地缓存；
- 各进程使用共享 memmap，不再分别把 12 年张量复制到进程内存；
- 最终 smoke 的单 shard wall time 为 `211–214s`，相对 256-row smoke 的
  `577–579s` 缩短约 63%；
- 峰值训练显存为 `0.119–0.128 GiB`，低于 95.59 GiB 设备容量的 1%。

以上调整只改变 I/O 与等价微批执行，不改变逻辑 batch、逐日等权 loss、样本、
模型参数或 optimizer step 次数。

## 6. 实验矩阵

固定长度和正式配置见 [experiment_matrix.csv](experiment_matrix.csv)。

### 6.1 回看长度冻结

20 日是“约一个交易月”的工程基线，并非通过历史标签、IC 或 OOS 搜索得到。
用户已明确批准先以 20 日为基线，因此本轮：

- LSTM 与 GRU 的 `sequence_length` 均固定为 `20`；
- 删除原计划的 12 个 inner-tuning shard；
- 正式训练前只做工程 smoke，不做长度选择；
- 2022–2025 validation/test 指标不得用于回头调整长度；
- 若未来比较其他长度，必须作为独立的新版本预注册，不能混入本轮结论。

### 6.2 工程 smoke

| 模型 | Seed | Fold | Epoch | 目的 |
|---|---:|---:|---:|---|
| LSTM | 42 | 2022、2025 | 2 | 使用固定 L=20 验证显存和跨年序列 |
| GRU | 42 | 2022、2025 | 2 | 同上 |

Smoke 必须通过：

- CUDA-only 防护；
- sequence key、row order、target 与 V1 完全一致；
- 无非 finite prediction/loss/gradient；
- GPU 峰值显存低于 85%；
- 两个 epoch 均能完整 train、validation、checkpoint、resume；
- validation/test prediction 行数与 V1 对应 fold 一致。

### 6.3 正式训练

| 模型 | Seeds | Test folds | 正式 shard |
|---|---|---|---:|
| LSTM | 42 / 1042 / 10042 | 2022 / 2023 / 2024 / 2025 | 12 |
| GRU | 42 / 1042 / 10042 | 2022 / 2023 / 2024 / 2025 | 12 |
| **合计** | - | - | **24** |

每个 `(model, seed, test_year)` 使用独立输出目录、日志、manifest、checkpoint 和
原子 `_SUCCESS.json`。已完成且 hash 一致的 shard 必须跳过。

## 7. 模型选择与防止事后选择

1. LSTM 与 GRU 的 hidden/head 由参数量预算固定；序列长度按用户决策预先冻结
   为 20，不读取任何 validation/OOS 指标选择长度。
2. 不根据 2022–2025 test 标签修改 hidden size、序列长度、dropout 或 loss。
3. 每个 shard 的 epoch 只由对应 validation Legacy Rank IC 选择。
4. 正式 LSTM 与 GRU 的架构排序先看 12 个 shard 的 validation 汇总：
   - 主指标：mean validation Legacy Rank IC；
   - 次指标：mean validation Executable Rank IC；
   - tie-breaker：validation Smooth L1 与训练成本。
5. OOS test 用于验证预注册模型，不用于追加变体或回头调参。
6. 即使某个模型 OOS 更高，也不自动替换 V1 baseline；必须通过下述升级门禁并
   由用户明确批准。

## 8. 评价矩阵

### 8.1 与 V1 完全一致的指标

- Legacy / Executable daily Rank IC；
- Rank IC std、ICIR、win rate；
- Pearson IC；
- prediction mean/std/min/max；
- daily-cosine-similarity / distance；
- 十层 Pred Rank、层内 Rank IC、实际收益；
- L10-L1；
- 逐年指标和 validation-to-test gap；
- 三 seed 预测相关性及 ensemble uplift；
- Top30/Drop6/5d 标准成本回测。

### 8.2 新增时序诊断

- 按有效 sequence length 分组的 IC；
- 按相邻观测最大 gap 分组的 IC；
- 上市初期、复牌样本与普通样本对比；
- hidden-state 范数和 gate 饱和率；
- sequence timestep 扰动：
  - 只保留当前日；
  - 打乱历史 timestep，但保持当前日不变；
  - 遮蔽最早 10 日。

扰动实验只用于证明模型是否真正使用历史信息，不参与模型选择。

## 9. 升级门禁

V3 只有同时满足以下条件，才可申请替换 V1 baseline：

| 门禁 | 要求 |
|---|---|
| Legacy Rank IC | 至少 `0.069594`，即高于 V1 `0.002` |
| Executable Rank IC | 至少 `0.064038`，即高于 V1 `0.002` |
| Legacy ICIR | 不低于 `0.505329` |
| Executable ICIR | 不低于 `0.463411` |
| 年度稳定性 | 至少 3/4 年 Legacy 与 Exec 同时不低于 V1 |
| 尾部风险 | 任一年 Rank IC 不得低于 V1 同年超过 `0.003` |
| 分层 | L10-L1 不下降，高分层饱和/反转不恶化 |
| 回测 | 标准成本下 Sharpe 不下降，最大回撤不恶化 |
| Seed 稳定性 | 三 seed 全部完成，无单 seed 驱动整体提升 |
| 时序有效性 | 历史打乱后性能显著回落，证明不是仅使用当前日 |
| 工程成本 | 单样本推理和训练成本可接受，且无显存不稳定 |

若只提升 pooled IC、但 ICIR、年度稳定性或回测退化，则保留为研究模型，不升级
baseline。

## 10. 计算资源

### 10.1 非训练阶段

序列索引构建使用高核 CPU-only worker：

- Arnold user group：`ecom_ai_platform`；
- 按年度 11 个非重叠 shard 并发；
- 输出独立目录和 manifest；
- 只在开发机做小样本 smoke，不跑全量构建。

### 10.2 训练阶段

训练必须使用 GPU worker，不默认回退 CPU：

- 优先使用已连接 GPU worker；
- 无可用 worker 时，在 `ecom_ai_platform` 下申请 GPU；
- 一张 GPU 同时只运行一个正式训练 shard；
- 多卡时按 `(model, seed, fold)` 分配，一卡一进程；
- GPU 申请失败时暂停并报告，不使用开发机 CPU 继续训练。

实验记录必须包含 worker 类型、worker ID、GPU 型号、并发、shard、输入输出路径、
命令、feature hash、sequence contract hash、target、loss 和 seed。

## 11. 产物目录

建议目录：

```text
reports/.../csm_research/04_model_versions/
  csm_v3_lstm_gru_v1data_20261128/
    PLAN.md
    EXPERIMENT_MANIFEST.json
    sequence_contract/
    smoke/
    lstm/
      seed=42/fold=2022/
    gru/
      seed=42/fold=2022/
    ensembles/
    evaluation/
    figures/
    FINAL_REPORT.md
```

远端训练输出必须使用新目录，不覆盖 V1 baseline，也不复用 V2 HOLD 目录。

## 12. 实施顺序

1. 冻结本方案和实验矩阵；
2. 实现 sequence index builder、sequence batcher、LSTM 和 GRU；
3. 增加序列边界、跨年、purge、padding、梯度累积和参数量测试；
4. CPU-only worker 构建年度序列索引；
5. GPU 运行 4 个 L=20 smoke shard；
6. smoke 验收后冻结配置 hash；
7. 运行 24 个正式 shard；
8. 分模型生成三 seed ensemble；
9. 使用与 V1 完全一致的评估和回测；
10. 运行时序扰动诊断；
11. 输出 V1 MLP / V3 LSTM / V3 GRU 三方报告；
12. 按预注册升级门禁决定 `REJECT / RESEARCH_ONLY / BASELINE_CANDIDATE`。

## 13. 预期与风险

LSTM/GRU 可能捕捉单日截面特征在多个交易日之间的状态迁移，尤其是趋势持续、
反转和风险累积；但提升并不确定：

- V1 已包含多个 5/20/60 日历史统计，时序信息可能高度重复；
- 564 维横截面标准化输入逐日语义稳定，但绝对值路径可能噪声较大；
- 长停牌造成观测间隔不规则；
- recurrent 计算成本显著高于 MLP；
- 如果扰动历史后性能不变，说明 RNN 实际退化为当前日非线性模型。

因此本轮重点不是追求复杂结构，而是用严格公平实验判断“V1 特征序列是否存在
可被基础 recurrent 模型利用的增量信息”。
