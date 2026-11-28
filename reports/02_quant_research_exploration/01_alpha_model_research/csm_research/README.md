# CSM Research Index

该目录集中存放 CSM-V1、CSM-V2 与 CSM-MLP 的报告、基线、数据合同、样本和历史
修订。`scripts/quant_research` 下的训练与分析源码保持原位，避免改变 Python import
和远端运行入口。

## 目录

| 目录 | 内容 |
|---|---|
| `01_overview/` | CSM-V1 总览报告及图表 |
| `02_debug_and_samples/` | Seed/prediction debug 与 20 股票全链路样本 |
| `03_data_contract/` | CSM-MLP-DATA-V1 数据合同、技术方案与抽样验收 |
| `04_model_versions/` | CSM-V2 audited-337 评测及 CSM-MLP-V2 候选数据处理 |
| `05_mlp_baseline/` | CSM-MLP-V1 corrected 训练目录与当前冻结 baseline |
| `06_archives/` | CSM-MLP baseline 文档历史修订 |
| `07_ensembles/` | CSM-V1 XGB 与 CSM-MLP-V1 的固定权重 ensemble 评估 |

## 当前入口

- [CSM-V1 总览](01_overview/CSM-V1.md)
- [CSM-MLP 数据合同](03_data_contract/csm_mlp_v1_data_technical_design_20261124/CSM-MLP-V1_数据工程技术方案.md)
- [CSM-V2 评测](04_model_versions/csm_v2_audited337_20261123/CSM-V2_训练评测报告.md)
- [CSM-V3 LSTM / GRU 训练方案（V1 数据）](04_model_versions/csm_v3_lstm_gru_plan_20261128/CSM-V3_LSTM_GRU_训练方案.md)
- [CSM-V3 LSTM / GRU 最终报告](04_model_versions/csm_v3_lstm_gru_results_20261128/CSM-V3_LSTM_GRU_最终报告.md)
- [CSM-MLP-V2 候选数据 HOLD 状态](04_model_versions/csm_mlp_v2_intraday_data_20261127/HOLD_STATUS.md)
- [CSM-MLP-V2 日内候选特征数据报告（HOLD）](04_model_versions/csm_mlp_v2_intraday_data_20261127/CSM-MLP-V2_日内特征数据报告.md)
- [CSM-MLP-V2 分钟数据合理性审计](04_model_versions/csm_mlp_v2_intraday_data_20261127/CSM-MLP-V2_分钟数据合理性审计.md)
- [A 股分钟 OHLCV 基础交易规则全量审计](04_model_versions/a_share_minute_price_limit_audit_20261128/A股分钟OHLCV基础交易规则全量审计报告.md)
- [分钟聚合 OHLCV 与日线差异根因分析](04_model_versions/a_share_minute_price_limit_audit_20261128/OHLCV差异幅度与根因分析.md)
- [CSM-MLP-V2 最终特征抽样工作簿](04_model_versions/csm_mlp_v2_intraday_data_20261127/CSM-MLP-V2_最终特征抽样.xlsx)
- [CSM-MLP 当前 baseline](05_mlp_baseline/csm_mlp_v1_baseline_20261126/BASELINE_CURRENT.md)
- [CSM-MLP 正式报告](05_mlp_baseline/csm_mlp_v1_baseline_20261126/CSM-MLP-V1_训练评估报告.md)
- [XGB + MLP Ensemble 评估](07_ensembles/csm_v1_xgb_csm_mlp_v1_ensemble_20261127/CSM-XGB-MLP-ENSEMBLE_评估报告.md)
- [CSM 源码与测试索引](SOURCE_INDEX.md)

## 兼容路径

迁移前的顶层 CSM 路径保留为相对 symlink。真实文件只存在于本目录；symlink 用于
兼容历史文档、冻结 manifest、用户书签和既有脚本，不形成重复存储。
