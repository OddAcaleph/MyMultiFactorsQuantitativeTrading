# CSM Source And Test Index

CSM 源码继续保留在 `scripts/quant_research`，本文件提供统一入口。这样既完成主题
归档，又不改变现有 Python import、远端脚本路径和训练命令。

## 数据合同与构建

- [A 股分钟涨跌幅宽口径候选审计](../../../../scripts/quant_research/audit_a_share_minute_price_limits.py)
- [A 股分钟候选官方参考价复核](../../../../scripts/quant_research/review_a_share_minute_price_limit_candidates.py)
- [A 股分钟全量官方参考价与 OHLCV 审计](../../../../scripts/quant_research/audit_a_share_minute_official_reference.py)
- [CSM-MLP-V2 日内 sidecar 构建](../../../../scripts/quant_research/build_csm_mlp_v2_intraday_data.py)
- [CSM-MLP-V2 日内 sidecar 独立校验](../../../../scripts/quant_research/validate_csm_mlp_v2_intraday_data.py)
- [数据合同生成](../../../../scripts/quant_research/build_csm_mlp_v1_data_contract.py)
- [数据公共逻辑](../../../../scripts/quant_research/csm_mlp_data_common.py)
- [每日横截面变换与 Fold](../../../../scripts/quant_research/csm_mlp_data_daily.py)
- [数据构建 CLI](../../../../scripts/quant_research/build_csm_mlp_data.py)
- [每日数据构建 CLI](../../../../scripts/quant_research/build_csm_mlp_data_daily.py)
- [数据校验](../../../../scripts/quant_research/validate_csm_mlp_data_daily.py)
- [Dataset 校验入口](../../../../scripts/quant_research/validate_csm_mlp_dataset.py)

## 模型与训练

- [模型配置](../../../../scripts/quant_research/csm_mlp/config.py)
- [Tensor/Fold 数据读取](../../../../scripts/quant_research/csm_mlp/data.py)
- [MLP 结构](../../../../scripts/quant_research/csm_mlp/model.py)
- [训练器](../../../../scripts/quant_research/csm_mlp/trainer.py)
- [指标](../../../../scripts/quant_research/csm_mlp/metrics.py)
- [Fold Runner](../../../../scripts/quant_research/csm_mlp/runner.py)
- [单 Fold 训练入口](../../../../scripts/quant_research/train_csm_mlp.py)
- [并发 Controller](../../../../scripts/quant_research/run_csm_mlp_controller.py)
- [Worker 训练脚本](../../../../scripts/quant_research/run_csm_mlp_training_worker.sh)
- [Corrected 训练编排](../../../../scripts/quant_research/run_csm_mlp_corrected_training_worker.sh)
- [训练结果校验](../../../../scripts/quant_research/validate_csm_mlp_run.py)
- [CSM-V3 序列索引构建](../../../../scripts/quant_research/build_csm_rnn_sequence_index.py)
- [CSM-V3 LSTM / GRU 实现](../../../../scripts/quant_research/csm_rnn/)
- [CSM-V3 单 Fold 训练入口](../../../../scripts/quant_research/train_csm_rnn.py)
- [CSM-V3 GPU 分片控制器](../../../../scripts/quant_research/run_csm_rnn_shards.py)
- [CSM-V3 Worker 本地缓存准备](../../../../scripts/quant_research/prepare_csm_v3_worker_cache.sh)

## Ensemble、分析与回测

- [三 Seed Ensemble](../../../../scripts/quant_research/combine_csm_mlp_seeds.py)
- [CSM-V1 XGB + CSM-MLP-V1 固定权重 Ensemble](../../../../scripts/quant_research/analyze_csm_xgb_mlp_ensemble.py)
- [Corrected 分析与图表](../../../../scripts/quant_research/analyze_csm_mlp_corrected_run.py)
- [Pure prediction 导出](../../../../scripts/quant_research/export_csm_mlp_pure_predictions.py)
- [Top30 Bottom6 回测](../../../../scripts/quant_research/run_phase4_v4_topk_dropn_backtest.py)
- [回测分析](../../../../scripts/quant_research/analyze_csm_mlp_top30_drop6_backtest.py)
- [Corrected 后处理编排](../../../../scripts/quant_research/run_csm_mlp_corrected_postprocess.sh)
- [CSM-V3 结果汇总](../../../../scripts/quant_research/evaluate_csm_rnn_results.py)
- [CSM-V3 时序扰动分片](../../../../scripts/quant_research/evaluate_csm_rnn_perturbation_shard.py)
- [CSM-V3 时序扰动汇总](../../../../scripts/quant_research/aggregate_csm_rnn_perturbations.py)

## 报告与冻结

- [正式报告生成器](../../../../scripts/quant_research/build_csm_mlp_corrected_report.py)
- [CSM-V3 最终报告生成器](../../../../scripts/quant_research/build_csm_v3_final_report.py)
- [数据/模型架构图](../../../../scripts/quant_research/render_csm_mlp_baseline_architecture.py)
- [CSM-V3 LSTM / GRU 训练方案](04_model_versions/csm_v3_lstm_gru_plan_20261128/CSM-V3_LSTM_GRU_训练方案.md)
- [CSM-V3 LSTM / GRU 最终报告](04_model_versions/csm_v3_lstm_gru_results_20261128/CSM-V3_LSTM_GRU_最终报告.md)
- [Baseline 冻结](../../../../scripts/quant_research/freeze_csm_mlp_baseline.py)
- [CSM-MLP-V2 候选数据 HOLD 归档](04_model_versions/csm_mlp_v2_intraday_data_20261127/HOLD_STATUS.md)
- [CSM 目录迁移](../../../../scripts/quant_research/organize_csm_reports.py)

## 测试

- [A 股分钟涨跌幅候选审计测试](../../../../scripts/quant_research/tests/test_a_share_minute_price_limits.py)
- [A 股分钟候选官方参考价复核测试](../../../../scripts/quant_research/tests/test_a_share_minute_price_limit_candidate_review.py)
- [A 股分钟全量官方参考价审计测试](../../../../scripts/quant_research/tests/test_a_share_minute_official_reference.py)
- [CSM-MLP-V2 日内数据测试](../../../../scripts/quant_research/tests/test_csm_mlp_v2_intraday_data.py)
- [数据测试](../../../../scripts/quant_research/tests/test_csm_mlp_data.py)
- [训练与分析测试](../../../../scripts/quant_research/tests/test_csm_mlp_training.py)
- [回测语义测试](../../../../scripts/quant_research/tests/test_topk_dropn_backtest.py)
- [XGB + MLP Ensemble 测试](../../../../scripts/quant_research/tests/test_csm_xgb_mlp_ensemble.py)
- [CSM-V3 序列与训练测试](../../../../scripts/quant_research/tests/test_csm_rnn_training.py)
