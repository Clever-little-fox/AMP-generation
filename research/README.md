# 可选研究

本目录保留主线之外的基线、模型对照和活性预测实验。

| 路径 | 内容 |
|---|---|
| `modules/` | GRU/CVAE 及基线训练 |
| `scripts/` | 多架构训练、评分器、消融、MIC/HC50 回归 |
| `outputs/` | 本地研究权重及结果，Git 忽略 |
| `run.py` | 研究命令分发 |

```powershell
python research/run.py train-baseline --help
python research/run.py train-variants --help
python research/run.py train-scorer --help
python research/run.py assay-summary
python research/run.py assay-compare --source research/outputs/assay_predictors_v1 --candidates research/outputs/assay_predictors_v1/scored_candidates.csv --out research/outputs/new_assay_comparison
```

研究代码共用主包的数据、特征和绘图工具。局部特征定义位于 scripts/descriptor_features.py；全局条件调用 amp_generation.descriptors。

历史结果中的 experiments/outputs/sequence_scorer_v1、assay_predictors_v1 和 assay_predictors_v2 现位于 research/outputs/。核验旧输入哈希时使用新位置。部分历史消融所需权重或模板已清理，具体实验口径见开发报告。当前运行验证状态见根 README。
