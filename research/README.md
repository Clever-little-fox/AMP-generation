# 条件消融与字段审计

本目录保留两项研究：答案信息对恢复率的贡献，以及原始 detail 中实验条件的来源和覆盖率。

```powershell
# 五组从头训练，与冻结完整条件模型比较
python research/run.py answer-information --out research/outputs/ablation_run --epochs 40
# 汇总配对区间，写入该运行目录
python research/run.py answer-information-summary --out research/outputs/ablation_run
# 扫描全部原始详情并按 v2 划分统计
python research/run.py detail-provenance --out research/outputs/detail_audit
```

消融训练和测试使用相同条件处理，候选生成预算为概率 beam=1,024。无答案两组只用可见序列与已知长度，其余组按保留的精确条件排序。

每个消融运行保存 `results.json`（协议、统计与配对区间）、`predictions.csv`、`summary.csv`、图表及模型训练产物。汇总生成本地 `summary.md`，正式报告单独维护。

字段审计保存三张覆盖/分类 CSV 和一份 `audit.json`，不另导出原始详情副本。报告只收录正式结果表和图，运行记录统一写入 `research/outputs/`。

当前已完成的消融位于 `outputs/answer_information_v1/`，保留上下文基线权重及各组预测；审计位于 `outputs/detail_audit/`。结果见[实验报告](../reports/实验报告.md)，字段判定见[数据说明](../reports/数据说明.md)。
