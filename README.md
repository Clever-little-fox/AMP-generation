# 抗菌肽序列恢复与固定主干改造

两层小型 Transformer 使用 13 维条件预测遮盖位点，联合约束搜索用于精确性质辅助的重构；固定主干改造按性质目标生成候选。

| 随机遮盖约 30% | 逐肽整条恢复 |
|---|---:|
| 仅上下文 | 4/516，0.78% |
| 可见序列代理条件 | 6/516，1.16% |
| 完整答案描述符＋联合搜索 | 439/516，85.08% |

前两组不使用完整答案性质。精确条件重构与上下文恢复的差异、三种遮盖及分子量/比例消融见[实验报告](reports/实验报告.md)。数据与可用实验条件见[数据说明](reports/数据说明.md)。

## 安装

```powershell
conda activate AIDD
python -m pip install -e .
```

Python 3.10 及以上。已验证环境为 Python 3.14.6、PyTorch 2.11.0+cu128、NumPy 2.4.6、Matplotlib 3.10.9。数据和权重单独准备，默认路径为 `data/processed/dbaasp_split_v2/` 与 `experiments/outputs/descriptor_v3_global/best.pt`。

## 运行

从项目根目录执行，每次运行使用新的输出目录。

```powershell
# 校验现有 v2 并重训
python run_pipeline.py retrain --out experiments/outputs/retrain_run
# 查看计划
python run_pipeline.py retrain --out experiments/outputs/retrain_run --dry-run
# 从原始详情构建后重训
python run_pipeline.py retrain --raw data/raw/dbaasp/details --out experiments/outputs/retrain_fresh
# 重训后评价三种遮盖
python run_pipeline.py retrain --out experiments/outputs/retrain_final --evaluate-test
# 使用现有权重评价
python run_pipeline.py reconstruct --checkpoint experiments/outputs/descriptor_v3_global/best.pt --out experiments/outputs/new_test
python run_pipeline.py reconstruct-summary --out experiments/outputs/new_test
# 固定主干性质改造
python run_pipeline.py edit --split val --limit 516 --checkpoint experiments/outputs/descriptor_v3_global/best.pt --out experiments/outputs/new_edit
python run_pipeline.py edit-summary --out experiments/outputs/new_edit
# 描述符绘图
python run_pipeline.py data-plot --out data/outputs/descriptor_plots
# 测试
python -m unittest discover -s tests -v
```

重训默认 40 epochs、batch=64、lr=0.001、AdamW 和 cosine 调度。`--evaluate-test` 追加测试与汇总，`--nearest` 增加全量近邻审计。日志、指标和新权重保存在运行目录。

## 项目结构

| 路径 | 内容 |
|---|---|
| `src/amp_generation/` | 数据、描述符、采样与绘图样式 |
| `scripts/` | 训练、搜索、恢复和改造 |
| `scripts/data/` | 数据下载、解析、构建与校验 |
| `research/` | 答案信息消融与原始字段审计 |
| `tests/` | 数据构建、条件隔离与重训测试 |
| `configs/` | 描述符公式 |
| `docs/reference/` | 任务书与开发随笔 |
| `reports/` | 两份报告、结果表与图 |

模型使用统一的 13 维 `FEATURES`、`describe()`、`standardize()` 和 `condition_scaler`。基础表的 11 维接口以 `_base` 区分。

Git 忽略原始数据、训练表、权重、运行输出和缓存。v2 为默认数据；冻结划分重建依赖保留的 v1 CSV，从零构建使用原始详情。详见[数据工具](scripts/data/README.md)与[研究命令](research/README.md)。
