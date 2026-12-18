# 抗菌肽条件重构与固定主干改造

使用 13 维条件小 Transformer 恢复多肽遮盖位点，并通过联合描述符约束搜索和两位交换优化候选。模型为两层、d=64、4 个注意力头、FFN=128、dropout=0.2。

现有冻结测试在约 30% 随机遮盖下，首选整条恢复为 439/516（85.1%）。该成绩使用原序列的精确描述符；性质区间改造另按达标候选评价。详细口径见[开发报告](reports/项目整理与开发报告.md)。

## 安装

Python 3.10 及以上。在现有 Conda 环境中安装项目：

```powershell
conda activate AIDD
python -m pip install -e .
# 使用研究回归器时安装可选依赖
python -m pip install -e ".[research]"
```

数据和预训练权重单独准备，默认位置为 `data/processed/dbaasp_split_v2/` 和 `experiments/outputs/descriptor_v3_global/best.pt`。已有数据的校验和从原始详情构建的步骤见[数据工具说明](scripts/data/README.md)。

## 常用命令

从项目根目录运行，输出目录使用新路径。

```powershell
# 一键校验并重训
python run_pipeline.py retrain --out experiments/outputs/retrain_run
# 查看执行计划
python run_pipeline.py retrain --out experiments/outputs/retrain_run --dry-run
# 从原始详情构建新划分后重训
python run_pipeline.py retrain --raw data/raw/dbaasp/details --out experiments/outputs/retrain_fresh
# 重训后追加冻结测试
python run_pipeline.py retrain --out experiments/outputs/retrain_final --evaluate-test

# 使用已有权重评价三种遮盖
python run_pipeline.py reconstruct --checkpoint experiments/outputs/descriptor_v3_global/best.pt --out experiments/outputs/new_test
# 固定主干性质区间改造
python run_pipeline.py edit --split val --limit 516 --checkpoint experiments/outputs/descriptor_v3_global/best.pt --out experiments/outputs/new_edit
python run_pipeline.py edit-summary --out experiments/outputs/new_edit
# 13 维条件分布与相关性
python run_pipeline.py data-plot --out reports/figures/v2_train
# 合成样本和兼容性测试
python -m unittest discover -s tests
```

重训依次执行划分/标准化检查、训练表数值校验和模型训练；`--evaluate-test` 增加测试及汇总，`--nearest` 增加完整近邻审计。默认 40 epochs、batch 64、lr=0.001，使用 AdamW 和 cosine 调度。日志、状态与新权重保存在本次输出目录。

## 特征与目录

`amp_generation.descriptors` 提供 13 维 `FEATURES`、`describe()` 和 `standardize()`。新训练保存统一的 `condition_scaler`；旧权重通过 `condition_scaler()` 合并原有两组参数。基础表兼容函数使用 `_base` 后缀。

| 路径 | 内容 |
|---|---|
| `src/amp_generation/` | 数据、特征、采样与共享绘图样式 |
| `scripts/` | 主线模型、训练、搜索和评价入口 |
| `scripts/data/` | 下载、解析、构建和数据检查 |
| `tests/` | 数据构建、重训计划及特征兼容测试 |
| `research/` | 基线、评分器、消融和活性回归研究 |
| `configs/` | 特征公式与尺度说明 |
| `docs/reference/` | 任务书与开发随笔 |
| `reports/` | 开发过程、评价结果与数据质量记录 |

[研究区说明](research/README.md) · [历史实验过程](reports/抗菌肽条件重构开发与实验回顾.md)

代码注释和说明字符串使用中文，绘图文字使用英文。图表共用 DejaVu Sans 字体、项目配色及 180 DPI 导出设置。

## 数据与验证状态

Git 忽略数据、权重、实验输出、缓存及本地配置。v2 是当前默认数据；`data-build` 创建新划分，`data-rebuild` 依赖保留的 v1 CSV 恢复历史留出成员。新划分需重新训练和评价。

2026-12-17 已在 AIDD（Python 3.14.6、PyTorch 2.11.0+cu128）完成 9 项测试、全代码编译、26 个命令入口检查、数据校验、CUDA 短训练及绘图。三种遮盖共 1,525 个模板的预测与整理前逐项一致，随机遮盖首选整条恢复仍为 439/516（85.1%）。运行记录见[开发报告](reports/项目整理与开发报告.md#aidd-运行复核2026-12-17)。
