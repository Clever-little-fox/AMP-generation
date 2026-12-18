# 数据工具

默认数据为 v2。所有命令从项目根目录通过 run_pipeline.py 调用。

| 命令 | 功能 |
|---|---|
| `data-fetch` | 下载 DBAASP 列表分页 |
| `data-audit` | 审计列表并生成候选表 |
| `data-download` | 续传下载详情 |
| `data-parse` | 将详情展开为序列与实验中间表 |
| `data-build` | 从原始详情创建新数据集 |
| `data-rebuild` | 根据 v1 冻结成员表扩充重建 v2 |
| `data-check` | 检查划分与标准化，--nearest 增加精确近邻检查 |
| `data-verify` | 用独立公式复核保存的 11 项基础描述符 |
| `data-plot` | 绘制完整 13 维条件的分布和相关性 |

```powershell
python run_pipeline.py data-parse
python run_pipeline.py data-build --out data/processed/dbaasp_fresh --seed 42
python run_pipeline.py data-rebuild --out data/processed/rebuilt_v2
python run_pipeline.py data-check --out reports/data_audit/v2_check
python run_pipeline.py data-verify --split all --out reports/data_audit/v2_descriptors.json
python run_pipeline.py data-plot --split train --out reports/figures/v2_train
```

绘图和数值校验支持 --data-dir 和 --split train|val|test|all，默认训练集。绘图从序列计算当前 13 维条件，输出分布图、相关性图、相关性 CSV 和样本清单；常量特征的相关性标为 N/A。图中标签使用英文，字体和导出样式由 amp_generation.plotting 设置。

## 从零构建

默认输入为 data/raw/dbaasp/details/，可通过 --raw 指定。筛选自由末端、无记录修饰或交联的 8–50 位标准线性单体，按完整序列去重并记录代表 ID。相似性图的完整连通分量分入同一集合，默认比例 0.8/0.1/0.1、相似度阈值 0.8、种子 42；实际比例受分量大小影响。

输出包含原始及标准化 train/val/test 表、成员清单、逐条审计、训练集 scaler 和构建摘要。基础表保存 11 项特征，模型训练计算完整 13 维条件并保存统一 scaler。输出采用新目录。

## 冻结划分重建

`data-rebuild` 读取 v1 的 train/val/test.csv 与 split_manifest.csv，保持留出成员并扩充训练集。v1 只保留历史表。configs/descriptors_v1.json 中的 v1 表示公式版本。

数据入组用于序列重构，活性标签需按具体实验终点另行构建。当前运行验证状态与测试命令见根 README。
