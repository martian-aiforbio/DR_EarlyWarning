# 真实数据双体液 AE 与 Flow Matching

这套代码用于从同一患者配对的血浆和玻璃体 NPX 蛋白组数据中学习共享潜空间，再用连续流匹配（Continuous Flow Matching, CFM）建模 Non-DM → Non-DR → PDR 的队列级状态迁移。

## 代码入口

| 文件 | 用途 |
| --- | --- |
| `dr_trajectory/train_optimal_ae.py` | 读取配对蛋白组，拟合训练集预处理，训练 16 维双体液自编码器（AE）并导出权重 |
| `train_flow_matching.py` | 冻结 AE，训练两段 Sinkhorn 软配对 CFM，执行 RK4 积分并评估留出集 |

## 数据接口

将获准使用的数据放在本地目录，并通过 `--data-dir` 和 `--test-split` 传入。

- `Plasma_proteomics.xlsx` 和 `Vitreous_proteomics.xlsx` 为原 Olink 导出格式。Excel 第 4 行为 assay 名称，从第 8 行起为样本。第一列为样本 ID。两种体液须有相同顺序的 1,196 个蛋白特征。
- `clinical_data 疾病分组(1).csv` 需有 `SubjectID`、`Group`、`SampleID_plasma` 和 `SampleID_vh` 列。AE 入口使用 `Non_DM`、`Non_DR` 和 `PDR` 作为源表分组值。配对队列中患者和两种体液各自的样本 ID 均唯一。
- 留出表需有 `patient_id,label` 两列，标签为 `Non-DM`、`Non-DR` 或 `PDR`。AE 和 Flow Matching 共用同一份划分。训练与留出部分均须覆盖三个阶段。

仓库发布范围为代码和文档。原始数据、患者 ID 与划分文件、模型权重、预处理参数、预测和运行结果由本地管理。

## 运行

在仓库根目录执行。建议使用 Python 3.11+ 的独立环境。

```bash
python -m pip install -r requirements.txt

python dr_trajectory/train_optimal_ae.py \
  --data-dir /path/to/data \
  --test-split /path/to/test.csv \
  --output-dir runs/ae

python train_flow_matching.py \
  --data-dir /path/to/data \
  --test-split /path/to/test.csv \
  --ae-checkpoint runs/ae/ae_seed42.pt \
  --output-dir runs/flow
```

AE 默认使用标准化重建损失，导出 seed 42、43、44 的权重与训练集预处理参数。Flow Matching 使用 seed 42 的 AE，并默认从权重同目录读取 `preprocessing.npz`。本版主线沿用 τ=0.5 和全程 RK4 50 步。τ=0.4 是另行实验中的候选值，主线仍使用原始时间设置。

Flow Matching 输出速度场权重、分布对比表、轨迹图和运行配置。评估包括潜空间与两种体液 NPX 的最大均值差异（MMD）和能量距离（Energy Distance）。积分时间表示模型内相对伪时间，评估目标为横断面队列级分布。
