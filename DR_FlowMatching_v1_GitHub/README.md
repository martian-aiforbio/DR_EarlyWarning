# 糖网双体液代谢组轨迹 · Flow Matching 第一版

使用同一受试者的玻璃体液和血浆代谢峰训练双体液自编码器，再在低维表征上学习两个队列之间的连续移动，最后解码回两种体液的代谢峰空间。

## 文件

| 文件 | 用途 |
|---|---|
| prepare_data.py | 读取本地 Excel，按住院号、核对姓名和组别匹配两种体液，生成训练输入 |
| train.py | 数据划分、预处理、自编码器训练、Flow Matching、Sinkhorn 微调、评估和轨迹导出 |
| requirements.txt | Python 依赖 |
| .gitignore | 排除本地数据、训练输出和缓存 |

## 安装与运行

使用 Python 3.11。从本目录运行以下命令。训练可在 CPU 上完成。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

原始工作簿保存在本地。该目录应包含「玻璃体原始数据.xlsx」和「血液代谢组学原始数据.xlsx」，两份文件都需有「+临床信息」工作表。把下面第一条命令中的路径改为自己的本地数据目录。

~~~powershell
.\.venv\Scripts\python.exe prepare_data.py "D:\你的本地数据目录" data_local\paired.npz
.\.venv\Scripts\python.exe train.py data_local\paired.npz runs\seed42 --source non_dm --target pdr --seed 42
~~~

已有配对数据时，可以直接运行第二条命令。输入为 NPZ，须包含以下字段：

- **vitreous、plasma**：二维峰强度矩阵，每行对应同一名受试者，两份矩阵的行顺序一致。提供取对数前的强度，训练脚本内部会取 log₂。
- **vitreous_features、plasma_features**：与矩阵列一一对应的峰标签。
- **stage**：每行的组别。原始试跑使用 **non_dm**（非糖尿病对照）和 **pdr**（增殖性糖尿病视网膜病变）。如使用有糖尿病无 DR 样本的其他数据，起点参数可用 **--source no_dr**。

## 第一版实验设置

原始试跑共有 65 名可核实配对的受试者，其中非糖尿病对照 20 名、PDR 45 名。输入有 270 个玻璃体液峰和 345 个血浆峰。种子 42 对两组分别抽样，得到 52 名训练受试者和 13 名留出受试者，其中留出含 4 名对照和 9 名 PDR。

1. **预处理**。由训练集决定峰保留范围、缺失值填补和标准化参数。两种体液分别处理。
2. **训练表征**。两种体液分别编码，再融合成每人 6 维。默认训练 250 步，用两种体液等权的重构 MSE，并用同维 PCA 作重构参照。
3. **训练速度场**。冻结自编码器，在训练端点间计算 Sinkhorn 软配对权重。按权重抽样，默认用 600 步拟合插值路径的目标速度。
4. **微调和输出**。默认再用 100 步优化速度误差和端点分布差异，之后积分并解码留出样本的轨迹。如果需要单独看速度预训练的效果，可在训练命令中设置 **--refine-steps 0**。

## 输出与解读

| 输出 | 含义 |
|---|---|
| metrics.json | 数据划分、留出重构 MSE，以及原地不动、Flow Matching 预训练和微调后的留出终点 Sinkhorn 散度 |
| trajectory.npz | 21 个伪时间点的潜变量和两种体液的解码代谢峰强度，峰强度为 log₂ 尺度 |
| model.pt | 编码器和速度场权重、训练集预处理参数及样本划分行号 |

终点散度衡量生成终点与真实留出目标组在**潜空间**的分布差异，越低代表两组越接近。后续跨代码 benchmark 使用的**解码后全峰空间**评分是另一种口径。当前原始数据只有两个横断面队列，伪时间表示模型运输进度。个体进展需要中间分期或实际随访验证。

上传 GitHub 时保留本目录的源码、README、依赖文件和 .gitignore。原始工作簿、受试者峰矩阵、模型权重及运行输出留在本地。

## 方法来源

- [Lipman 等，Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Tong 等，使用最优传输耦合的条件 Flow Matching](https://arxiv.org/abs/2302.00482)
- [Feydy 等，Sinkhorn Divergences](https://proceedings.mlr.press/v89/feydy19a.html)

