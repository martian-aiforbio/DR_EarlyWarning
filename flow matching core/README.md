# Flow Matching 核心实验

这个精简版包含 6 个文件，运行二维棋盘格实验，导出训练路径、生成样本和报告。

| 文件 | 用途 |
|---|---|
| flow_matching_core.py | 直线插值、目标速度和 ODE 积分，建议先读 |
| train.py | 数据采样、速度网络、MSE 训练和结果导出 |
| report.py | 将运行结果生成中文 HTML 报告 |
| requirements.txt | CPU 实验依赖 |
| README.md | 使用说明 |
| LICENSE | 保留上游许可 |

## 五步流程

1. 独立采样高斯端点 x₀ 与棋盘格端点 x₁。
2. 随机采样 t，计算 xₜ=(1−t)x₀+tx₁。
3. 计算监督速度 u=x₁−x₀。
4. 网络输入 xₜ 和 t，通过速度 MSE 更新参数。
5. 从新的高斯初值出发积分 dx/dt=vθ(x,t)，得到生成样本。

代码含中文注释。当前为合成数据实验，糖网端点配对和分期监督需要另行接入。

## 运行

使用 Python 3.11，进入本目录后执行以下命令。

```bash
python -m pip install --only-binary=:all: -r requirements.txt
python train.py --output outputs/run_001
python report.py outputs/run_001
```

默认训练 8000 步、批量 1024、隐藏宽度 128、CPU 线程数 4。参数集中在 train.py 的 config 中。

结果位于 outputs/run_001，包含模型权重、损失、实际训练批次、21 个时刻的插值路径、10000 个生成样本、ODE 轨迹以及 training_report.html。

## 来源

参考 facebookresearch/flow_matching 提交 11568d37f8d5a080e12aa7b5305d9c35ae07d136。核心文件为本项目提取的直线路径与 ODE 调用，不包含上游的离散路径、流形路径、图像及文本示例。训练和报告代码由本次实验整理添加。

保留上游 LICENSE。此前完整版本的服务器训练已经完成，本精简版本保留对应公式与训练配置。
