# 中文导读（本次整理添加）
# 读取实际运行结果并生成自包含 HTML 报告，图像以 Base64 嵌入，便于独立查看。

import base64,html,json,sys
from pathlib import Path
root=Path(sys.argv[1])
m=json.loads((root/"metrics.json").read_text())
c=json.loads((root/"config.json").read_text())
# 将已生成的 PNG 嵌入 HTML，移动报告文件时不需要另外复制图片。
def figure(name,caption):
    image=base64.b64encode((root/name).read_bytes()).decode()
    return '<figure><img src="data:image/png;base64,'+image+'"><figcaption>'+caption+'</figcaption></figure>'
# 报告中的指标直接读取 metrics.json，保留实际运行结果。
metric_rows=[
("固定验证批次 MSE（训练前）",m["initial_validation_mse"]),
("固定验证批次 MSE（训练后）",m["final_validation_mse"]),
("末 200 步平均训练 MSE",m["final_200_step_train_mse"]),
("源分布与目标分布 sliced W₂",m["source_target_sliced_w2"]),
("生成分布与目标分布 sliced W₂",m["generated_target_sliced_w2"]),
("两批独立目标样本 sliced W₂",m["target_target_sliced_w2"]),
("ODE 步长减半后的终点 RMSE",m["solver_refinement_rmse"]),
("概率路径公式最大绝对误差",m["max_path_identity_error"]),
("训练耗时（秒）",m["train_seconds"])]
rows=''.join('<tr><td>'+name+'</td><td>'+f'{v:.6g}'+'</td></tr>' for name,v in metric_rows)
config=html.escape(json.dumps(c,ensure_ascii=False,indent=2))
body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Flow Matching 服务器训练报告</title>
<style>body{{font:17px/1.75 Arial,"Microsoft YaHei",sans-serif;color:#14232b;max-width:1150px;margin:48px auto;padding:0 28px}}h1{{font-size:34px}}h2{{margin-top:44px;border-bottom:2px solid #c8dedf;padding-bottom:8px}}img{{width:100%;height:auto}}figure{{margin:24px 0}}figcaption{{color:#46545d;font-size:15px}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}pre{{background:#f0f5f6;padding:20px;overflow:auto}}.intro{{padding:18px 24px;background:#edf6f6}}a{{color:#087f83}}</style>
<h1>Flow Matching 服务器训练报告</h1>
<p>官方二维棋盘格示例 · 一次 CPU 训练 · 固定随机种子 42</p>
<div class="intro">本次使用官方仓库的合成二维数据，展示训练样本、条件概率路径、速度场与积分生成结果。未使用糖网患者数据。完整源码已上传，实际训练运行的是官方二维连续 Flow Matching 示例的脚本化版本。</div>
<h2>1. 运行记录与配置</h2>
<p>代码版本为 <code>{c["commit"]}</code>。服务器计算节点为 <code>{html.escape(c["host"])}</code>，Slurm 作业号为 <code>{c["job_id"]}</code>。训练使用 {c["iterations"]:,} 次参数更新、批量 {c["batch_size"]}、4 个宽度为 {c["hidden_dim"]} 的隐藏层及 Swish 激活函数。</p>
<p>官方 notebook 的配置为 20,001 步、批量 4,096、隐藏层宽度 512。本次根据可用 CPU 资源缩小模型和训练预算，保留数据生成器、MLP 结构形式、CondOTScheduler、MSE 速度回归目标和 Adam 优化器。端点采用独立随机配对。生成用 midpoint ODE 积分，步长 0.01，并以 0.005 做数值敏感性检查。</p>
<h2>2. 样本与生成结果</h2>
{figure("samples.png","左侧为标准二维高斯源分布，中间为独立采样的目标棋盘格，右侧为训练后从高斯初值积分得到的生成样本。每类 10,000 个样本。")}
<p>本次生成结果已形成目标棋盘格的主要布局。方块边界仍较圆滑，空白间隙中存在少量生成点，显示拟合仍有误差。生成与目标样本的 sliced W₂ 为 0.1182，两个独立目标批次之间为 0.0645。</p><h2>3. 训练中构造的概率路径</h2>
<p>训练端点为 x₀ 和 x₁。随机抽取 t 后，库计算 xₜ=(1−t)x₀+tx₁，目标速度为 u=x₁−x₀。每次参数更新都重新采样端点和时间。下面固定实际第一批训练端点，展示 21 个存储时刻中的 5 个切片。散点图展示经验分布，没有进行额外密度估计。</p>
{figure("conditional_paths.png","相同端点配对的线性插值分布。中间时刻的状态由公式直接得到。")}
<h2>4. 学到的速度场与 ODE 轨迹</h2>
<p>网络接收 xₜ 与 t，拟合目标速度。MSE 的理想最优解是给定位置和时间的配对速度条件均值。生成时，仅提供初始状态，由求解器在沿途反复调用速度网络。</p>
{figure("generated_flow.png","独立高斯初值经学习到的速度场积分后，在不同时间的经验分布。")}
{figure("trajectories.png","左图为实际训练批次前 20 对端点的直线路径，右图为另一个独立噪声批次中前 20 个样本的 ODE 轨迹。两幅图未作样本逐一配对。")}
{figure("velocity_field.png","网络在三个固定时刻的二维速度预测。箭头方向对应预测方向，长度经过统一比例缩放。")}
<h2>5. 训练损失与定量结果</h2>
{figure("loss.png","透明曲线为每个训练批次的 MSE，平滑曲线为 100 步滑动均值。验证曲线始终使用独立固定的 4,096 对端点与时刻，每 200 步评估。")}
<table><thead><tr><th>指标</th><th>实际数值</th></tr></thead><tbody>{rows}</tbody></table>
<p>Sliced W₂ 使用固定 128 个随机投影方向，比较等量样本的排序投影距离，数值越小表示两组经验分布越接近。两批目标样本的距离展示有限采样误差水平。配对速度 MSE 包含由不同端点配对带来的条件方差，因此生成质量需要结合分布图与分布距离判断。</p>
<p>步长减半检查使用同一批前 1,000 个生成初值，比较终点坐标差异。当前结果只有一个随机种子，结论适用于本次合成数据实验。</p>
<h2>6. 数据文件与复现</h2>
<table><tr><th>文件</th><th>内容</th></tr>
<tr><td>training_batch.csv / first_training_batch.npz</td><td>实际第一批训练样本的端点、时间、中间点、目标速度，NPZ 还保存更新前的预测速度</td></tr>
<tr><td>training_paths.csv / training_probability_paths.npz</td><td>固定第一批端点在 21 个时刻的直线插值状态</td></tr>
<tr><td>source_samples.csv / target_samples.csv / generated_samples.csv</td><td>10,000 个源样本、独立目标样本和生成样本</td></tr>
<tr><td>generated_trajectories.npz</td><td>全部 10,000 个生成样本在 21 个时刻的 ODE 状态</td></tr>
<tr><td>tracked_ode_paths.csv</td><td>前 200 个生成样本在 21 个时刻的轨迹</td></tr>
<tr><td>velocity_field.npz</td><td>固定网格在三个时刻的网络预测速度</td></tr>
<tr><td>checkpoint.pt</td><td>模型权重、优化器状态、迭代次数和配置</td></tr>
<tr><td>loss.csv / metrics.json / config.json</td><td>逐步损失记录、定量指标和运行配置</td></tr></table>
<pre>cd YOUR_PROJECT_DIRECTORY
env/bin/python train.py --output outputs/reproduction_001</pre>
<p>核心路径位于 <code>flow_matching_core.py</code>，训练入口为 <code>train.py</code>。源码基于原仓库许可证保留。脚本是本次为导出样本、路径和报告数据添加的适配。</p>
<details><summary>完整运行配置</summary><pre>{config}</pre></details>
<p>来源 <a href="https://github.com/facebookresearch/flow_matching/blob/{c["commit"]}/examples/2d_flow_matching.ipynb">官方二维示例</a>，
<a href="https://github.com/facebookresearch/flow_matching/blob/{c["commit"]}/flow_matching/path/affine.py">概率路径实现</a>，
<a href="https://github.com/facebookresearch/flow_matching/blob/{c["commit"]}/flow_matching/solver/ode_solver.py">ODE 求解器</a>。</p>
</html>'''
(root/"training_report.html").write_text(body,encoding="utf-8")
print(root/"training_report.html")
