# 中文导读（本次整理添加）
# 本次二维实验的训练和导出入口，记录真实训练批次、插值路径、生成轨迹和定量结果。

import argparse, csv, json, os, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn, Tensor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flow_matching_core import LinearProbPath, integrate

# Data generator and MLP structure follow examples/2d_flow_matching.ipynb.
# 在二维平面采样棋盘格目标分布；本实验未加载患者数据。
def inf_train_gen(batch_size, device="cpu"):
    x1 = torch.rand(batch_size, device=device) * 4 - 2
    x2 = torch.rand(batch_size, device=device) - torch.randint(2, (batch_size,), device=device) * 2
    x2 = x2 + (torch.floor(x1) % 2)
    return torch.stack([x1, x2], 1).float() / 0.45

class Swish(nn.Module):
    def forward(self, x):
        return torch.sigmoid(x) * x

# 速度网络把二维状态与标量时间拼接，输出两个坐标方向的速度分量。
class MLP(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.main = nn.Sequential(nn.Linear(3, hidden_dim), Swish(),
            nn.Linear(hidden_dim, hidden_dim), Swish(),
            nn.Linear(hidden_dim, hidden_dim), Swish(),
            nn.Linear(hidden_dim, hidden_dim), Swish(), nn.Linear(hidden_dim, 2))

    def forward(self, x, t):
        return self.main(torch.cat([x, t.reshape(-1, 1).expand(x.shape[0], 1)], 1))

def save_csv(path, values, header):
    np.savetxt(path, values, delimiter=",", header=header, comments="", fmt="%.7g")

def scatter(ax, points, title):
    ax.scatter(points[:, 0], points[:, 1], s=1, alpha=.35, rasterized=True)
    ax.set(xlim=(-5, 5), ylim=(-5, 5), title=title, aspect="equal")

def sliced_wasserstein(a, b, directions):
    return float(np.sqrt(np.mean((np.sort(a @ directions, axis=0) -
                                  np.sort(b @ directions, axis=0)) ** 2)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    # 将随机种子、网络大小和求解器参数写入配置，便于复现实验。
    config = dict(seed=42, iterations=8000, batch_size=1024, hidden_dim=128,
        learning_rate=.001, optimizer="Adam", threads=4, device="cpu",
        data="official synthetic 2D checkerboard", endpoint_coupling="independent",
        scheduler="linear (CondOT-equivalent)", solver="midpoint", step_size=.01,
        generated_samples=10000, stored_times=21,
        commit="11568d37f8d5a080e12aa7b5305d9c35ae07d136",
        python=platform.python_version(), torch=torch.__version__,
        host=platform.node(), job_id=os.environ.get("SLURM_JOB_ID"),
        official_example=dict(iterations=20001,batch_size=4096,hidden_dim=512,step_size=.05))
    (out/"config.json").write_text(json.dumps(config, indent=2))
    model = MLP()
    path = LinearProbPath()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    # Fixed held-out pairs for comparable regression losses.
    # 固定一批独立端点及时间，避免验证曲线混入每次重新采样的波动。
    val0, val1 = torch.randn(4096, 2), inf_train_gen(4096)
    valt = torch.rand(4096)
    validation = path.sample(x_0=val0, x_1=val1, t=valt)
    def validation_loss():
        with torch.no_grad():
            return ((model(validation.x_t, valt)-validation.dx_t)**2).mean().item()
    before = validation_loss()
    start = time.time()
    records = []
    with (out/"loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_mse", "validation_mse", "elapsed_seconds"])
        for step in range(1, config["iterations"]+1):
            # 第一步：分别采样目标点与源高斯噪声，构成独立端点对。
            x1 = inf_train_gen(config["batch_size"])
            x0 = torch.randn_like(x1)
            # 第二步：由训练循环抽取时间。sample 使用这些时间构造中间点。
            t = torch.rand(x1.shape[0])
            # 第三步：同一次调用同时返回 x_t 与解析目标速度 dx_t。
            sample = path.sample(x_0=x0, x_1=x1, t=t)
            # 第四步：预测速度，使用配对速度 MSE 反向传播并更新参数。
            prediction = model(sample.x_t, t)
            loss = ((prediction-sample.dx_t)**2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            val = validation_loss() if step % 200 == 0 else float("nan")
            row = [step, loss.item(), val, time.time()-start]
            writer.writerow(row)
            records.append(row)
            if step == 1:
                np.savez_compressed(out/"first_training_batch.npz", x_0=x0.numpy(),
                    x_1=x1.numpy(), t=t.numpy(), x_t=sample.x_t.numpy(),
                    dx_t=sample.dx_t.numpy(), predicted_velocity=prediction.detach().numpy())
            if step % 200 == 0:
                f.flush()
                print(json.dumps(dict(step=step, train_mse=loss.item(),
                    validation_mse=val, seconds=time.time()-start)), flush=True)
            if step % 2000 == 0:
                torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                    step=step,config=config), out/"checkpoint.pt")
    train_seconds = time.time()-start
    model.eval()
    # Export the very same fixed training pairs at all sampled times.
    first = np.load(out/"first_training_batch.npz")
    pair0, pair1 = torch.from_numpy(first["x_0"]), torch.from_numpy(first["x_1"])
    times = torch.linspace(0,1,21)
    # 固定真实第一批端点，在 21 个时刻重算插值，导出可观察的训练概率路径。
    conditional = torch.stack([path.sample(x_0=pair0,x_1=pair1,
        t=torch.full((len(pair0),),float(t))).x_t for t in times])
    np.savez_compressed(out/"training_probability_paths.npz",times=times.numpy(),
        x_0=pair0.numpy(),x_1=pair1.numpy(),x_t=conditional.numpy(),
        target_velocity=(pair1-pair0).numpy())
    save_csv(out/"training_batch.csv", np.column_stack([np.arange(len(pair0)),
        first["t"], first["x_0"], first["x_1"], first["x_t"], first["dx_t"]]),
        "sample_id,t,x0_1,x0_2,x1_1,x1_2,xt_1,xt_2,target_v1,target_v2")
    path_rows=[]
    for i,t in enumerate(times):
        path_rows.append(np.column_stack([np.arange(len(pair0)),
            np.full(len(pair0),float(t)),conditional[i].numpy()]))
    save_csv(out/"training_paths.csv",np.concatenate(path_rows),"sample_id,t,xt_1,xt_2")
    torch.manual_seed(2026)
    n = config["generated_samples"]
    noise = torch.randn(n, 2)
    target = inf_train_gen(n)
    reference2 = inf_train_gen(n)
    # 第五步：将训练好的速度模型交给 ODE 求解器生成轨迹。
    with torch.no_grad():
        trajectory = integrate(model, x_init=noise,time_grid=times,method="midpoint",
            step_size=.01,return_intermediates=True).numpy()
        # 用同一批初值把步长减半，检查数值积分结果对步长的敏感性。
        refined = integrate(model, x_init=noise[:1000],time_grid=torch.tensor([0.,1.]),
            method="midpoint",step_size=.005).numpy()
    generated = trajectory[-1]
    tracked=[]
    for i,t in enumerate(times):
        tracked.append(np.column_stack([np.arange(200),np.full(200,float(t)),trajectory[i,:200]]))
    save_csv(out/"tracked_ode_paths.csv",np.concatenate(tracked),"sample_id,t,x_1,x_2")
    np.savez_compressed(out/"generated_trajectories.npz",times=times.numpy(),
        trajectory=trajectory,initial=noise.numpy(),generated=generated)
    save_csv(out/"generated_samples.csv",generated,"feature_1,feature_2")
    save_csv(out/"target_samples.csv",target.numpy(),"feature_1,feature_2")
    save_csv(out/"source_samples.csv",noise.numpy(),"feature_1,feature_2")
    rng = np.random.default_rng(123)
    directions = rng.normal(size=(2,128))
    directions /= np.linalg.norm(directions,axis=0,keepdims=True)
    # 同时记录速度回归误差与样本分布距离，避免只凭训练损失判断生成质量。
    metric = dict(initial_validation_mse=before,final_validation_mse=validation_loss(),
        final_200_step_train_mse=float(np.mean(np.array(records)[-200:,1])),
        source_target_sliced_w2=sliced_wasserstein(noise.numpy(),target.numpy(),directions),
        generated_target_sliced_w2=sliced_wasserstein(generated,target.numpy(),directions),
        target_target_sliced_w2=sliced_wasserstein(reference2.numpy(),target.numpy(),directions),
        solver_refinement_rmse=float(np.sqrt(np.mean((refined-generated[:1000])**2))),
        train_seconds=train_seconds,total_seconds=time.time()-start,
        max_path_identity_error=float(np.max(np.abs(conditional.numpy() -
            ((1-times.numpy()[:,None,None])*pair0.numpy()+times.numpy()[:,None,None]*pair1.numpy())))))
    print(json.dumps(metric),flush=True)
    (out/"metrics.json").write_text(json.dumps(metric,indent=2))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig, axs=plt.subplots(1,3,figsize=(13,4))
    for ax, data, title in zip(axs,[noise.numpy(),target.numpy(),generated],
        ["Gaussian source","Held-out target checkerboard","Generated samples"]):
        scatter(ax,data,title)
    fig.tight_layout();fig.savefig(out/"samples.png",dpi=180);plt.close(fig)
    for name, data in [("conditional_paths",conditional.numpy()),("generated_flow",trajectory)]:
        fig,axs=plt.subplots(1,5,figsize=(15,3.2))
        for ax,i in zip(axs,[0,5,10,15,20]):scatter(ax,data[i],f"t = {float(times[i]):.2f}")
        fig.tight_layout();fig.savefig(out/(name+".png"),dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for j in range(20):
        axs[0].plot(conditional[:,j,0],conditional[:,j,1],alpha=.65,lw=1)
        axs[1].plot(trajectory[:,j,0],trajectory[:,j,1],alpha=.65,lw=1)
    for ax,title in zip(axs,["Paired training paths (straight)","Learned ODE trajectories"]):
        ax.set(title=title,xlim=(-5,5),ylim=(-5,5),aspect="equal")
    fig.tight_layout();fig.savefig(out/"trajectories.png",dpi=180);plt.close(fig)
    grid=torch.linspace(-4.5,4.5,17)
    xx,yy=torch.meshgrid(grid,grid,indexing="xy")
    positions=torch.stack([xx.flatten(),yy.flatten()],1)
    fields=[]
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    with torch.no_grad():
        for ax,t in zip(axs,[.1,.5,.9]):
            velocity=model(positions,torch.full((len(positions),),t)).numpy()
            fields.append(velocity)
            ax.quiver(positions[:,0],positions[:,1],velocity[:,0],velocity[:,1],
                angles="xy",scale_units="xy",scale=8,width=.004,color="#087f83")
            ax.set(title=f"Learned velocity, t={t}",aspect="equal",xlim=(-5,5),ylim=(-5,5))
    fig.tight_layout();fig.savefig(out/"velocity_field.png",dpi=180);plt.close(fig)
    np.savez_compressed(out/"velocity_field.npz",positions=positions.numpy(),
        times=np.array([.1,.5,.9]),velocity=np.array(fields))
    a=np.array(records)
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot(a[:,0],a[:,1],alpha=.15,label="Training batch MSE")
    smooth=np.convolve(a[:,1],np.ones(100)/100,mode="valid")
    ax.plot(a[99:,0],smooth,label="100-step mean")
    valid=np.isfinite(a[:,2])
    ax.plot(a[valid,0],a[valid,2],label="Fixed held-out pair MSE")
    ax.set(xlabel="Training step",ylabel="MSE");ax.legend()
    fig.tight_layout();fig.savefig(out/"loss.png",dpi=180);plt.close(fig)
    (out/"COMPLETE.json").write_text(json.dumps(dict(status="complete",metrics=metric),indent=2))

if __name__=="__main__":
    main()
