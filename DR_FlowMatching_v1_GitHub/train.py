"""双体液配对自编码器、条件 Flow Matching、Sinkhorn 分布对齐及轨迹导出。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import mse_loss


def preprocess(x, train):
    # 两种体液独立处理。仅用训练组拟合缺失过滤、对数中位数和标准化参数。
    x = np.log2(np.where(np.isfinite(x) & (x > 0), x, np.nan))
    keep = np.isfinite(x[train]).mean(axis=0) >= 0.8
    x = x[:, keep]
    fill = np.nanmedian(x[train], axis=0)
    x = np.where(np.isfinite(x), x, fill)
    mean, scale = x[train].mean(axis=0), x[train].std(axis=0)
    variable = scale > 1e-6
    keep[np.flatnonzero(keep)] = variable
    if not keep.any():
        raise ValueError("没有通过质量筛查的代谢峰")
    params = dict(keep=np.flatnonzero(keep), fill=fill[variable],
                  mean=mean[variable], scale=scale[variable])
    return torch.tensor((x[:, variable] - params["mean"]) / params["scale"],
                        dtype=torch.float32), params


class PairedAE(nn.Module):
    """分别编码玻璃体液和血浆，拼接后映射到共享潜空间。"""

    def __init__(self, n_vh, n_pl, dim):
        super().__init__()
        self.vitreous = nn.Sequential(nn.Linear(n_vh, 32), nn.SiLU(), nn.Linear(32, dim))
        self.plasma = nn.Sequential(nn.Linear(n_pl, 32), nn.SiLU(), nn.Linear(32, dim))
        self.fusion = nn.Linear(2 * dim, dim)
        self.decoder = nn.Sequential(nn.Linear(dim, 32), nn.SiLU())
        self.vh_head = nn.Linear(32, n_vh)
        self.pl_head = nn.Linear(32, n_pl)

    def encode(self, vh, pl):
        return self.fusion(torch.cat((self.vitreous(vh), self.plasma(pl)), dim=-1))

    def decode(self, z):
        shared = self.decoder(z)
        return self.vh_head(shared), self.pl_head(shared)


def reconstruction(model, vh, pl):
    # 两种体液分别对峰和样本取均值，避免峰数较多的一支主导损失。
    vh_pred, pl_pred = model.decode(model.encode(vh, pl))
    return (mse_loss(vh_pred, vh) + mse_loss(pl_pred, pl)) / 2


class Velocity(nn.Module):
    """由位置和连续伪时间预测共享空间的速度。"""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + 1, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z, t):
        return self.net(torch.cat((z, t), dim=-1))


def distance(x, y):
    # 平方欧氏距离按潜维数归一，便于解释熵正则参数。
    return (x[:, None] - y[None, :]).square().mean(dim=-1)


@torch.no_grad()
def sinkhorn_plan(cost, eps):
    # 对数域 Sinkhorn，分别匹配源、目标的均匀边际，支持两组样本数不同。
    n, m = cost.shape
    kernel = -cost.double() / eps
    u, v = kernel.new_zeros(n), kernel.new_zeros(m)
    for i in range(500):
        u = -math.log(n) - (kernel + v).logsumexp(dim=1)
        v = -math.log(m) - (kernel + u[:, None]).logsumexp(dim=0)
        if i % 10 == 0:
            log_plan = kernel + u[:, None] + v
            error = (log_plan.logsumexp(dim=1).exp() - 1 / n).abs().sum()
            if error < 1e-5:
                break
    return (kernel + u[:, None] + v).exp()


def regularized_ot(x, y, eps):
    # 最优计划由 Sinkhorn 求解。包络定理给出对代价的梯度 π。
    cost = distance(x, y)
    plan = sinkhorn_plan(cost, eps)
    kl = (plan * (plan.clamp_min(1e-300).log() + math.log(plan.numel()))).sum()
    return (plan * cost).sum() + eps * kl


def sinkhorn_divergence(x, y, eps):
    # 减去两项自传输代价，消除熵正则带来的自距离偏置。
    return regularized_ot(x, y, eps) - (
        regularized_ot(x, x, eps) + regularized_ot(y, y, eps)
    ) / 2


def flow_loss(model, source, target, plan, batch):
    # 同一受试者只用于双体液融合。跨阶段端点按 OT 计划采样。
    index = torch.multinomial(plan.flatten(), batch, replacement=True)
    z0, z1 = source[index // len(target)], target[index % len(target)]
    t = torch.rand((batch, 1))
    return mse_loss(model(torch.lerp(z0, z1, t), t), z1 - z0)


def rollout(model, z, times, steps_per_unit):
    # RK4 积分。输出每个请求时刻的状态，保留对速度场的梯度。
    states = [z]
    for start, end in zip(times[:-1], times[1:]):
        steps = max(1, math.ceil((end - start) * steps_per_unit - 1e-8))
        h = (end - start) / steps
        for i in range(steps):
            t = z.new_full((len(z), 1), start + i * h)
            a = model(z, t)
            b = model(z + h * a / 2, t + h / 2)
            c = model(z + h * b / 2, t + h / 2)
            d = model(z + h * c, t + h)
            z = z + h * (a + 2 * b + 2 * c + d) / 6
        states.append(z)
    return torch.stack(states)


def update(loss, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("训练损失出现非有限值")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", choices=["no_dr", "non_dm"], default="no_dr")
    parser.add_argument("--target", choices=["severe_npdr", "pdr"], default="pdr")
    parser.add_argument("--dim", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ae-steps", type=int, default=250)
    parser.add_argument("--fm-steps", type=int, default=600)
    parser.add_argument("--refine-steps", type=int, default=100)
    args = parser.parse_args()
    if min(args.dim, args.ae_steps, args.fm_steps) < 1 or args.refine_steps < 0:
        parser.error("潜维数和预训练步数必须为正，微调步数不能为负")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    eps = 0.35
    with np.load(args.data, allow_pickle=False) as dataset:
        data = dict(dataset)
    labels = data["stage"]
    for modality in ("vitreous", "plasma"):
        matrix = data[modality]
        if matrix.ndim != 2 or matrix.shape != (labels.size, data[modality + "_features"].size):
            parser.error(f"{modality} 峰矩阵与样本标签或峰名的尺寸不匹配")
    # 每一行代表一个独立受试者，分层留出约 20%。
    stage_times = {args.source: 0., "mild_npdr": 1 / 3, "moderate_npdr": 2 / 3,
                   args.target: 1.}
    if not {args.source, args.target} <= set(labels):
        parser.error("缺少指定端点。现有对照组试跑需明确使用 --source non_dm。")
    rng = np.random.default_rng(args.seed)
    train_groups, test_groups = {}, {}
    for stage in stage_times:
        rows = rng.permutation(np.flatnonzero(labels == stage))
        if len(rows) == 0:
            continue
        if len(rows) < 3:
            parser.error(f"{stage} 需要至少 3 个样本")
        n_test = max(1, round(len(rows) * .2))
        test_groups[stage], train_groups[stage] = rows[:n_test], rows[n_test:]
    train, test = map(lambda groups: np.concatenate(list(groups.values())),
                      (train_groups, test_groups))
    vh, vh_params = preprocess(data["vitreous"], train)
    pl, pl_params = preprocess(data["plasma"], train)
    metrics = {"source": args.source, "target": args.target, "seed": args.seed,
               "train_counts": {k: len(v) for k, v in train_groups.items()},
               "test_counts": {k: len(v) for k, v in test_groups.items()},
               "features": [vh.shape[1], pl.shape[1]], "sinkhorn_epsilon": eps}
    print(json.dumps(metrics), flush=True)

    # 阶段一：训练双体液自编码器，并以等权拼接 PCA 作为重构基线。
    ae = PairedAE(vh.shape[1], pl.shape[1], args.dim)
    optimizer = torch.optim.AdamW(ae.parameters(), lr=2e-3)
    for _ in range(args.ae_steps):
        batch = train[torch.randint(len(train), (24,)).numpy()]
        update(reconstruction(ae, vh[batch], pl[batch]), optimizer)
    ae.eval().requires_grad_(False)
    metrics["ae_train_mse"] = reconstruction(ae, vh[train], pl[train]).item()
    metrics["ae_test_mse"] = reconstruction(ae, vh[test], pl[test]).item()
    joint = torch.cat((vh / math.sqrt(vh.shape[1]), pl / math.sqrt(pl.shape[1])), dim=1)
    basis = torch.linalg.svd(joint[train], full_matrices=False).Vh[:args.dim]
    metrics["pca_test_mse"] = ((joint[test] @ basis.T @ basis - joint[test])
                               .square().sum(dim=1).mean().item() / 2)
    z = ae.encode(vh, pl)
    center = z[train].mean(dim=0)
    scale = (z[train] - center).square().mean().sqrt().clamp_min(1e-6)
    z = (z - center) / scale

    # 阶段二：当前队列较小，在整个训练端点集上计算一次 OT 计划。
    source, target = z[train_groups[args.source]], z[train_groups[args.target]]
    plan = sinkhorn_plan(distance(source, target), eps)
    metrics["ot_source_marginal_l1"] = (plan.sum(1) - 1 / len(source)).abs().sum().item()
    model = Velocity(args.dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(args.fm_steps):
        loss = flow_loss(model, source, target, plan, 128)
        update(loss, optimizer)
    metrics["last_train_fm_mse"] = loss.item()
    source_test, target_test = z[test_groups[args.source]], z[test_groups[args.target]]

    @torch.no_grad()
    def endpoint_distance():
        return sinkhorn_divergence(rollout(model, source_test, [0., 1.], 32)[-1],
                                   target_test, eps).item()

    metrics["identity_test_sinkhorn"] = sinkhorn_divergence(source_test, target_test, eps).item()
    metrics["fm_test_sinkhorn"] = endpoint_distance()

    # 阶段三：对齐预测与观测队列的分布。只有实际存在的中间阶段参与。
    observed = [(time, z[train_groups[stage]]) for stage, time in stage_times.items()
                if stage in train_groups and time > 0]
    refine_times = [0.] + [time for time, _ in observed]
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    for _ in range(args.refine_steps):
        path = rollout(model, source, refine_times, 8)
        terms = [sinkhorn_divergence(pred, real, eps)
                 for pred, (_, real) in zip(path[1:], observed)]
        update(torch.stack(terms).mean() + flow_loss(model, source, target, plan, 128),
               optimizer)
    metrics["refine_times"] = refine_times[1:] if args.refine_steps else []
    metrics["final_test_sinkhorn"] = endpoint_distance()

    # 阶段四：导出留出源样本的潜轨迹及反变换后的两种体液峰强度。
    times = np.linspace(0, 1, 21)
    with torch.no_grad():
        path = rollout(model, source_test, times.tolist(), 40)
        decoded = ae.decode(path * scale + center)
    args.out.mkdir(parents=True, exist_ok=True)
    outputs = {"time": times, "latent": path.numpy()}
    for key, values, params in zip(("vitreous", "plasma"), decoded, (vh_params, pl_params)):
        outputs[key + "_log2"] = values.numpy() * params["scale"] + params["mean"]
        outputs[key + "_features"] = data[key + "_features"][params["keep"]]
    if any(not np.isfinite(outputs[k]).all() for k in ("latent", "vitreous_log2", "plasma_log2")):
        raise FloatingPointError("轨迹包含非有限值")
    np.savez_compressed(args.out / "trajectory.npz", **outputs)
    torch.save({"ae": ae.state_dict(), "velocity": model.state_dict(), "dim": args.dim,
                "latent_center": center, "latent_scale": scale,
                "preprocess": {"vitreous": vh_params, "plasma": pl_params},
                "source": args.source, "target": args.target,
                "train_rows": train.tolist(), "test_rows": test.tolist()}, args.out / "model.pt")
    report = json.dumps(metrics, indent=2)
    (args.out / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
