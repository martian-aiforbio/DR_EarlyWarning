"""在冻结的 16 维双体液 AE 上训练条件 Flow Matching。

依赖 numpy、pandas、openpyxl、PyTorch。
运行示例：
    python train_flow_matching.py --ae-checkpoint <ae_seed42.pt> --preprocessing <preprocessing.npz>
默认训练使用 Sinkhorn 软配对的连续时间 FM。添加 --use_sinkhorn False
可改为随机配对消融。常规推理默认用 RK4 全程积分 50 步。

权重和预处理文件应来自同一次 OptimalAE 训练。默认的工作簿和历史留出
名单与 dr_trajectory/train_optimal_ae.py 一致。本文件无需导入项目模块。
如只有训练代码，可用该 AE 脚本的 --output-dir 导出模型和预处理参数。
历史留出结果用于队列分布比较。横断面数据无法验证个体纵向轨迹。
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
FEATURES, LATENT = 1196, 16
STAGES = ("Non-DM", "Non-DR", "PDR")
STAGE_LABELS = {"Non_DM": 0, "Non_DR": 1, "Non-DM": 0, "Non-DR": 1, "PDR": 2}
TRANSITIONS = ((0, 1), (1, 2))
STAGE_TIMES = (0.0, 0.5, 1.0)
DEFAULT_INFERENCE_SOLVER = "rk4"
DEFAULT_INFERENCE_STEPS = 50
METRIC_COLUMNS = ("Latent MMD", "Latent Energy", "Plasma MMD", "Plasma Energy",
                  "Vitreous MMD", "Vitreous Energy")
FLOW_LABELS = {
    False: "Flow Matching (Random Pairing)",
    True: "Flow Matching + Sinkhorn (Ours)",
}


class SinkhornOT:
    """平衡熵正则 OT，两个队列内部各用均匀患者权重。"""

    def __init__(self, epsilon: float | None = None, max_iter: int = 2000, tol: float = 1e-7):
        if epsilon is not None and (not math.isfinite(epsilon) or epsilon <= 0):
            raise ValueError("epsilon 必须为有限正数")
        if max_iter < 1 or not math.isfinite(tol) or tol <= 0:
            raise ValueError("Sinkhorn 迭代次数和容差必须为正")
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.tol = tol

    @torch.no_grad()
    def fit(self, z_src: Tensor, z_tgt: Tensor) -> Tensor:
        """返回形状为 [N_src, N_tgt]、总质量为 1 的传输矩阵。"""
        if (z_src.ndim != 2 or z_tgt.ndim != 2 or z_src.shape[1] != z_tgt.shape[1]
                or not len(z_src) or not len(z_tgt)):
            raise ValueError("Sinkhorn 需要两个非空、特征维一致的二维张量")
        target = z_tgt.detach().to(device=z_src.device, dtype=torch.float64)
        cost = torch.cdist(z_src.double(), target, compute_mode="donot_use_mm_for_euclid_dist").square()
        if not torch.isfinite(cost).all():
            raise ValueError("Sinkhorn 代价包含非有限值")
        positive = cost[cost > 0]
        # 默认取训练跨组平方距离中位数的 0.1 倍，保留原始平方欧氏代价。
        epsilon = self.epsilon
        if epsilon is None:
            epsilon = max(0.1 * positive.median().item(), 1e-12) if positive.numel() else 1.0
        log_kernel = -cost / epsilon
        log_a = -math.log(len(z_src))
        log_b = -math.log(len(z_tgt))
        log_v = cost.new_zeros(len(z_tgt))
        for iteration in range(1, self.max_iter + 1):
            # P = diag(u) exp(-C / epsilon) diag(v)。用 logsumexp 交替令
            # 行和为 1/N_src、列和为 1/N_tgt，避免先对极小的核元素取指数。
            log_u = log_a - torch.logsumexp(log_kernel + log_v[None, :], dim=1)
            log_v = log_b - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
            if iteration % 10 == 0 or iteration == self.max_iter:
                log_plan = log_kernel + log_u[:, None] + log_v[None, :]
                plan = log_plan.exp()
                # 按边际质量计算最大相对误差，兼顾两个队列大小不同的情况。
                error = max((plan.sum(1) * len(z_src) - 1).abs().max().item(),
                            (plan.sum(0) * len(z_tgt) - 1).abs().max().item())
                if error <= self.tol:
                    self.target = target
                    self.epsilon_used = epsilon
                    self.log_plan = log_plan
                    self.source_dtype = z_src.dtype
                    self.iterations = iteration
                    self.marginal_error = error
                    return plan
        raise RuntimeError(f"Sinkhorn 未收敛，epsilon={epsilon:.6g}，边际相对误差={error:.3g}。"
                           "请增加 --sinkhorn-iterations 或 --epsilon。")

    @torch.no_grad()
    def soft_targets(self) -> Tensor:
        """将训练传输计划按行归一化，取目标重心作为 FM 训练端点。"""
        # softmax(log P) 等价于 P 按行除以行和。
        return (self.log_plan.softmax(dim=1) @ self.target).to(dtype=self.source_dtype)


class VelocityNetwork(nn.Module):
    """三阶段共享的连续速度场 v(z, t)。"""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.register_buffer("frequencies", 2 * math.pi * torch.arange(1, 5, dtype=torch.float32))
        self.net = nn.Sequential(
            nn.Linear(LATENT + 9, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, LATENT),
        )

    def forward(self, z: Tensor, t: Tensor) -> Tensor:
        phase = t * self.frequencies
        return self.net(torch.cat((z, t, phase.sin(), phase.cos()), dim=1))


class FlowMatchingTrainer:
    def __init__(self, velocity: VelocityNetwork, lr: float, epsilon: float | None,
                 sinkhorn_iterations: int, use_sinkhorn: bool = True, seed: int = 42):
        self.velocity = velocity
        self.optimizer = torch.optim.AdamW(velocity.parameters(), lr=lr)
        self.use_sinkhorn = use_sinkhorn
        device = next(velocity.parameters()).device
        self.pair_rng = torch.Generator(device=device).manual_seed(seed)
        self.transport = {
            leg: SinkhornOT(epsilon, max_iter=sinkhorn_iterations) for leg in TRANSITIONS
        } if use_sinkhorn else {}

    def build_pairs(self, z: Tensor, y: Tensor) -> TensorDataset:
        starts, ends, labels = [], [], []
        for source, target in TRANSITIONS:
            z0, target_cohort = z[y == source], z[y == target]
            if self.use_sinkhorn:
                ot = self.transport[source, target]
                ot.fit(z0, target_cohort)
                z1 = ot.soft_targets()
                print(f"OT {STAGES[source]} -> {STAGES[target]} | {len(z0)} x {len(target_cohort)}"
                      f" | epsilon={ot.epsilon_used:.5g} | iter={ot.iterations}"
                      f" | marginal error={ot.marginal_error:.2g}", flush=True)
            else:
                # 每轮对每位源患者独立、均匀有放回采样真实目标，不使用距离权重。
                index = torch.randint(len(target_cohort), (len(z0),), device=z.device,
                                      generator=self.pair_rng)
                z1 = target_cohort[index]
            starts.append(z0)
            ends.append(z1)
            labels.append(torch.full((len(z0),), target, dtype=torch.long, device=z.device))
        return TensorDataset(torch.cat(starts), torch.cat(ends), torch.cat(labels))

    def ot_cfm_loss(self, z0: Tensor, z1: Tensor, stage: Tensor) -> Tensor:
        # 在该配对对应的全局半区间内均匀采样。
        alpha = torch.rand((len(z0), 1), device=z0.device, dtype=z0.dtype)
        duration = STAGE_TIMES[1] - STAGE_TIMES[0]
        t = (stage[:, None] - 1 + alpha) * duration
        z_t = (1 - alpha) * z0 + alpha * z1
        # 链式法则：d z / d t = (z1 - z0) / 0.5。
        velocity_target = (z1 - z0) / duration
        return F.mse_loss(self.velocity(z_t, t), velocity_target)

    def fit(self, z: Tensor, y: Tensor, epochs: int, batch_size: int) -> list[float]:
        pairs = self.build_pairs(z, y)
        losses = []
        self.velocity.train()
        for epoch in range(1, epochs + 1):
            if epoch > 1 and not self.use_sinkhorn:
                pairs = self.build_pairs(z, y)
            loader = DataLoader(pairs, batch_size=batch_size, shuffle=True)
            total_loss = 0.0
            for z0, z1, stage in loader:
                self.optimizer.zero_grad(set_to_none=True)
                loss = self.ot_cfm_loss(z0, z1, stage)
                if not torch.isfinite(loss):
                    raise FloatingPointError("CFM 损失出现非有限值")
                loss.backward()
                self.optimizer.step()
                total_loss += loss.detach().item() * len(z0)
            losses.append(total_loss / len(pairs))
            if epoch in (1, epochs) or epoch % 50 == 0:
                print(f"Epoch {epoch:4d}/{epochs} | CFM MSE={losses[-1]:.6g}", flush=True)
        return losses


def _fixed_step_integration(z_0: Tensor, model: nn.Module, t_start: float, t_end: float,
                            steps: int, *, rk4: bool, return_path: bool) -> Tensor:
    if steps < 1 or not 0 <= t_start < t_end <= 1:
        raise ValueError("积分要求 0 <= t_start < t_end <= 1 且步数为正")
    dt = (t_end - t_start) / steps
    z = z_0
    path = [z] if return_path else None
    for step in range(steps):
        t = z.new_full((len(z), 1), t_start + step * dt)
        k1 = model(z, t)
        if rk4:
            half_t = t + dt / 2
            k2 = model(z + dt / 2 * k1, half_t)
            k3 = model(z + dt / 2 * k2, half_t)
            k4 = model(z + dt * k3, t + dt)
            z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            z = z + dt * k1
        if path is not None:
            path.append(z)
    states = torch.stack(path) if path is not None else z
    if not torch.isfinite(states).all():
        raise FloatingPointError("积分产生非有限状态")
    return states


@torch.no_grad()
def rk4_integration(z_0: Tensor, model: nn.Module, t_start: float, t_end: float,
                    steps: int, *, return_path: bool = False) -> Tensor:
    """经典固定步长 RK4，默认返回终点，可选返回包含起点的全部积分状态。"""
    return _fixed_step_integration(z_0, model, t_start, t_end, steps, rk4=True,
                                   return_path=return_path)


class ODEInference:
    def __init__(self, velocity: VelocityNetwork, ae: OptimalAE, stats: tuple[NPXStats, NPXStats],
                 steps: int = DEFAULT_INFERENCE_STEPS // 2, *,
                 solver: str = DEFAULT_INFERENCE_SOLVER):
        """steps 是每个半区间的步数，两个半区间共用同一全局步长。"""
        if steps < 1:
            raise ValueError("积分步数必须为正")
        if solver not in ("euler", "rk4"):
            raise ValueError("积分器须为 euler 或 rk4")
        self.velocity = velocity.eval()
        self.ae = ae.eval().requires_grad_(False)
        self.stats = stats
        self.steps = steps
        self.solver = solver

    @torch.no_grad()
    def integrate(self, z0: Tensor, target_stage: int, *, source_stage: int = 0,
                  return_path: bool = False) -> Tensor:
        if not 0 <= source_stage < target_stage < len(STAGE_TIMES):
            raise ValueError("积分阶段必须按 Non-DM → Non-DR → PDR 前进")
        return _fixed_step_integration(
            z0, self.velocity, STAGE_TIMES[source_stage], STAGE_TIMES[target_stage],
            (target_stage - source_stage) * self.steps, rk4=self.solver == "rk4", return_path=return_path,
        )

    @torch.no_grad()
    def decode(self, z: Tensor) -> tuple[Tensor, Tensor]:
        p, v = self.ae.decode(z)
        return self.stats[0].inverse(p), self.stats[1].inverse(v)


# 冻结 AE、Olink 数据与训练时预处理


class OptimalAE(nn.Module):
    """参数名及结构匹配 train_optimal_ae.py 的 16D 权重。"""

    def __init__(self):
        super().__init__()
        self.plasma_encoder = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, LATENT))
        self.vitreous_encoder = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, LATENT))
        self.fusion = nn.Linear(2 * LATENT, LATENT)
        self.plasma_decoder = nn.Sequential(nn.Linear(LATENT, 32), nn.SiLU(), nn.Linear(32, FEATURES))
        self.vitreous_decoder = nn.Sequential(nn.Linear(LATENT, 32), nn.SiLU(), nn.Linear(32, FEATURES))

    def encode(self, plasma: Tensor, vitreous: Tensor) -> Tensor:
        return self.fusion(torch.cat((self.plasma_encoder(plasma), self.vitreous_encoder(vitreous)), dim=1))

    def decode(self, z: Tensor) -> tuple[Tensor, Tensor]:
        return self.plasma_decoder(z), self.vitreous_decoder(z)


@dataclass(frozen=True)
class NPXStats:
    median: Tensor
    mean: Tensor
    scale: Tensor

    def fill(self, x: Tensor) -> Tensor:
        return torch.where(torch.isfinite(x), x, self.median)

    def transform(self, x: Tensor) -> Tensor:
        return (self.fill(x) - self.mean) / self.scale

    def inverse(self, x: Tensor) -> Tensor:
        return x * self.scale.to(x) + self.mean.to(x)


def read_olink(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    sheet = pd.read_excel(path, header=None, engine="openpyxl")
    assays = sheet.iloc[3, 1:]
    cols = np.flatnonzero((assays.notna() & ~assays.isin(["Plate ID", "QC Warning"])).to_numpy()) + 1
    samples = sheet.iloc[7:, 0].dropna().astype(str).str.strip()
    if len(cols) != FEATURES or samples.duplicated().any():
        raise ValueError(f"{path.name} 需要 {FEATURES} 个蛋白列及唯一的样本 ID")
    matrix = sheet.iloc[samples.index, cols].apply(pd.to_numeric, errors="coerce")
    matrix.index = samples.to_numpy()
    return matrix, sheet.iloc[3, cols].astype(str).to_numpy()


def load_data_and_ae(
    data_dir: Path, test_split: Path, checkpoint: Path, preprocessing: Path, device: torch.device,
) -> tuple[OptimalAE, tuple[NPXStats, NPXStats], TensorDataset, tuple[Tensor, Tensor], Tensor]:
    ae = OptimalAE().to(device)
    ae.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    ae.eval().requires_grad_(False)
    plasma, p_order = read_olink(data_dir / "Plasma_proteomics.xlsx")
    vitreous, v_order = read_olink(data_dir / "Vitreous_proteomics.xlsx")
    with np.load(preprocessing, allow_pickle=False) as saved:
        if not (np.array_equal(p_order, saved["assay_order"]) and
                np.array_equal(v_order, saved["assay_order"])):
            raise ValueError("两种体液的工作簿蛋白列顺序必须与 AE 训练记录一致")
        stats = tuple(NPXStats(*(torch.as_tensor(saved[f"{fluid}_{key}"], dtype=torch.float32)
                                for key in ("median", "mean", "scale")))
                      for fluid in ("plasma", "vitreous"))
    for state in stats:
        if any(x.shape != (FEATURES,) or not torch.isfinite(x).all()
               for x in (state.median, state.mean, state.scale)) or (state.scale <= 0).any():
            raise ValueError("AE 预处理统计量形状、有限性或尺度无效")

    clinical = pd.read_csv(data_dir / "clinical_data 疾病分组(1).csv", dtype=str)
    paired = clinical.loc[clinical.Group.isin(STAGE_LABELS)
                          & clinical.SampleID_plasma.isin(plasma.index)
                          & clinical.SampleID_vh.isin(vitreous.index)].copy()
    id_cols = ("SubjectID", "SampleID_plasma", "SampleID_vh")
    if any(paired[col].isna().any() or paired[col].duplicated().any() for col in id_cols):
        raise ValueError("每位患者及其两种体液样本必须唯一")
    paired = paired.set_index("SubjectID")
    held_out = pd.read_csv(test_split, dtype=str).set_index("patient_id")
    if held_out.empty or not held_out.index.is_unique or not held_out.index.isin(paired.index).all():
        raise ValueError("留出名单必须包含队列内的唯一患者 ID")
    labels = paired.Group.map(STAGE_LABELS)
    if not np.array_equal(labels.loc[held_out.index], held_out.label.map(STAGE_LABELS)):
        raise ValueError("留出名单的疾病阶段与临床表不一致")
    is_test = torch.from_numpy(paired.index.isin(held_out.index))
    y = torch.from_numpy(labels.to_numpy(dtype=np.int64, copy=True))
    raw = (torch.from_numpy(plasma.loc[paired.SampleID_plasma].to_numpy(dtype=np.float32, copy=True)),
           torch.from_numpy(vitreous.loc[paired.SampleID_vh].to_numpy(dtype=np.float32, copy=True)))
    npx = tuple(state.fill(x) for state, x in zip(stats, raw))
    data = TensorDataset(*(state.transform(x) for state, x in zip(stats, raw)), y)
    return ae, stats, data, npx, is_test


class LatentExtractor:
    def __init__(self, ae: OptimalAE):
        self.ae = ae.eval().requires_grad_(False)

    @torch.no_grad()
    def extract_latents(self, dataloader: DataLoader) -> tuple[Tensor, Tensor]:
        """返回 [N,16] 联合潜变量和 [N] 阶段标签，保持迭代顺序。"""
        device = next(self.ae.parameters()).device
        latents, labels = [], []
        for plasma, vitreous, y in dataloader:
            latents.append(self.ae.encode(plasma.to(device), vitreous.to(device)))
            labels.append(y.to(device))
        if not latents:
            raise ValueError("没有可编码的患者")
        z = torch.cat(latents)
        if not torch.isfinite(z).all():
            raise FloatingPointError("AE 潜变量包含非有限值")
        return z, torch.cat(labels)


# 分布评估


def rbf_bandwidth(reference: Tensor) -> float:
    distances = torch.pdist(reference.double())
    positive = distances[distances > 0]
    return positive.median().item() if positive.numel() else 1.0


def distribution_distances(x: Tensor, y: Tensor, bandwidth: float) -> tuple[float, float]:
    """RBF MMD（取平方根）和 Energy Distance，均使用含对角项的经验期望。"""
    x, y = x.double(), y.double()
    xx = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
    yy = torch.cdist(y, y, compute_mode="donot_use_mm_for_euclid_dist")
    xy = torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist")
    kernel = lambda d: (-0.5 * (d / bandwidth).square()).exp().mean()
    mmd_squared = kernel(xx) + kernel(yy) - 2 * kernel(xy)
    energy = 2 * xy.mean() - xx.mean() - yy.mean()
    return mmd_squared.clamp_min(0).sqrt().item(), energy.clamp_min(0).item()


def mean_turn_degrees(path: Tensor) -> float:
    increments = path.double().diff(dim=0)
    lengths = increments.norm(dim=-1)
    valid = (lengths[1:] > 0) & (lengths[:-1] > 0)
    if not valid.any():
        return math.nan
    cosine = F.cosine_similarity(increments[:-1][valid], increments[1:][valid], dim=-1,
                                 eps=torch.finfo(increments.dtype).tiny)
    return cosine.clamp(-1, 1).acos().rad2deg().mean().item()


@torch.no_grad()
def compare_integrators(inference: ODEInference, z: Tensor, y: Tensor, npx: tuple[Tensor, Tensor],
                        is_test: Tensor, source: int, repeats: int) -> str:
    """在同一冻结速度场上比较四种积分配置，返回包含数值诊断的 Markdown 日志。"""
    starts = z[is_test & (y == source)]
    observed = is_test & (y == 2)
    if not len(starts) or not observed.any():
        raise ValueError("留出集需要覆盖指定起点阶段和 PDR")
    reference = ~is_test & ((y == source) | (y == 2))
    spaces = (z, *npx)
    bandwidths = [rbf_bandwidth(space[reference]) for space in spaces]
    configurations = (("Euler", 100), ("Euler", 200), ("RK4", 20), ("RK4", 50))
    paths, timings = {}, {config: [] for config in configurations}
    t_start = STAGE_TIMES[source]

    def solve(method: str, steps: int) -> Tensor:
        return _fixed_step_integration(starts, inference.velocity, t_start, 1.0, steps,
                                       rk4=method == "RK4", return_path=True)

    def synchronize() -> None:
        if z.is_cuda:
            torch.cuda.synchronize(z.device)

    for config in configurations:
        paths[config] = solve(*config)  # 同时预热各配置，解码和指标计算在计时之外。
    for repeat in range(repeats):
        offset = repeat % len(configurations)
        for config in configurations[offset:] + configurations[:offset]:
            synchronize()
            begin = perf_counter()
            solve(*config)
            synchronize()
            timings[config].append(perf_counter() - begin)

    fine = rk4_integration(starts, inference.velocity, t_start, 1.0, 400)
    coarse = rk4_integration(starts, inference.velocity, t_start, 1.0, 200)

    def endpoint_rmse(a: Tensor, b: Tensor) -> float:
        return (a.double() - b.double()).square().mean().sqrt().item()

    rows = {}
    for config, path in paths.items():
        # 统一用 10 个等间隔位移比较转角，另保留各求解器原始步长的转角。
        common_path = path[::config[1] // 10]
        prediction = (path[-1], *inference.decode(path[-1]))
        scores = [v for pred, truth, width in zip(prediction, spaces, bandwidths)
                  for v in distribution_distances(pred, truth[observed], width)]
        rows[config] = (scores, mean_turn_degrees(common_path), median(timings[config]),
                        mean_turn_degrees(path), endpoint_rmse(path[-1], fine))

    lines = [
        "# Euler 与 RK4 积分消融", "",
        f"同一冻结速度场，{len(starts)} 个留出 {STAGES[source]} 起点，{int(observed.sum())} 个留出 PDR。"
        f"积分区间为 [{t_start:g}, 1]，设备为 `{z.device}`。",
        f"耗时为每组预热后对同一批起点积分 {repeats} 次的中位数，包含轨迹记录。",
        "主表转角使用共同伪时间网格的相邻 16 维位移，每条轨迹取 10 个等间隔位移。", "",
        "| 积分方法 | 步数 | 终点 MMD (潜空间) | 终点 Energy | 平均转角 (°) | 推理耗时 (秒) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for (method, steps), (scores, angle, seconds, _, _) in rows.items():
        lines.append(f"| {method} | {steps} | {scores[0]:.6f} | {scores[1]:.6f} | {angle:.6f} | {seconds:.6f} |")
    lines += ["", "## NPX 与数值误差", "",
              "| 积分方法 | 步数 | 血浆 MMD | 血浆 Energy | 玻璃体 MMD | 玻璃体 Energy | 原始步间转角 (°) | 相对 RK4 400 步的终点 RMSE |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (method, steps), (scores, _, _, angle, error) in rows.items():
        cells = " | ".join(f"{value:.6g}" for value in (*scores[2:], angle, error))
        lines.append(f"| {method} | {steps} | {cells} |")
    euler, rk20, rk50 = (rows[config] for config in (("Euler", 200), ("RK4", 20), ("RK4", 50)))
    lines += [
        "", "## 分析", "",
        f"- RK4 50 步与 Euler 200 步的潜空间终点 MMD 绝对差为 {abs(rk50[0][0]-euler[0][0]):.6g}。"
        f"共享网格的平均转角分别为 {rk50[1]:.6g}° 和 {euler[1]:.6g}°。",
        f"- RK4 50 步与 Euler 200 步各调用速度场 200 次。积分耗时中位数分别为 "
        f"{rk50[2]:.6g} 秒和 {euler[2]:.6g} 秒。",
        f"- RK4 从 20 步增加至 50 步，距高分辨率参照的终点 RMSE 从 {rk20[4]:.6g} 变为 {rk50[4]:.6g}。"
        f"参照细化的差异（RK4 200 步对 400 步）为 {endpoint_rmse(coarse, fine):.6g}。",
        "- MMD 和 Energy 衡量终点分布与观察队列的距离。判断数值收敛应查看积分步长缩小时相对高分辨率参照的误差。",
    ]
    return "\n".join(lines) + "\n"


@torch.no_grad()
def evaluate(z: Tensor, y: Tensor, npx: tuple[Tensor, Tensor], is_test: Tensor,
             flows: dict[bool, ODEInference], full_paths: dict[bool, Tensor], *,
             flow_labels: dict[bool, str] | None = None) -> dict:
    train, assessment = ~is_test, {}
    decoder = next(iter(flows.values()))
    labels = FLOW_LABELS if flow_labels is None else flow_labels
    for legs in (((0, 1),), ((1, 2),), TRANSITIONS):
        source, target = legs[0][0], legs[-1][1]
        source_test, target_test = is_test & (y == source), is_test & (y == target)
        z0 = z[source_test]
        mean_shift = z0
        for a, b in legs:
            shift = z[train & (y == b)].mean(0) - z[train & (y == a)].mean(0)
            mean_shift = mean_shift + shift
        candidates = {"No Shift": z0, "Mean Shift": mean_shift}
        for use_sinkhorn, inference in flows.items():
            # t=0.5 和 t=1 均读取同一次完整积分，真实 Non-DR 仅用于单独评估第二段。
            flow = (full_paths[use_sinkhorn][target * inference.steps] if source == 0
                    else inference.integrate(z0, target, source_stage=source))
            candidates[labels[use_sinkhorn]] = flow
        train_reference = ~is_test & ((y == source) | (y == target))
        spaces = (z, *npx)
        bandwidths = [rbf_bandwidth(x[train_reference]) for x in spaces]
        truth = [x[target_test] for x in spaces]
        path = " -> ".join(STAGES[i] for i in (source, *(leg[1] for leg in legs)))
        print(f"\n{path} | held-out source={len(z0)}, target={len(truth[0])}")
        print(f"{'Method':<34}" + "".join(f"{h:>17}" for h in METRIC_COLUMNS))
        assessment[path] = {}
        for method, generated in candidates.items():
            prediction = (generated, *decoder.decode(generated))
            if any(not torch.isfinite(x).all() for x in prediction):
                raise FloatingPointError(f"{method} 的潜变量或 NPX 包含非有限值")
            values = [score for x, ref, width in zip(prediction, truth, bandwidths)
                      for score in distribution_distances(x, ref, width)]
            assessment[path][method] = values
            print(f"{method:<34}" + "".join(f"{value:17.6f}" for value in values))
    return assessment


@torch.no_grad()
def plot_holdout_paths(output_dir: Path, z: Tensor, y: Tensor, is_test: Tensor,
                       inference: ODEInference, path: Tensor) -> dict:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    reference = z[~is_test].double()
    center = reference.mean(0)
    _, singular, components = torch.linalg.svd(reference - center, full_matrices=False)
    explained = singular.square() / singular.square().sum()

    def project(points: Tensor) -> np.ndarray:
        return ((points.double() - center) @ components[:2].T).cpu().numpy()

    # 按起点到训练 Non-DM 中心的距离取四分位秩，仅使用积分前的信息。
    source_center = z[~is_test & (y == 0)].mean(0)
    order = (path[0] - source_center).norm(dim=1).argsort(stable=True)
    ranks = torch.linspace(0.25, 0.75, 3, device=z.device).mul(len(order) - 1).round().long()
    selected = order[ranks.unique()]
    non_dr = project(z[is_test & (y == 1)])
    pdr = project(z[is_test & (y == 2)])
    midpoint = inference.steps
    path_xy = project(path)
    fig = Figure(figsize=(10.8, 5.4), layout="constrained")
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2, sharex=True, sharey=True)
    left.scatter(*non_dr.T, c="#527A9F", s=27, alpha=0.65, label="Observed Non-DR")
    left.scatter(*pdr.T, c="#9C749A", marker="D", s=27, alpha=0.55, label="Observed PDR")
    for i, (points, color) in enumerate(zip(path_xy[:, selected.tolist()].transpose(1, 0, 2),
                                             ("#007B78", "#CB631E", "#305FBE")), 1):
        left.plot(*points.T, color=color, lw=2, label=f"Non-DM patient {i}")
        for step, marker in ((0, "o"), (midpoint, "s"), (-1, "^")):
            left.scatter(*points[step], c=color, marker=marker, s=57, edgecolors="white",
                         linewidths=0.8, zorder=4)
    left.set_title("Continuous paths from t = 0 to t = 1", loc="left")
    left.legend(loc="best", fontsize=8, framealpha=0.9)
    right.scatter(*non_dr.T, c="#527A9F", s=39, label=f"Observed Non-DR (n={len(non_dr)})")
    right.scatter(*path_xy[midpoint].T, c="#CF672B", marker="s", s=41,
                  label=f"Generated at t = 0.5 (n={path.shape[1]})")
    right.set_title("Midpoint distribution", loc="left")
    right.legend(loc="best", fontsize=8, framealpha=0.9)
    for ax in (left, right):
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel(f"PC1 ({explained[0]:.1%})")
    left.set_ylabel(f"PC2 ({explained[1]:.1%})")
    fig.suptitle("Non-DM to Non-DR to PDR  |  o: t=0,  square: t=0.5,  triangle: t=1",
                 fontsize=14, fontweight="bold")
    fig.savefig(output_dir / "continuous_trajectories.png", dpi=220)
    return {
        "selected_non_dm_cohort_indices_1based": (selected + 1).tolist(),
        "stage_times": dict(zip(STAGES, STAGE_TIMES)),
        "midpoint_sample_count": path.shape[1],
        "observed_non_dr_sample_count": len(non_dr),
        "pca_explained_variance_ratio": explained[:2].tolist(),
    }


def train_flow(z: Tensor, y: Tensor, ae: OptimalAE, stats: tuple[NPXStats, NPXStats], *,
               use_sinkhorn: bool, seed: int, lr: float, epsilon: float | None,
               sinkhorn_iterations: int, epochs: int, batch_size: int,
               steps: int, solver: str = DEFAULT_INFERENCE_SOLVER) -> tuple[ODEInference, list[float]]:
    # 两个条件使用同样的初始权重、批次源样本顺序和时间采样。
    torch.manual_seed(seed)
    velocity = VelocityNetwork().to(z.device)
    trainer = FlowMatchingTrainer(velocity, lr, epsilon, sinkhorn_iterations, use_sinkhorn, seed)
    print(f"训练 {FLOW_LABELS[use_sinkhorn]}", flush=True)
    losses = trainer.fit(z, y, epochs, batch_size)
    return ODEInference(velocity, ae, stats, steps, solver=solver), losses


def parse_bool(value: str) -> bool:
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    raise argparse.ArgumentTypeError("应为 True 或 False")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "数据")
    parser.add_argument("--test-split", type=Path, default=ROOT / "dr_trajectory/protein131_frozen/test.csv",
                        help="与 AE 训练对应的历史留出患者 CSV")
    parser.add_argument("--ae-checkpoint", type=Path, required=True, help="OptimalAE 的 state_dict")
    parser.add_argument("--velocity-checkpoint", type=Path,
                        help="已训练连续速度场的 state_dict，提供时仅运行积分消融")
    parser.add_argument("--source-stage", choices=["Non-DM", "Non-DR"], default="Non-DM",
                        help="积分消融的留出起点阶段")
    parser.add_argument("--timing-repeats", type=int, default=15, help="积分耗时测量的重复次数")
    parser.add_argument("--preprocessing", type=Path, help="默认使用权重同目录的 preprocessing.npz")
    parser.add_argument("--epsilon", type=float, help="平方潜距离单位；默认各段用训练跨组距离平方中位数的 0.1 倍")
    parser.add_argument("--sinkhorn-iterations", type=int, default=2000)
    parser.add_argument("--use_sinkhorn", "--use-sinkhorn", type=parse_bool, default=True,
                        nargs="?", const=True, help="True 训练软配对 FM；False 训练随机配对 FM")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ode-solver", choices=("rk4", "euler"), default=DEFAULT_INFERENCE_SOLVER,
                        help="常规推理用 RK4，复跑历史评估可显式指定 euler")
    parser.add_argument("--ode-steps", type=int, default=DEFAULT_INFERENCE_STEPS // 2,
                        help="每个半区间的积分步数，默认 25，全程 50")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="例如 cpu 或 cuda")
    parser.add_argument("--output-dir", type=Path, help="导出训练权重、三条路线的指标与连续轨迹图，或积分消融报告")
    args = parser.parse_args()
    if args.timing_repeats < 1:
        parser.error("--timing-repeats 必须为正")
    if min(args.epochs, args.batch_size, args.ode_steps, args.sinkhorn_iterations) < 1:
        parser.error("训练轮数、批量大小、ODE 步数和 Sinkhorn 迭代次数必须为正")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr 必须为有限正数")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    if args.velocity_checkpoint is not None:
        if not args.velocity_checkpoint.is_file():
            parser.error(f"速度场权重不存在：{args.velocity_checkpoint}")
        velocity = VelocityNetwork().to(device)
        velocity.load_state_dict(
            torch.load(args.velocity_checkpoint, map_location=device, weights_only=True), strict=True,
        )
        velocity.eval().requires_grad_(False)

    print("任务：群体反事实状态迁移（横断面队列）。积分时间为归一化伪时间。", flush=True)
    preprocessing = args.preprocessing or args.ae_checkpoint.with_name("preprocessing.npz")
    ae, stats, data, npx, is_test = load_data_and_ae(
        args.data_dir, args.test_split, args.ae_checkpoint, preprocessing, device)
    z, y = LatentExtractor(ae).extract_latents(DataLoader(data, batch_size=args.batch_size, shuffle=False))
    is_test = is_test.to(device)
    npx = tuple(x.to(device) for x in npx)
    if args.velocity_checkpoint is not None:
        report = compare_integrators(ODEInference(velocity, ae, stats), z, y, npx, is_test,
                                     STAGES.index(args.source_stage), args.timing_repeats)
        output_dir = args.output_dir or ROOT / "output" / "solver_ablation"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "solver_ablation.md").write_text(report, encoding="utf-8")
        print(report)
        return

    cohort_sizes = {}
    for name, mask in (("train", ~is_test), ("holdout", is_test)):
        counts = torch.bincount(y[mask], minlength=len(STAGES)).tolist()
        if min(counts) < 1:
            raise ValueError(f"{name} 需要覆盖全部三个阶段，实际计数为 {counts}")
        cohort_sizes[name] = dict(zip(STAGES, counts))
        print(f"{name} | " + ", ".join(f"{stage}={n}" for stage, n in zip(STAGES, counts)), flush=True)

    modes = (args.use_sinkhorn,)
    trained = {
        mode: train_flow(z[~is_test], y[~is_test], ae, stats, use_sinkhorn=mode, seed=args.seed,
                         lr=args.lr, epsilon=args.epsilon, sinkhorn_iterations=args.sinkhorn_iterations,
                         epochs=args.epochs, batch_size=args.batch_size, steps=args.ode_steps,
                         solver=args.ode_solver)
        for mode in modes
    }
    flows = {mode: run[0] for mode, run in trained.items()}
    starts = z[is_test & (y == 0)]
    full_paths = {mode: inference.integrate(starts, 2, return_path=True)
                  for mode, inference in flows.items()}
    solver_name = "RK4" if args.ode_solver == "rk4" else "Euler"
    print(f"评估：{solver_name} 连续积分 {2 * args.ode_steps} 步，"
          f"t=0.5 读取同一轨迹第 {args.ode_steps} 步。"
          "历史留出。NPX 缺失值使用 AE 训练中位数填补。"
          "各方法共用训练集确定的 RBF 带宽，距离越小越好。")
    assessment = evaluate(z, y, npx, is_test, flows, full_paths)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(flows[args.use_sinkhorn].velocity.state_dict(), args.output_dir / "velocity.pt")
        rows = [{"Transition": path, "Method": method, **dict(zip(METRIC_COLUMNS, scores))}
                for path, methods in assessment.items() for method, scores in methods.items()]
        pd.DataFrame(rows).to_csv(args.output_dir / "comparison.csv", index=False, encoding="utf-8-sig")
        mode = args.use_sinkhorn
        diagnostics = plot_holdout_paths(args.output_dir, z, y, is_test, flows[mode], full_paths[mode])
        info = {
            "settings": {**vars(args), "ode_total_steps": 2 * args.ode_steps},
            "cohort_sizes": cohort_sizes,
            "training_cfm_mse": {FLOW_LABELS[mode]: run[1] for mode, run in trained.items()},
            "trajectory_diagnostics": diagnostics,
        }
        (args.output_dir / "run_details.json").write_text(
            json.dumps(info, default=str, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
