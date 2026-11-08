# 核心直线路径与 ODE 生成，按 facebookresearch/flow_matching 的公式精简。
# 上游版权为 Meta Platforms, Inc. and affiliates，许可见 LICENSE。
from dataclasses import dataclass

import torch
from torchdiffeq import odeint


@dataclass
class PathSample:
    x_t: torch.Tensor
    dx_t: torch.Tensor


class LinearProbPath:
    def sample(self, x_0, x_1, t):
        # 每个端点对使用一个时间。广播到 [B, ...] 后进行直线插值。
        if x_0.shape != x_1.shape or t.shape != (x_0.shape[0],):
            raise ValueError("端点形状必须一致，t 必须为 [batch_size]。")
        weight = t.reshape(-1, *([1] * (x_0.ndim - 1)))
        x_t = (1 - weight) * x_0 + weight * x_1
        # 对同一对端点求时间导数，得到监督标签。
        return PathSample(x_t=x_t, dx_t=x_1 - x_0)


def integrate(model, x_init, time_grid, step_size=0.01,
              method="midpoint", return_intermediates=False):
    # 求解器沿途查询当前状态的预测速度，逐步得到生成轨迹。
    def velocity(t, x):
        return model(x, t)

    with torch.no_grad():
        trajectory = odeint(
            velocity, x_init, time_grid.to(x_init.device),
            method=method, options={"step_size": step_size},
            atol=1e-5, rtol=1e-5,
        )
    return trajectory if return_intermediates else trajectory[-1]
