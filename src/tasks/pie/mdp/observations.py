from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import RayCastSensor

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def foot_clearance(
    env: ManagerBasedRlEnv,
    sensor_names: tuple[str, ...],
    max_clearance: float = 0.6,
) -> torch.Tensor:
    clearances = []
    for sensor_name in sensor_names:
        sensor: RayCastSensor = env.scene[sensor_name]
        clearance = sensor.data.pos_w[:, 2:3] - sensor.data.hit_pos_w[..., 2]
        miss = sensor.data.distances < 0
        clearance = torch.where(
            miss, torch.full_like(clearance, max_clearance), clearance
        )
        clearances.append(clearance.amin(dim=1, keepdim=True))
    return torch.cat(clearances, dim=1).clamp_(0.0, max_clearance)
