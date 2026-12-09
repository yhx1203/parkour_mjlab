"""Targeted shoulder posture costs for CReF."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def shoulder_roll_inward_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    min_outward_angle: float = 0.10,
    angle_scale: float = 0.20,
) -> torch.Tensor:
    """Penalize actual shoulder roll below a minimum outward angle.

    ``asset_cfg`` must select left then right shoulder roll in that order.
    Positive left roll and negative right roll mean outward rotation on G1.
    Return an unweighted cost; RewardManager applies the negative weight and dt.
    """
    if not math.isfinite(min_outward_angle) or min_outward_angle < 0.0:
        raise ValueError("min_outward_angle must be finite and non-negative.")
    if not math.isfinite(angle_scale) or angle_scale <= 0.0:
        raise ValueError("angle_scale must be finite and positive.")

    robot = env.scene[asset_cfg.name]
    roll = robot.data.joint_pos[:, asset_cfg.joint_ids]
    if roll.ndim != 2 or roll.shape[1] != 2:
        raise ValueError("Select exactly the left and right shoulder roll joints.")
    outward = torch.stack((roll[:, 0], -roll[:, 1]), dim=-1)
    shortfall = torch.clamp(min_outward_angle - outward, min=0.0)

    log = env.extras["log"]
    log["Metrics/shoulder_roll_left"] = roll[:, 0].mean()
    log["Metrics/shoulder_roll_right"] = roll[:, 1].mean()
    log["Metrics/shoulder_roll_inward_fraction"] = (
        outward < min_outward_angle
    ).float().mean()
    return torch.square(shortfall / angle_scale).sum(dim=-1)
