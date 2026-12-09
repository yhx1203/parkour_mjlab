"""Independent XY/height scoring for the existing contact-driven footholds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.reward_manager import RewardTermCfg

from src.tasks.cref.mdp.foothold_goal import sampled_foothold_placement

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class FootholdPositionRewardCfg:
    """Distances in metres; the manager applies the outer weight and dt."""

    xy_penalty_scale: float = 0.20
    height_penalty_scale: float = 0.10
    xy_accuracy_scale: float = 0.05
    height_accuracy_scale: float = 0.03
    max_penalty: float = 4.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")


_DEFAULT_POSITION_CFG = FootholdPositionRewardCfg()


def touchdown_position_components(
    position_error: torch.Tensor,
    cfg: FootholdPositionRewardCfg = _DEFAULT_POSITION_CFG,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return XY error, absolute height error, smooth bonus and bounded cost.

    The bonus has no hard hit boundary. The cost keeps distinguishing misses
    beyond 20 cm, saturating only at the configured total normalized error.
    """
    xy_error = torch.linalg.vector_norm(position_error[..., :2], dim=-1)
    height_error = torch.abs(position_error[..., 2])
    bonus = torch.exp(
        -torch.square(xy_error / cfg.xy_accuracy_scale)
        - torch.square(height_error / cfg.height_accuracy_scale)
    )
    penalty = torch.clamp(
        xy_error / cfg.xy_penalty_scale + height_error / cfg.height_penalty_scale,
        max=cfg.max_penalty,
    )
    return xy_error, height_error, bonus, penalty


class position_foothold_placement(sampled_foothold_placement):
    """Reuse V11's planner and replace only the first-touchdown score."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._reward_weight = cfg.weight
        self._position_cfg = _DEFAULT_POSITION_CFG
        self._uphill_threshold = 0.02

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        *,
        position_cfg: FootholdPositionRewardCfg = _DEFAULT_POSITION_CFG,
        **kwargs,
    ) -> torch.Tensor:
        self._position_cfg = position_cfg
        self._uphill_threshold = kwargs.get("step_transition_height_threshold", 0.02)
        return super().__call__(env, **kwargs)

    def _score_touchdown(
        self,
        *,
        env: ManagerBasedRlEnv,
        foot_pos_w: torch.Tensor,
        target_pos_w: torch.Tensor,
        target_distance: torch.Tensor,
        distance_scale: float,
        distance_gate: torch.Tensor,
        orientation_factor: torch.Tensor,
        support_factor: torch.Tensor,
        score_mask: torch.Tensor,
        active: torch.Tensor,
    ) -> torch.Tensor:
        del target_distance, distance_scale, distance_gate
        del orientation_factor, support_factor
        cfg = self._position_cfg
        scored = score_mask & active[:, None]
        # Inactive or missing targets must contribute neither errors nor cost.
        error = torch.where(scored[..., None], foot_pos_w - target_pos_w, 0.0)
        xy_error, height_error, bonus, penalty = touchdown_position_components(
            error, cfg
        )
        bonus = torch.where(scored, bonus, 0.0)
        penalty = torch.where(scored, penalty, 0.0)
        hit = (
            (xy_error <= cfg.xy_accuracy_scale)
            & (height_error <= cfg.height_accuracy_scale)
            & scored
        )
        assert self._target_pos_s is not None
        # The locked target's Z relative to its planning-time support foot
        # identifies ascent before touchdown switches target ownership.
        uphill = self._target_pos_s[..., 2] > self._uphill_threshold
        log = env.extras["log"]
        for prefix, mask in (
            ("Metrics/foothold_position", scored),
            ("Metrics/foothold_position_up", scored & uphill),
        ):
            count = mask.sum().float()
            denominator = count.clamp_min(1.0)
            xy_sum = torch.where(mask, xy_error, 0.0).sum()
            height_sum = torch.where(mask, height_error, 0.0).sum()
            hits = (hit & mask).sum().float()
            log[f"{prefix}_touchdowns"] = count
            log[f"{prefix}_hits"] = hits
            log[f"{prefix}_xy_error_sum"] = xy_sum
            log[f"{prefix}_height_error_sum"] = height_sum
            log[f"{prefix}_xy_error"] = xy_sum / denominator
            log[f"{prefix}_height_error"] = height_sum / denominator
            log[f"{prefix}_hit_rate"] = hits / denominator

        scale = self._reward_weight
        if env.cfg.scale_rewards_by_dt:
            scale *= self.step_dt
        log["Metrics/foothold_position_bonus"] = bonus.sum(dim=1).mean() * scale
        log["Metrics/foothold_position_penalty"] = -penalty.sum(dim=1).mean() * scale
        return bonus - penalty
