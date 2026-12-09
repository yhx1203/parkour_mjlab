from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .terrain_velocity_command import UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


class RewardWeightStage(TypedDict):
  step: int
  weight: float


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
  move_up_terrain_fraction: float = 0.5,
  move_up_command_fraction: float | None = None,
  move_down_command_fraction: float = 0.5,
  move_down_terrain_fraction: float | None = None,
  command_threshold: float = 0.1,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute forward progress along the fixed parkour lane. Using Euclidean
  # distance lets sideways drift or turning count as curriculum progress.
  forward_progress = (
    asset.data.root_link_pos_w[env_ids, 0] - env.scene.env_origins[env_ids, 0]
  )
  forward_progress = torch.clamp(forward_progress, min=0.0)
  command_speed = torch.norm(command[env_ids, :2], dim=1)
  commanded_distance = command_speed * env.max_episode_length_s
  active_command = command_speed > command_threshold

  # Robots that walked far enough progress to harder terrains.
  terrain_up_distance = torch.full_like(
    forward_progress,
    terrain_generator.size[0] * move_up_terrain_fraction,
  )
  if move_up_command_fraction is not None:
    command_up_distance = commanded_distance * move_up_command_fraction
    move_up_distance = torch.minimum(terrain_up_distance, command_up_distance)
  else:
    move_up_distance = terrain_up_distance
  successful = ~env.termination_manager.terminated[env_ids]
  move_up = active_command & (forward_progress > move_up_distance) & successful

  # Robots that walked less than half of their required distance go to simpler
  # terrains.
  move_down_distance = commanded_distance * move_down_command_fraction
  if move_down_terrain_fraction is not None:
    terrain_down_distance = torch.full_like(
      forward_progress,
      terrain_generator.size[0] * move_down_terrain_fraction,
    )
    move_down_distance = torch.minimum(move_down_distance, terrain_down_distance)
  move_down = active_command & (forward_progress < move_down_distance)
  move_down *= ~move_up

  terrain_curriculum_stats: dict[str, torch.Tensor] = {}

  # Update terrain levels.
  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  terrain_types = terrain.terrain_types
  sub_terrain_names = list(terrain_generator.sub_terrains.keys())
  proportions = torch.tensor(
    [cfg.proportion for cfg in terrain_generator.sub_terrains.values()],
    device=levels.device,
    dtype=torch.float,
  )
  cumulative_proportions = torch.cumsum(proportions / proportions.sum(), dim=0)
  column_fractions = (
    torch.arange(terrain_generator.num_cols, device=levels.device, dtype=torch.float)
    / terrain_generator.num_cols
    + 0.001
  )
  # terrain_types contains column IDs. Map each column to the sub-terrain type
  # selected by TerrainGenerator._generate_curriculum_terrains.
  column_sub_terrain_ids = torch.sum(
    column_fractions.unsqueeze(1) >= cumulative_proportions.unsqueeze(0), dim=1
  ).clamp(max=len(sub_terrain_names) - 1)
  sub_terrain_ids = column_sub_terrain_ids[terrain_types]
  for type_id, terrain_name in enumerate(sub_terrain_names):
    type_mask = sub_terrain_ids == type_id
    terrain_curriculum_stats[f"{terrain_name}_level"] = (
      torch.mean(levels[type_mask])
      if torch.any(type_mask)
      else torch.zeros((), device=levels.device)
    )
  setattr(env, "_cref_terrain_curriculum_stats", terrain_curriculum_stats)

  non_flat_type_ids = [
    i for i, name in enumerate(sub_terrain_names) if name != "flat"
  ]
  if non_flat_type_ids:
    non_flat_mask = torch.zeros_like(terrain_types, dtype=torch.bool)
    for type_id in non_flat_type_ids:
      non_flat_mask |= sub_terrain_ids == type_id
    return (
      torch.mean(levels[non_flat_mask])
      if torch.any(non_flat_mask)
      else torch.mean(levels)
    )

  return torch.mean(levels)


def terrain_curriculum_stat(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  stat_name: str,
) -> torch.Tensor:
  """Return a per-terrain diagnostic computed by terrain_levels_vel."""
  del env_ids
  stats = getattr(env, "_cref_terrain_curriculum_stats", None)
  if stats is None or stat_name not in stats:
    return torch.zeros((), device=env.device)
  return stats[stat_name]


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter > stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {
    # "lin_vel_x_min": torch.tensor(cfg.ranges.lin_vel_x[0]),
    # "lin_vel_x_max": torch.tensor(cfg.ranges.lin_vel_x[1]),
    # "lin_vel_y_min": torch.tensor(cfg.ranges.lin_vel_y[0]),
    # "lin_vel_y_max": torch.tensor(cfg.ranges.lin_vel_y[1]),
    # "ang_vel_z_min": torch.tensor(cfg.ranges.ang_vel_z[0]),
    # "ang_vel_z_max": torch.tensor(cfg.ranges.ang_vel_z[1]),
  }


def reward_weight(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str,
  weight_stages: list[RewardWeightStage],
) -> torch.Tensor:
  """Update a reward term's weight based on training step stages."""
  del env_ids  # Unused.
  reward_term_cfg = env.reward_manager.get_term_cfg(reward_name)
  for stage in weight_stages:
    if env.common_step_counter > stage["step"]:
      reward_term_cfg.weight = stage["weight"]
  return torch.tensor([reward_term_cfg.weight])
