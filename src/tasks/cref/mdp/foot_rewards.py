"""Foot-related rewards adapted from the AME Parkour task."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from .foothold_goal import _sole_support_quality

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _contact_mask(sensor: ContactSensor, force_threshold: float) -> torch.Tensor:
  """Return per-foot contact state, including all recorded physics substeps."""
  data = sensor.data
  if data.force_history is not None:
    force_magnitude = torch.norm(data.force_history, dim=-1).amax(dim=2)
  else:
    assert data.force is not None
    force_magnitude = torch.norm(data.force, dim=-1)
  return force_magnitude > force_threshold


def feet_air_time_positive_biped(
  env: ManagerBasedRlEnv,
  command_name: str,
  sensor_name: str,
  threshold: float = 0.6,
) -> torch.Tensor:
  """Reward single-foot support while a planar motion command is active."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  assert data.current_air_time is not None
  assert data.current_contact_time is not None

  in_contact = data.current_contact_time > 0.0
  in_mode_time = torch.where(in_contact, data.current_contact_time, data.current_air_time)
  single_stance = torch.sum(in_contact.int(), dim=1) == 1
  reward = torch.min(
    torch.where(single_stance.unsqueeze(-1), in_mode_time, torch.zeros_like(in_mode_time)),
    dim=1,
  ).values
  reward = torch.clamp(reward, max=threshold)

  command = env.command_manager.get_command(command_name)
  assert command is not None
  moving = torch.norm(command[:, :2], dim=1) > 0.1
  return reward * moving.float()


def air_time_variance_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize asymmetric left/right air and contact durations."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.last_air_time is None or data.last_contact_time is None:
    raise RuntimeError("Contact sensor must track air time for foot timing rewards.")
  air_var = torch.var(torch.clamp(data.last_air_time, max=0.5), dim=1)
  contact_var = torch.var(torch.clamp(data.last_contact_time, max=0.5), dim=1)
  return air_var + contact_var


def feet_slide(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize horizontal foot velocity while the foot is in contact."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]
  in_contact = _contact_mask(sensor, force_threshold=1.0)
  foot_vel_xy = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
  return torch.sum(torch.norm(foot_vel_xy, dim=-1) * in_contact, dim=1)


def feet_orientation_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 1.0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize tilted foot soles while they are in contact."""
  asset: Entity = env.scene[asset_cfg.name]
  sensor: ContactSensor = env.scene[sensor_name]

  foot_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  num_envs, num_feet, _ = foot_quat_w.shape
  gravity_w = asset.data.gravity_vec_w
  if gravity_w.ndim == 1:
    gravity_w = gravity_w.view(1, 1, 3).expand(num_envs, num_feet, 3)
  else:
    gravity_w = gravity_w.unsqueeze(1).expand(num_envs, num_feet, 3)
  projected_gravity = quat_apply_inverse(
    foot_quat_w.reshape(-1, 4), gravity_w.reshape(-1, 3)
  ).reshape(num_envs, num_feet, 3)

  foot_tilt = torch.linalg.vector_norm(projected_gravity[..., :2], dim=-1)
  return torch.sum(
    foot_tilt * _contact_mask(sensor, force_threshold).float(),
    dim=1,
  )


def landing_foot_quality(
  env: ManagerBasedRlEnv,
  contact_sensor_name: str,
  sole_sensor_names: tuple[str, ...],
  asset_cfg: SceneEntityCfg,
  ray_origin_height: float = 0.01,
  landing_window_s: float = 0.20,
  min_air_time_s: float = 0.08,
  support_tolerance: float = 0.01,
  support_sigma: float = 0.02,
  flat_tolerance_deg: float = 5.0,
  flat_scale_deg: float = 15.0,
  flat_weight: float = 0.5,
  edge_weight: float = 0.5,
  minimum_support_coverage: float = 0.8,
  bad_tilt_deg: float = 10.0,
  force_threshold: float = 1.0,
) -> torch.Tensor:
  """Penalize tilted or poorly supported feet during the touchdown window.

  Each foot owns a sole-aligned ray grid. A ray is well supported when it hits
  terrain close to the sole plane. Besides mean coverage, the worst of the toe,
  heel, left, and right grid edges is penalized so half-supported edge landings
  cannot be hidden by averaging over the rest of the sole.
  """
  if ray_origin_height < 0.0:
    raise ValueError("ray_origin_height must be non-negative.")
  if landing_window_s <= 0.0:
    raise ValueError("landing_window_s must be positive.")
  if min_air_time_s < 0.0:
    raise ValueError("min_air_time_s must be non-negative.")
  if support_tolerance < 0.0:
    raise ValueError("support_tolerance must be non-negative.")
  if support_sigma <= 0.0:
    raise ValueError("support_sigma must be positive.")
  if flat_tolerance_deg < 0.0 or flat_scale_deg <= 0.0:
    raise ValueError("flat angle tolerance must be non-negative and scale positive.")
  if not 0.0 <= minimum_support_coverage <= 1.0:
    raise ValueError("minimum_support_coverage must lie in [0, 1].")

  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[contact_sensor_name]
  contact_data = contact_sensor.data
  if contact_data.current_contact_time is None or contact_data.last_air_time is None:
    raise RuntimeError(
      f"Contact sensor '{contact_sensor_name}' must track air time."
    )

  foot_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
  num_envs, num_feet, _ = foot_quat_w.shape
  if len(sole_sensor_names) != num_feet:
    raise ValueError(
      "landing_foot_quality requires one sole sensor per configured foot, got "
      f"{len(sole_sensor_names)} sensors for {num_feet} feet."
    )
  if contact_data.current_contact_time.shape[1] != num_feet:
    raise ValueError(
      "landing_foot_quality requires matching contact slots and feet, got "
      f"{contact_data.current_contact_time.shape[1]} slots for {num_feet} feet."
    )

  sole_sensors: list[RayCastSensor] = []
  for sensor_name in sole_sensor_names:
    sensor = env.scene[sensor_name]
    if not isinstance(sensor, RayCastSensor):
      raise TypeError(f"Sole sensor '{sensor_name}' must be a RayCastSensor.")
    sole_sensors.append(sensor)

  num_rays = sole_sensors[0].num_rays
  if any(sensor.num_rays != num_rays for sensor in sole_sensors):
    raise ValueError("All sole ray sensors must use the same ray pattern.")
  distances = torch.stack(
    tuple(sensor.data.distances for sensor in sole_sensors), dim=1
  )
  if distances.shape != (num_envs, num_feet, num_rays):
    raise ValueError(
      "Unexpected stacked sole-ray shape: "
      f"got {tuple(distances.shape)}, expected {(num_envs, num_feet, num_rays)}."
    )

  pattern = sole_sensors[0].cfg.pattern
  if not hasattr(pattern, "size") or not hasattr(pattern, "resolution"):
    raise TypeError("landing_foot_quality requires grid-pattern sole sensors.")
  support_coverage, worst_edge_coverage, _ = _sole_support_quality(
    distances=distances,
    grid_size=pattern.size,
    grid_resolution=pattern.resolution,
    ray_origin_height=ray_origin_height,
    support_tolerance=support_tolerance,
    support_sigma=support_sigma,
  )
  support_cost = torch.square(1.0 - support_coverage)
  support_cost += edge_weight * torch.square(1.0 - worst_edge_coverage)

  local_up = torch.zeros(
    (num_envs, num_feet, 3), device=env.device, dtype=foot_quat_w.dtype
  )
  local_up[..., 2] = 1.0
  foot_up_w = quat_apply(
    foot_quat_w.reshape(-1, 4), local_up.reshape(-1, 3)
  ).reshape(num_envs, num_feet, 3)
  tilt_angle = torch.acos(torch.clamp(foot_up_w[..., 2], min=-1.0, max=1.0))
  flat_tolerance = math.radians(flat_tolerance_deg)
  flat_scale = math.radians(flat_scale_deg)
  flat_cost = torch.square(
    torch.clamp(tilt_angle - flat_tolerance, min=0.0) / flat_scale
  )
  flat_cost = torch.clamp(flat_cost, max=1.0)

  landing = (
    (contact_data.current_contact_time > 0.0)
    & (contact_data.current_contact_time <= landing_window_s + 1.0e-8)
    & (contact_data.last_air_time >= min_air_time_s)
    & _contact_mask(contact_sensor, force_threshold)
  )
  landing_f = landing.float()
  cost_per_foot = flat_weight * flat_cost + support_cost
  cost = torch.sum(cost_per_foot * landing_f, dim=1)

  landing_count = torch.clamp(torch.sum(landing_f), min=1.0)
  tilt_deg = torch.rad2deg(tilt_angle)
  bad_landing = (
    (support_coverage < minimum_support_coverage)
    | (tilt_deg > bad_tilt_deg)
  ) & landing
  env.extras["log"]["Metrics/landing_tilt_deg"] = (
    torch.sum(tilt_deg * landing_f) / landing_count
  )
  env.extras["log"]["Metrics/sole_support_coverage"] = (
    torch.sum(support_coverage * landing_f) / landing_count
  )
  env.extras["log"]["Metrics/worst_edge_coverage"] = (
    torch.sum(worst_edge_coverage * landing_f) / landing_count
  )
  env.extras["log"]["Metrics/bad_landing_rate"] = (
    torch.sum(bad_landing.float()) / landing_count
  )
  return cost


def feet_stumble(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  """Return one when tangential foot force dominates vertical support force."""
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  forces_z = torch.abs(sensor.data.force[..., 2])
  forces_xy = torch.linalg.vector_norm(sensor.data.force[..., :2], dim=-1)
  return torch.any(forces_xy > 4.0 * forces_z, dim=1).float()


def feet_too_near(
  env: ManagerBasedRlEnv,
  threshold: float,
  asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Penalize the distance by which the two feet are closer than a threshold."""
  asset: Entity = env.scene[asset_cfg.name]
  feet_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  distance = torch.norm(feet_pos[:, 0] - feet_pos[:, 1], dim=-1)
  return (threshold - distance).clamp(min=0.0)
