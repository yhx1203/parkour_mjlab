from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, wrap_to_pi
from mjlab.utils.lab_api.string import (
    resolve_matching_names_values,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_linear_velocity(
    env: ManagerBasedRlEnv,
    sigma: float,
    command_name: str,
    low_speed_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Low-speed-aware planar velocity tracking from CReF Table I."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    actual = asset.data.root_link_lin_vel_b
    error = command[:, :2] - actual[:, :2]
    low_speed = (torch.norm(command[:, :2], dim=1) < low_speed_threshold).float()
    l1_error = torch.norm(error, p=1, dim=1)
    l2_error_sq = torch.sum(torch.square(error), dim=1)
    return torch.exp(-(low_speed * l1_error + (1.0 - low_speed) * l2_error_sq) / sigma)


def track_world_forward_velocity(
    env: ManagerBasedRlEnv,
    sigma: float,
    command_name: str,
    lateral_weight: float = 2.0,
    low_speed_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Track speed along the world-frame command and suppress transverse drift."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."

    command_xy = command[:, :2]
    command_speed = torch.norm(command_xy, dim=1)
    forward_axis = command_xy / torch.clamp(command_speed[:, None], min=1.0e-6)
    forward_axis = torch.where(
        (command_speed > 1.0e-6)[:, None],
        forward_axis,
        command_xy.new_tensor((1.0, 0.0)),
    )
    left_axis = torch.stack((-forward_axis[:, 1], forward_axis[:, 0]), dim=1)

    actual_w = asset.data.root_link_lin_vel_w[:, :2]
    actual_forward = torch.sum(actual_w * forward_axis, dim=1)
    actual_lateral = torch.sum(actual_w * left_axis, dim=1)
    error_forward = command_speed - actual_forward
    low_speed = (command_speed < low_speed_threshold).float()
    l1_error = torch.abs(error_forward) + lateral_weight * torch.abs(actual_lateral)
    l2_error_sq = torch.square(error_forward) + lateral_weight * torch.square(
        actual_lateral
    )

    env.extras["log"]["Metrics/world_vel_x"] = torch.mean(actual_w[:, 0])
    env.extras["log"]["Metrics/world_vel_y_abs"] = torch.mean(torch.abs(actual_w[:, 1]))
    return torch.exp(-(low_speed * l1_error + (1.0 - low_speed) * l2_error_sq) / sigma)


def track_angular_velocity(
    env: ManagerBasedRlEnv,
    sigma: float,
    command_name: str,
    turning_only: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Yaw angular-velocity tracking from CReF Table I."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None, f"Command '{command_name}' not found."
    actual = asset.data.root_link_ang_vel_b
    reward = torch.exp(-torch.square(command[:, 2] - actual[:, 2]) / sigma)
    if turning_only:
        command_term = env.command_manager.get_term(command_name)
        turning = getattr(command_term, "is_turning_env", None)
        if turning is None:
            return torch.zeros_like(reward)
        reward *= turning.float()
    return reward


def heading_alignment_reward(
    env: ManagerBasedRlEnv,
    sigma: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward facing the commanded world heading."""
    asset: Entity = env.scene[asset_cfg.name]
    command_term = env.command_manager.get_term(command_name)
    if command_term is not None and hasattr(command_term, "heading_target"):
        target_heading = command_term.heading_target
    else:
        target_heading = torch.zeros(env.num_envs, device=env.device)
    heading_error = wrap_to_pi(target_heading - asset.data.heading_w)
    reward = torch.exp(-torch.square(heading_error) / sigma)

    # Walking-turn samples intentionally leave the fixed world +X heading.
    turning = getattr(command_term, "is_turning_env", None)
    if turning is None:
        turning = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    non_turning = ~turning
    non_turning_float = non_turning.float()
    env.extras["log"]["Metrics/heading_error_abs"] = torch.sum(
        torch.abs(heading_error) * non_turning_float
    ) / torch.clamp(torch.sum(non_turning_float), min=1.0)
    return reward * non_turning_float


def lateral_position_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize drifting away from the current terrain lane centerline."""
    asset: Entity = env.scene[asset_cfg.name]
    lateral_error = asset.data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]
    env.extras["log"]["Metrics/lateral_position_abs"] = torch.mean(
        torch.abs(lateral_error)
    )
    return torch.square(lateral_error)


def orientation_reward(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Projected-gravity orientation reward from CReF Table I."""
    asset: Entity = env.scene[asset_cfg.name]
    if asset_cfg.body_ids:
        body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :].squeeze(1)
        gravity_w = asset.data.gravity_vec_w
        projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
    else:
        projected_gravity_b = asset.data.projected_gravity_b
    return torch.exp(-10.0 * torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1))


def body_orientation_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward flat base orientation (robot being upright).

    If asset_cfg has body_ids specified, computes the projected gravity
    for that specific body. Otherwise, uses the root link projected gravity.
    """
    asset: Entity = env.scene[asset_cfg.name]

    # If body_ids are specified, compute projected gravity for that body.
    if asset_cfg.body_ids:
        body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
        body_quat_w = body_quat_w.squeeze(1)  # [B, 4]
        gravity_w = asset.data.gravity_vec_w  # [3]
        projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)  # [B, 3]
        xy_squared = torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
    else:
        # Use root link projected gravity.
        xy_squared = torch.sum(
            torch.square(asset.data.projected_gravity_b[:, :2]), dim=1
        )
    return xy_squared


def lin_vel_z_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Vertical base velocity penalty term."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_link_lin_vel_b[:, 2])


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Base roll/pitch angular velocity penalty term."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def joint_velocity_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Joint velocity penalty term."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def action_smoothness_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Second-order action smoothness term from CReF Table I."""
    action_acc = (
        env.action_manager.action
        - 2.0 * env.action_manager.prev_action
        + env.action_manager.prev_prev_action
    )
    return torch.sum(torch.square(action_acc), dim=1)


def self_collision_cost(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_threshold: float = 10.0,
) -> torch.Tensor:
    """Penalize self-collisions.

    When the sensor provides force history (from ``history_length > 0``),
    counts substeps where any contact force exceeds *force_threshold*.
    Falls back to the instantaneous ``found`` count otherwise.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    if data.force_history is not None:
        # force_history: [B, N, H, 3]
        force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
        hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
        return hit.sum(dim=-1).float()  # [B]
    assert data.found is not None
    return data.found.squeeze(-1)


def body_angular_velocity_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize excessive body angular velocities."""
    asset: Entity = env.scene[asset_cfg.name]
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
    ang_vel = ang_vel.squeeze(1)
    ang_vel_xy = ang_vel[:, :2]  # Don't penalize z-angular velocity.
    return torch.sum(torch.square(ang_vel_xy), dim=1)


def angular_momentum_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Penalize whole-body angular momentum to encourage natural arm swing."""
    angmom_sensor: BuiltinSensor = env.scene[sensor_name]
    angmom = angmom_sensor.data
    angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
    angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
    env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
    return angmom_magnitude_sq


def feet_air_time(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float = 0.4,
    command_name: str | None = None,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward feet air time."""
    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    air_time = sensor_data.current_air_time
    contact_time = sensor_data.current_contact_time
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.mean(in_contact.float(), dim=1) == 0.5
    mode_time = torch.min(
        torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1
    )[0]
    error = torch.abs(mode_time - threshold)
    reward = torch.clamp(threshold - error, min=0.0)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            scale = (total_command > command_threshold).float()
            reward *= scale
    return reward


def feet_contact_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    standing_threshold: float = 0.1,
) -> torch.Tensor:
    """Reward double support while standing and single support while moving."""
    sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    sensor_data = sensor.data
    assert sensor_data.current_contact_time is not None

    command_magnitude = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
    is_stand = command_magnitude < standing_threshold
    in_contact = sensor_data.current_contact_time > 0.0
    single_contact = torch.sum(in_contact, dim=1) == 1
    double_contact = torch.all(in_contact, dim=1)
    return torch.where(is_stand, double_contact, single_contact).float()


def feet_y_distance_reward(
    env: ManagerBasedRlEnv,
    target_distance: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward the lateral distance between the two feet."""
    asset: Entity = env.scene[asset_cfg.name]
    foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
    if foot_pos_w.shape[1] < 2:
        return torch.zeros(env.num_envs, device=env.device)
    root_pos_w = asset.data.root_link_pos_w
    root_quat_w = asset.data.root_link_quat_w
    foot_rel_w = foot_pos_w - root_pos_w[:, None, :]
    foot_rel_b = quat_apply_inverse(
        root_quat_w[:, None, :].expand(env.num_envs, foot_pos_w.shape[1], 4),
        foot_rel_w,
    )
    foot_y_distance = torch.abs(foot_rel_b[:, 0, 1] - foot_rel_b[:, 1, 1])
    return torch.exp(-10.0 * torch.abs(foot_y_distance - target_distance))


def _fixed_forward_lead_shortfall(
    forward_lead: torch.Tensor,
    min_forward_lead: float,
    max_shortfall_ratio: float,
) -> torch.Tensor:
    """Return the bounded normalized shortfall from a fixed forward lead."""
    if min_forward_lead <= 0.0:
        raise ValueError("min_forward_lead must be positive.")
    if max_shortfall_ratio <= 0.0:
        raise ValueError("max_shortfall_ratio must be positive.")
    return torch.clamp(
        (min_forward_lead - forward_lead) / min_forward_lead,
        min=0.0,
        max=max_shortfall_ratio,
    )


def _forward_lead_by_foot(
    foot_pos_xy: torch.Tensor,
    forward_axis: torch.Tensor,
) -> torch.Tensor:
    """Measure each foot's commanded-direction lead over the opposite foot."""
    if foot_pos_xy.ndim != 3 or foot_pos_xy.shape[1:] != (2, 2):
        raise ValueError("foot_pos_xy must have shape [B, 2, 2].")
    if forward_axis.shape != (foot_pos_xy.shape[0], 2):
        raise ValueError("forward_axis must have shape [B, 2].")
    opposite_foot_pos = foot_pos_xy[:, (1, 0)]
    return torch.sum(
        (foot_pos_xy - opposite_foot_pos) * forward_axis[:, None, :],
        dim=-1,
    )


def touchdown_foot_lead_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    min_forward_lead: float = 0.10,
    min_air_time_s: float = 0.08,
    max_shortfall_ratio: float = 2.0,
    command_threshold: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize a newly landed foot that does not lead the other foot.

    The required lead is a fixed distance along the commanded travel direction,
    independent of the sampled foothold position.  Evaluating only genuine
    touchdown events avoids penalizing the swing foot while it is still passing
    the stance foot.
    """
    if min_air_time_s < 0.0:
        raise ValueError("min_air_time_s must be non-negative.")
    if command_threshold < 0.0:
        raise ValueError("command_threshold must be non-negative.")

    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
    if foot_pos_w.shape[1] != 2:
        raise ValueError(
            "touchdown_foot_lead_penalty requires exactly two foot sites, "
            f"got {foot_pos_w.shape[1]}."
        )

    sensor_data = contact_sensor.data
    if sensor_data.last_air_time is None:
        raise RuntimeError(
            f"Contact sensor '{sensor_name}' must track the last air time."
        )
    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)
    if first_contact.shape[1] < 2 or sensor_data.last_air_time.shape[1] < 2:
        raise ValueError(
            "touchdown_foot_lead_penalty requires two contact-sensor feet."
        )
    genuine_touchdown = first_contact[:, :2] & (
        sensor_data.last_air_time[:, :2] >= min_air_time_s
    )

    command_xy = command[:, :2]
    command_speed = torch.linalg.vector_norm(command_xy, dim=1)
    active = command_speed > command_threshold
    forward_axis = command_xy / torch.clamp(command_speed[:, None], min=1.0e-6)

    # For each possible landing foot, compare it with the opposite stance foot.
    forward_lead = _forward_lead_by_foot(
        foot_pos_xy=foot_pos_w[:, :, :2],
        forward_axis=forward_axis,
    )
    shortfall_ratio = _fixed_forward_lead_shortfall(
        forward_lead=forward_lead,
        min_forward_lead=min_forward_lead,
        max_shortfall_ratio=max_shortfall_ratio,
    )
    scored_touchdown = genuine_touchdown & active[:, None]
    scored_touchdown_f = scored_touchdown.float()
    cost = torch.sum(
        torch.square(shortfall_ratio) * scored_touchdown_f,
        dim=1,
    )

    touchdown_count = torch.clamp(torch.sum(scored_touchdown_f), min=1.0)
    env.extras["log"]["Metrics/touchdown_foot_forward_lead"] = (
        torch.sum(
            torch.where(
                scored_touchdown,
                forward_lead,
                torch.zeros_like(forward_lead),
            )
        )
        / touchdown_count
    )
    env.extras["log"]["Metrics/touchdown_foot_lead_shortfall"] = (
        torch.sum(
            torch.where(
                scored_touchdown,
                shortfall_ratio,
                torch.zeros_like(shortfall_ratio),
            )
        )
        / touchdown_count
    )
    env.extras["log"]["Metrics/touchdown_foot_lead_success"] = (
        torch.sum((scored_touchdown & (forward_lead >= min_forward_lead)).float())
        / touchdown_count
    )
    return cost


def base_height_reward(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    target_height: float,
    support_force_threshold: float = 1.0,
    base_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    foot_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Reward base height relative to the average supporting-foot height."""
    asset: Entity = env.scene[base_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = contact_sensor.data
    assert sensor_data.force is not None

    foot_z = asset.data.site_pos_w[:, foot_cfg.site_ids, 2]
    force_z = torch.abs(sensor_data.force[..., 2])
    if force_z.shape[1] != foot_z.shape[1]:
        num_feet = min(force_z.shape[1], foot_z.shape[1])
        force_z = force_z[:, :num_feet]
        foot_z = foot_z[:, :num_feet]
    support = force_z > support_force_threshold
    support_count = torch.sum(support.float(), dim=1)
    support_sum = torch.sum(foot_z * support.float(), dim=1)
    support_z = support_sum / torch.clamp(support_count, min=1.0)
    fallback_z = torch.min(foot_z, dim=1).values
    support_z = torch.where(support_count > 0.0, support_z, fallback_z)

    if base_cfg.body_ids:
        base_z = asset.data.body_link_pos_w[:, base_cfg.body_ids, 2].squeeze(1)
    else:
        base_z = asset.data.root_link_pos_w[:, 2]
    return torch.exp(-10.0 * torch.abs((base_z - support_z) - target_height))


def feet_air_time_table(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    min_air_time: float = 0.35,
) -> torch.Tensor:
    """Penalize only touchdowns whose preceding air time was too short."""
    if min_air_time < 0.0:
        raise ValueError("min_air_time must be non-negative.")
    sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = sensor.data
    assert sensor_data.last_air_time is not None
    first_contact = sensor.compute_first_contact(dt=env.step_dt).float()
    return torch.sum(
        first_contact * torch.clamp(min_air_time - sensor_data.last_air_time, min=0.0),
        dim=1,
    )


def feet_clearance(
    env: ManagerBasedRlEnv,
    target_height: float,
    command_name: str | None = None,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize deviation from target clearance height, weighted by foot velocity."""
    asset: Entity = env.scene[asset_cfg.name]
    foot_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, N]
    foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
    vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
    delta = torch.abs(foot_z - target_height)  # [B, N]
    cost = torch.sum(delta * vel_norm, dim=1)  # [B]
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            active = (total_command > command_threshold).float()
            cost = cost * active
    return cost


def _step_up_transition_mask(
    foothold_rise: torch.Tensor,
    height_threshold: float,
) -> torch.Tensor:
    """Identify upward foothold transitions above map-noise scale."""
    if height_threshold < 0.0:
        raise ValueError("height_threshold must be non-negative.")
    return foothold_rise > height_threshold


def _smoothstep_clearance_target(
    air_time: torch.Tensor,
    target_clearance: torch.Tensor,
    rise_time_s: float,
) -> torch.Tensor:
    """Ramp a clearance target smoothly from zero to its full value."""
    if rise_time_s <= 0.0:
        raise ValueError("rise_time_s must be positive.")
    progress = torch.clamp(air_time / rise_time_s, min=0.0, max=1.0)
    smooth_progress = torch.square(progress) * (3.0 - 2.0 * progress)
    return target_clearance * smooth_progress


def _swing_clearance_ceiling(
    target_clearance: torch.Tensor,
    step_up_transition: torch.Tensor,
    flat_max_clearance: float,
    step_up_overshoot_margin: float,
) -> torch.Tensor:
    """Return a soft upper clearance bound for each swing."""
    if flat_max_clearance < 0.0 or step_up_overshoot_margin < 0.0:
        raise ValueError("Clearance ceilings and margins must be non-negative.")
    return torch.where(
        step_up_transition,
        target_clearance + step_up_overshoot_margin,
        torch.full_like(target_clearance, flat_max_clearance),
    )


def _swing_clearance_overshoot_cost(
    current_clearance: torch.Tensor,
    clearance_ceiling: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Quadratically penalize only clearance above the soft ceiling."""
    if sigma <= 0.0:
        raise ValueError("Overshoot sigma must be positive.")
    overshoot = torch.clamp(current_clearance - clearance_ceiling, min=0.0)
    return torch.square(overshoot / sigma)


class swing_foot_clearance:
    """Penalize swing-clearance shortfall and excessive foot lifting.

    ``sampled_foothold_placement`` publishes its phase-locked target before this
    term runs. At liftoff, this term freezes that target height and smoothly ramps
    one clearance target during swing. Flat, descending, level-gap, and missing-
    target swings use ``flat_clearance``. Genuine upward transitions use the
    foothold rise plus ``foothold_margin``. Once the foot reaches the complete
    target, shortfall shaping switches off for the remainder of that swing so it
    may descend naturally. A separate soft ceiling remains active: flat and
    descending swings are discouraged from lifting excessively, while upward
    transitions retain terrain-relative clearance headroom.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        del cfg
        self.step_dt = env.step_dt
        self._stance_z: torch.Tensor | None = None
        self._stance_valid: torch.Tensor | None = None
        self._liftoff_z: torch.Tensor | None = None
        self._peak_z: torch.Tensor | None = None
        self._target_z: torch.Tensor | None = None
        self._target_valid: torch.Tensor | None = None
        self._clearance_achieved: torch.Tensor | None = None

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        contact_sensor_name: str,
        command_name: str,
        flat_clearance: float = 0.04,
        foothold_margin: float = 0.04,
        max_clearance: float | None = 0.22,
        sigma: float = 0.06,
        flat_max_clearance: float = 0.08,
        step_up_overshoot_margin: float = 0.06,
        overshoot_sigma: float = 0.06,
        flat_rise_time_s: float = 0.15,
        step_up_height_threshold: float = 0.02,
        step_up_rise_time_s: float = 0.35,
        command_threshold: float = 0.08,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        if flat_clearance < 0.0 or foothold_margin < 0.0:
            raise ValueError("Clearance and foothold margin must be non-negative.")
        if max_clearance is not None and max_clearance < flat_clearance:
            raise ValueError("max_clearance must not be smaller than flat_clearance.")
        if flat_max_clearance < flat_clearance:
            raise ValueError(
                "flat_max_clearance must not be smaller than flat_clearance."
            )
        if step_up_overshoot_margin < 0.0:
            raise ValueError("step_up_overshoot_margin must be non-negative.")
        if sigma <= 0.0:
            raise ValueError("sigma must be positive.")
        if overshoot_sigma <= 0.0:
            raise ValueError("overshoot_sigma must be positive.")
        if flat_rise_time_s <= 0.0:
            raise ValueError("flat_rise_time_s must be positive.")
        if step_up_height_threshold < 0.0:
            raise ValueError("step_up_height_threshold must be non-negative.")
        if step_up_rise_time_s <= 0.0:
            raise ValueError("step_up_rise_time_s must be positive.")

        asset: Entity = env.scene[asset_cfg.name]
        contact_sensor: ContactSensor = env.scene[contact_sensor_name]
        command = env.command_manager.get_command(command_name)
        assert command is not None

        foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
        num_feet = foot_pos_w.shape[1]
        if num_feet == 0:
            return torch.zeros(env.num_envs, device=env.device, dtype=command.dtype)

        sensor_data = contact_sensor.data
        assert sensor_data.current_air_time is not None
        assert sensor_data.current_contact_time is not None
        num_feet = min(
            num_feet,
            sensor_data.current_air_time.shape[1],
            sensor_data.current_contact_time.shape[1],
        )
        foot_z = foot_pos_w[:, :num_feet, 2]
        in_air = sensor_data.current_air_time[:, :num_feet] > 0.0
        in_contact = sensor_data.current_contact_time[:, :num_feet] > 0.0
        first_air = contact_sensor.compute_first_air(dt=self.step_dt)[:, :num_feet]
        first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)[
            :, :num_feet
        ]
        self._ensure_buffers(foot_z)
        assert self._stance_z is not None
        assert self._stance_valid is not None
        assert self._liftoff_z is not None
        assert self._peak_z is not None
        assert self._target_z is not None
        assert self._target_valid is not None
        assert self._clearance_achieved is not None

        # Clear the previous swing after its touchdown step, while retaining the
        # stance height for the next liftoff.
        settled_contact = in_contact & ~first_contact
        self._target_valid &= ~settled_contact
        self._clearance_achieved &= ~settled_contact
        self._stance_z = torch.where(in_contact, foot_z, self._stance_z)
        self._stance_valid |= in_contact

        published_pos = getattr(env, "_cref_foothold_target_pos_w", None)
        published_valid = getattr(env, "_cref_foothold_target_valid", None)
        has_published_target = (
            isinstance(published_pos, torch.Tensor)
            and isinstance(published_valid, torch.Tensor)
            and published_pos.shape[:2] == foot_z.shape
            and published_valid.shape == foot_z.shape
        )
        if has_published_target:
            candidate_z = published_pos[:, :num_feet, 2]
            candidate_valid = published_valid[:, :num_feet].bool()
        else:
            candidate_z = torch.zeros_like(foot_z)
            candidate_valid = torch.zeros_like(first_air)

        new_target_valid = first_air & candidate_valid & self._stance_valid
        self._liftoff_z = torch.where(first_air, self._stance_z, self._liftoff_z)
        self._peak_z = torch.where(first_air, foot_z, self._peak_z)
        self._target_z = torch.where(first_air, candidate_z, self._target_z)
        self._target_valid = torch.where(
            first_air,
            new_target_valid,
            self._target_valid,
        )
        self._clearance_achieved = torch.where(
            first_air,
            torch.zeros_like(self._clearance_achieved),
            self._clearance_achieved,
        )
        self._peak_z = torch.where(
            in_air & self._stance_valid,
            torch.maximum(self._peak_z, foot_z),
            self._peak_z,
        )

        # Missing, flat, level-gap, and descending targets all use the same
        # conservative flat clearance. Only a valid upward foothold increases it.
        foothold_rise = torch.where(
            self._target_valid,
            self._target_z - self._liftoff_z,
            torch.zeros_like(self._target_z),
        )
        step_up_transition = self._target_valid & _step_up_transition_mask(
            foothold_rise=foothold_rise,
            height_threshold=step_up_height_threshold,
        )
        step_up_clearance = torch.maximum(
            foothold_rise + foothold_margin,
            torch.full_like(foothold_rise, flat_clearance),
        )
        target_clearance = torch.where(
            step_up_transition,
            step_up_clearance,
            torch.full_like(foothold_rise, flat_clearance),
        )
        if max_clearance is not None:
            target_clearance = torch.clamp(target_clearance, max=max_clearance)
        clearance_ceiling = _swing_clearance_ceiling(
            target_clearance=target_clearance,
            step_up_transition=step_up_transition,
            flat_max_clearance=flat_max_clearance,
            step_up_overshoot_margin=step_up_overshoot_margin,
        )

        # Use one smooth target and one shortfall cost. Flat-like swings ramp
        # quickly; genuine step-ups receive the longer terrain-relative ramp.
        current_clearance = foot_z - self._liftoff_z
        current_air_time = sensor_data.current_air_time[:, :num_feet]
        flat_target = _smoothstep_clearance_target(
            air_time=current_air_time,
            target_clearance=target_clearance,
            rise_time_s=flat_rise_time_s,
        )
        step_up_target = _smoothstep_clearance_target(
            air_time=current_air_time,
            target_clearance=target_clearance,
            rise_time_s=step_up_rise_time_s,
        )
        current_target = torch.where(
            step_up_transition,
            step_up_target,
            flat_target,
        )

        reached_clearance = (
            in_air
            & self._stance_valid
            & (current_clearance >= target_clearance - 1.0e-6)
        )
        self._clearance_achieved |= reached_clearance

        command_speed = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
        active = command_speed > command_threshold
        clearance_active = (
            in_air & self._stance_valid & ~self._clearance_achieved & active[:, None]
        )
        dense_shortfall = torch.clamp(current_target - current_clearance, min=0.0)
        shortfall_cost = torch.sum(
            torch.square(dense_shortfall / sigma) * clearance_active.float(),
            dim=1,
        )
        overshoot_active = in_air & self._stance_valid & active[:, None]
        overshoot_cost = _swing_clearance_overshoot_cost(
            current_clearance=current_clearance,
            clearance_ceiling=clearance_ceiling,
            sigma=overshoot_sigma,
        )
        cost = shortfall_cost + torch.sum(
            overshoot_cost * overshoot_active.float(),
            dim=1,
        )

        # Peak-height quantities are retained for touchdown diagnostics only.
        peak_clearance = self._peak_z - self._liftoff_z
        shortfall = torch.clamp(target_clearance - peak_clearance, min=0.0)
        valid_landing = first_contact & self._target_valid & active[:, None]
        valid_landing_f = valid_landing.float()

        valid_count = torch.clamp(torch.sum(valid_landing_f), min=1.0)
        env.extras["log"]["Metrics/swing_clearance"] = (
            torch.sum(
                torch.where(
                    valid_landing, peak_clearance, torch.zeros_like(peak_clearance)
                )
            )
            / valid_count
        )
        env.extras["log"]["Metrics/swing_clearance_shortfall"] = (
            torch.sum(
                torch.where(valid_landing, shortfall, torch.zeros_like(shortfall))
            )
            / valid_count
        )
        env.extras["log"]["Metrics/swing_clearance_target"] = (
            torch.sum(
                torch.where(
                    valid_landing, target_clearance, torch.zeros_like(target_clearance)
                )
            )
            / valid_count
        )
        env.extras["log"]["Metrics/swing_clearance_step_up"] = (
            torch.sum(
                torch.where(
                    valid_landing,
                    torch.clamp(foothold_rise, min=0.0),
                    torch.zeros_like(foothold_rise),
                )
            )
            / valid_count
        )
        clearance_active_count = torch.clamp(
            torch.sum(clearance_active.float()),
            min=1.0,
        )
        env.extras["log"]["Metrics/swing_clearance_dense_shortfall"] = (
            torch.sum(
                torch.where(
                    clearance_active,
                    dense_shortfall,
                    torch.zeros_like(dense_shortfall),
                )
            )
            / clearance_active_count
        )
        overshoot_active_count = torch.clamp(
            torch.sum(overshoot_active.float()),
            min=1.0,
        )
        current_overshoot = torch.clamp(
            current_clearance - clearance_ceiling,
            min=0.0,
        )
        env.extras["log"]["Metrics/swing_clearance_overshoot"] = (
            torch.sum(current_overshoot * overshoot_active.float())
            / overshoot_active_count
        )
        landing_with_liftoff = first_contact & self._stance_valid & active[:, None]
        landing_with_liftoff_count = torch.clamp(
            torch.sum(landing_with_liftoff.float()), min=1.0
        )
        peak_overshoot = torch.clamp(
            peak_clearance - clearance_ceiling,
            min=0.0,
        )
        env.extras["log"]["Metrics/swing_clearance_ceiling"] = (
            torch.sum(
                torch.where(
                    landing_with_liftoff,
                    clearance_ceiling,
                    torch.zeros_like(clearance_ceiling),
                )
            )
            / landing_with_liftoff_count
        )
        env.extras["log"]["Metrics/swing_clearance_peak_overshoot"] = (
            torch.sum(
                torch.where(
                    landing_with_liftoff,
                    peak_overshoot,
                    torch.zeros_like(peak_overshoot),
                )
            )
            / landing_with_liftoff_count
        )
        env.extras["log"]["Metrics/swing_clearance_success"] = (
            torch.sum((landing_with_liftoff & self._clearance_achieved).float())
            / landing_with_liftoff_count
        )
        step_up_landing = valid_landing & step_up_transition
        step_up_landing_count = torch.clamp(
            torch.sum(step_up_landing.float()),
            min=1.0,
        )
        env.extras["log"]["Metrics/step_up_clearance_success"] = (
            torch.sum((step_up_landing & (peak_clearance >= target_clearance)).float())
            / step_up_landing_count
        )
        self._target_valid &= ~first_contact
        return cost

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if self._target_valid is None:
            return
        if env_ids is None:
            env_ids = slice(None)
        assert self._stance_valid is not None
        assert self._clearance_achieved is not None
        self._target_valid[env_ids] = False
        self._stance_valid[env_ids] = False
        self._clearance_achieved[env_ids] = False

    def _ensure_buffers(self, foot_z: torch.Tensor) -> None:
        if self._stance_z is not None and self._stance_z.shape == foot_z.shape:
            return
        self._stance_z = torch.zeros_like(foot_z)
        self._stance_valid = torch.zeros_like(foot_z, dtype=torch.bool)
        self._liftoff_z = torch.zeros_like(foot_z)
        self._peak_z = torch.zeros_like(foot_z)
        self._target_z = torch.zeros_like(foot_z)
        self._target_valid = torch.zeros_like(foot_z, dtype=torch.bool)
        self._clearance_achieved = torch.zeros_like(foot_z, dtype=torch.bool)


def feet_gait(
    env: ManagerBasedRlEnv,
    period: float,
    offset: list[float],
    threshold: float,
    command_threshold: float,
    command_name: str,
    sensor_name: str,
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    is_contact = sensor.data.current_contact_time > 0
    global_phase = ((env.episode_length_buf * env.step_dt) / period).unsqueeze(1)
    offsets = torch.as_tensor(offset, device=env.device, dtype=global_phase.dtype).view(
        1, -1
    )
    leg_phase = (global_phase + offsets) % 1.0
    is_stance = leg_phase < threshold
    reward = (is_stance == is_contact).float().mean(dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            scale = (total_command > command_threshold).float()
            reward *= scale
    return reward


class feet_swing_height:
    """Penalize deviation from target swing height, evaluated at landing."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self.sensor_name = cfg.params["sensor_name"]
        self.site_names = cfg.params["asset_cfg"].site_names
        self.peak_heights = torch.zeros(
            (env.num_envs, len(self.site_names)), device=env.device, dtype=torch.float32
        )
        self.step_dt = env.step_dt

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        target_height: float,
        command_name: str,
        command_threshold: float,
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        contact_sensor: ContactSensor = env.scene[sensor_name]
        command = env.command_manager.get_command(command_name)
        assert command is not None
        foot_heights = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]
        in_air = contact_sensor.data.found == 0
        self.peak_heights = torch.where(
            in_air,
            torch.maximum(self.peak_heights, foot_heights),
            self.peak_heights,
        )
        first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)
        linear_norm = torch.norm(command[:, :2], dim=1)
        angular_norm = torch.abs(command[:, 2])
        total_command = linear_norm + angular_norm
        active = (total_command > command_threshold).float()
        error = self.peak_heights / target_height - 1.0
        cost = torch.sum(torch.square(error) * first_contact.float(), dim=1) * active
        num_landings = torch.sum(first_contact.float())
        peak_heights_at_landing = self.peak_heights * first_contact.float()
        mean_peak_height = torch.sum(peak_heights_at_landing) / torch.clamp(
            num_landings, min=1
        )
        env.extras["log"]["Metrics/peak_height_mean"] = mean_peak_height
        self.peak_heights = torch.where(
            first_contact,
            torch.zeros_like(self.peak_heights),
            self.peak_heights,
        )
        return cost


def feet_slip(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize foot sliding (xy velocity while in contact)."""
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    linear_norm = torch.norm(command[:, :2], dim=1)
    angular_norm = torch.abs(command[:, 2])
    total_command = linear_norm + angular_norm
    active = (total_command > command_threshold).float()
    assert contact_sensor.data.found is not None
    in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
    foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
    vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
    vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
    cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
    num_in_contact = torch.sum(in_contact)
    mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
        num_in_contact, min=1
    )
    env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
    return cost


def soft_landing(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str | None = None,
    command_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize high impact forces at landing to encourage soft footfalls."""
    contact_sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = contact_sensor.data
    assert sensor_data.force is not None
    forces = sensor_data.force  # [B, N, 3]
    force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
    first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
    landing_impact = force_magnitude * first_contact.float()  # [B, N]
    cost = torch.sum(landing_impact, dim=1)  # [B]
    num_landings = torch.sum(first_contact.float())
    mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
    env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            active = (total_command > command_threshold).float()
            cost = cost * active
    return cost


def foot_slip_table(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    force_threshold: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize horizontal foot speed while meaningful contact force is present."""
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = contact_sensor.data
    assert sensor_data.force is not None
    force_norm = torch.norm(sensor_data.force, dim=-1)
    foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]
    if force_norm.shape[1] != foot_vel_xy.shape[1]:
        num_feet = min(force_norm.shape[1], foot_vel_xy.shape[1])
        force_norm = force_norm[:, :num_feet]
        foot_vel_xy = foot_vel_xy[:, :num_feet, :]
    active = (force_norm > force_threshold).float()
    return torch.sum(active * torch.norm(foot_vel_xy, dim=-1), dim=1)


class foot_impact_acc:
    """Positive-part vertical foot acceleration penalty."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        site_names = cfg.params["asset_cfg"].site_names
        self.prev_foot_vel_z = torch.zeros(
            (env.num_envs, len(site_names)), device=env.device, dtype=torch.float32
        )
        self.initialized = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
        self.step_dt = env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.prev_foot_vel_z[env_ids] = 0.0
        self.initialized[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        threshold: float,
        asset_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        foot_vel_z = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
        prev = torch.where(
            self.initialized[:, None],
            self.prev_foot_vel_z,
            foot_vel_z,
        )
        foot_acc_z = (foot_vel_z - prev) / self.step_dt
        self.prev_foot_vel_z = foot_vel_z.detach()
        self.initialized[:] = True
        return torch.sum(torch.clamp(torch.abs(foot_acc_z) - threshold, min=0.0), dim=1)


class foot_impact_vel:
    """Penalize excessive pre-touchdown downward foot velocity.

    The previous control step's vertical velocity approximates the velocity just
    before impact. Upward motion and airborne swing motion are not penalized.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        site_names = cfg.params["asset_cfg"].site_names
        self.prev_foot_vel_z = torch.zeros(
            (env.num_envs, len(site_names)), device=env.device, dtype=torch.float32
        )
        self.initialized = torch.zeros(
            env.num_envs, device=env.device, dtype=torch.bool
        )
        self.step_dt = env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self.prev_foot_vel_z[env_ids] = 0.0
        self.initialized[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        threshold: float,
        asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        contact_sensor: ContactSensor = env.scene[sensor_name]
        foot_vel_z = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, 2]
        previous_vel_z = torch.where(
            self.initialized[:, None],
            self.prev_foot_vel_z,
            foot_vel_z,
        )
        first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)

        num_feet = min(previous_vel_z.shape[1], first_contact.shape[1])
        downward_speed = torch.clamp(-previous_vel_z[:, :num_feet], min=0.0)
        excess_speed = torch.clamp(downward_speed - threshold, min=0.0)
        cost = torch.sum(
            excess_speed * first_contact[:, :num_feet].float(),
            dim=1,
        )

        self.prev_foot_vel_z = foot_vel_z.detach()
        self.initialized[:] = True
        return cost


def dof_velocity_limits(
    env: ManagerBasedRlEnv,
    max_velocity: float,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Soft DoF velocity-limit penalty."""
    asset: Entity = env.scene[asset_cfg.name]
    excess = torch.clamp(
        torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids]) - max_velocity,
        min=0.0,
    )
    return torch.sum(excess, dim=1)


def joint_coordination_rel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    coord_joints: list[list[str]],
    coord_signs: list[list[float]] | None = None,
) -> torch.Tensor:
    """Penalize disagreement between paired joints relative to their default pose."""
    asset: Entity = env.scene[asset_cfg.name]
    if not hasattr(env, "_parkour_joint_coord_joints_cache"):
        env._parkour_joint_coord_joints_cache = [
            [asset.find_joints(joint_name)[0] for joint_name in pair]
            for pair in coord_joints
        ]
    if coord_signs is None:
        coord_signs = [[1.0, 1.0]] * len(coord_joints)

    reward = torch.zeros(env.num_envs, device=env.device)
    for pair_idx, joint_indices in enumerate(env._parkour_joint_coord_joints_cache):
        joint1_idx = joint_indices[0][0]
        joint2_idx = joint_indices[1][0]
        joint1_rel = (
            asset.data.joint_pos[:, joint1_idx]
            - asset.data.default_joint_pos[:, joint1_idx]
        )
        joint2_rel = (
            asset.data.joint_pos[:, joint2_idx]
            - asset.data.default_joint_pos[:, joint2_idx]
        )
        coord_error = torch.square(
            joint1_rel * coord_signs[pair_idx][0]
            - joint2_rel * coord_signs[pair_idx][1]
        )
        reward += coord_error
    return reward / max(len(coord_joints), 1)


def joint_deviation_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Absolute deviation from the nominal standing pose for selected joints."""
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    diff = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - default_joint_pos[:, asset_cfg.joint_ids]
    )
    return torch.sum(torch.abs(diff), dim=1)


def joint_deviation_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Squared deviation from the nominal standing pose for selected joints."""
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    diff = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - default_joint_pos[:, asset_cfg.joint_ids]
    )
    return torch.sum(torch.square(diff), dim=1)


def stumble(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    ratio: float = 5.0,
) -> torch.Tensor:
    """Table-I stumble indicator based on tangential vs normal foot force."""
    contact_sensor: ContactSensor = env.scene[sensor_name]
    sensor_data = contact_sensor.data
    assert sensor_data.force is not None
    force_xy = torch.norm(sensor_data.force[..., :2], dim=-1)
    force_z = torch.abs(sensor_data.force[..., 2])
    return torch.any(force_xy > ratio * force_z, dim=1).float()


class variable_posture:
    """Penalize deviation from default pose with speed-dependent tolerance.

    Uses per-joint standard deviations to control how much each joint can deviate
    from default pose. Smaller std = stricter (less deviation allowed), larger
    std = more forgiving. The reward is: exp(-mean(error² / std²))

    Three speed regimes (based on linear + angular command velocity):
      - std_standing (speed < walking_threshold): Tight tolerance for holding pose.
      - std_walking (walking_threshold <= speed < running_threshold): Moderate.
      - std_running (speed >= running_threshold): Loose tolerance for large motion.

    Tune std values per joint based on how much motion that joint needs at each
    speed. Map joint name patterns to std values, e.g. {".*knee.*": 0.35}.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        default_joint_pos = asset.data.default_joint_pos
        assert default_joint_pos is not None
        self.default_joint_pos = default_joint_pos

        _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

        _, _, std_standing = resolve_matching_names_values(
            data=cfg.params["std_standing"],
            list_of_strings=joint_names,
        )
        self.std_standing = torch.tensor(
            std_standing, device=env.device, dtype=torch.float32
        )

        _, _, std_walking = resolve_matching_names_values(
            data=cfg.params["std_walking"],
            list_of_strings=joint_names,
        )
        self.std_walking = torch.tensor(
            std_walking, device=env.device, dtype=torch.float32
        )

        _, _, std_running = resolve_matching_names_values(
            data=cfg.params["std_running"],
            list_of_strings=joint_names,
        )
        self.std_running = torch.tensor(
            std_running, device=env.device, dtype=torch.float32
        )

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        std_standing,
        std_walking,
        std_running,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        walking_threshold: float = 0.5,
        running_threshold: float = 1.5,
    ) -> torch.Tensor:
        del std_standing, std_walking, std_running  # Unused.

        asset: Entity = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        assert command is not None

        linear_speed = torch.norm(command[:, :2], dim=1)
        angular_speed = torch.abs(command[:, 2])
        total_speed = linear_speed + angular_speed

        standing_mask = (total_speed < walking_threshold).float()
        walking_mask = (
            (total_speed >= walking_threshold) & (total_speed < running_threshold)
        ).float()
        running_mask = (total_speed >= running_threshold).float()

        std = (
            self.std_standing * standing_mask.unsqueeze(1)
            + self.std_walking * walking_mask.unsqueeze(1)
            + self.std_running * running_mask.unsqueeze(1)
        )

        current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
        desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
        error_squared = torch.square(current_joint_pos - desired_joint_pos)

        return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


def commanded_stillness(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    min_linear_speed: float = 0.12,
    min_linear_speed_fraction: float = 0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Penalize insufficient progress along the commanded planar direction."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    command_xy_b = command[:, :2]
    command_forward_speed = torch.linalg.vector_norm(command_xy_b, dim=1)
    active = (command_forward_speed > command_threshold).float()
    command_direction_b = command_xy_b / torch.clamp(
        command_forward_speed[:, None], min=1.0e-6
    )
    actual_forward_speed = torch.sum(
        asset.data.root_link_lin_vel_b[:, :2] * command_direction_b,
        dim=1,
    )
    effective_forward_speed = torch.clamp(actual_forward_speed, min=0.0)
    required_linear_speed = torch.clamp(
        command_forward_speed * min_linear_speed_fraction,
        min=min_linear_speed,
    )
    missing_speed = torch.clamp(
        required_linear_speed - effective_forward_speed,
        min=0.0,
    )
    penalty = torch.square(
        missing_speed / torch.clamp(required_linear_speed, min=1.0e-6)
    )

    env.extras["log"]["Metrics/anti_still_actual_forward_speed"] = torch.mean(
        actual_forward_speed
    )
    env.extras["log"]["Metrics/anti_still_penalty"] = torch.mean(penalty * active)
    return penalty * active


def stand_still(
    env: ManagerBasedRlEnv,
    command_name: str,
    command_threshold: float = 0.1,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    diff_angle = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    reward = torch.sum(torch.square(diff_angle), dim=1)
    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            linear_norm = torch.norm(command[:, :2], dim=1)
            angular_norm = torch.abs(command[:, 2])
            total_command = linear_norm + angular_norm
            scale = (total_command <= command_threshold).float()
            reward *= scale
    return reward
