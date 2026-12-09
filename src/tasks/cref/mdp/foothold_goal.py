from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer


def _sole_support_quality(
    distances: torch.Tensor,
    grid_size: tuple[float, float],
    grid_resolution: float,
    ray_origin_height: float,
    support_tolerance: float,
    support_sigma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Measure whole-sole and edge support from sole-aligned ray distances.

    Returns ``(support_coverage, worst_edge_coverage, support_factor)`` with
    shape ``[num_envs, num_feet]``. The smooth factor is the product of mean
    sole support and the least-supported toe, heel, or side edge, so a landing
    cannot receive full placement credit while part of the sole overhangs.
    """
    if distances.ndim != 3:
        raise ValueError("distances must have shape [B, F, R].")
    if grid_resolution <= 0.0:
        raise ValueError("grid_resolution must be positive.")
    if ray_origin_height < 0.0:
        raise ValueError("ray_origin_height must be non-negative.")
    if support_tolerance < 0.0:
        raise ValueError("support_tolerance must be non-negative.")
    if support_sigma <= 0.0:
        raise ValueError("support_sigma must be positive.")

    size_x, size_y = grid_size
    num_x = int(round(size_x / grid_resolution)) + 1
    num_y = int(round(size_y / grid_resolution)) + 1
    num_envs, num_feet, num_rays = distances.shape
    expected_rays = num_x * num_y
    if num_rays != expected_rays:
        raise ValueError(
            "Sole ray count does not match its grid pattern: "
            f"got {num_rays} rays, expected {expected_rays}."
        )

    hit = distances >= 0.0
    unsupported_gap = torch.clamp(
        distances - ray_origin_height - support_tolerance,
        min=0.0,
    )
    point_support = torch.exp(-torch.square(unsupported_gap / support_sigma))
    point_support = torch.where(hit, point_support, torch.zeros_like(point_support))
    support_coverage = torch.mean(point_support, dim=-1)

    support_grid = point_support.reshape(num_envs, num_feet, num_y, num_x)
    edge_coverages = torch.stack(
        (
            torch.mean(support_grid[..., 0], dim=-1),
            torch.mean(support_grid[..., -1], dim=-1),
            torch.mean(support_grid[..., 0, :], dim=-1),
            torch.mean(support_grid[..., -1, :], dim=-1),
        ),
        dim=-1,
    )
    worst_edge_coverage = torch.amin(edge_coverages, dim=-1)
    support_factor = support_coverage * worst_edge_coverage
    return support_coverage, worst_edge_coverage, support_factor


def _swing_forward_nominal_xy(
    swing_pos_w: torch.Tensor,
    forward_axis: torch.Tensor,
    step_length: torch.Tensor,
) -> torch.Tensor:
    """Place the nominal target directly ahead of the current swing foot."""
    return swing_pos_w[:, :2] + step_length[:, None] * forward_axis


def _safe_foothold_centers(
    hit_pos_w: torch.Tensor,
    hit_valid: torch.Tensor,
    grid_size: tuple[float, float],
    grid_resolution: float,
    foot_length: float,
    foot_width: float,
    edge_margin: float,
    height_tolerance: float,
) -> torch.Tensor:
    """Return grid cells whose expanded full-foot window is level and observed.

    The terrain grid is yaw-aligned with the pelvis. A candidate is accepted only
    when every cell under the sole plus ``edge_margin`` has a valid ray hit and
    the height range across that complete window is within ``height_tolerance``.
    This rejects stair nosings, tread rear edges, side edges, gaps, and unknown
    map boundaries before nearest-target selection.
    """
    if hit_pos_w.ndim != 3 or hit_pos_w.shape[-1] != 3:
        raise ValueError("hit_pos_w must have shape [B, N, 3].")
    if hit_valid.shape != hit_pos_w.shape[:2]:
        raise ValueError("hit_valid shape must match hit_pos_w[:, :, 0].")
    if grid_resolution <= 0.0:
        raise ValueError("grid_resolution must be positive.")

    size_x, size_y = grid_size
    num_x = int(round(size_x / grid_resolution)) + 1
    num_y = int(round(size_y / grid_resolution)) + 1
    expected_rays = num_x * num_y
    if hit_pos_w.shape[1] != expected_rays:
        raise ValueError(
            "Terrain scan ray count does not match its grid pattern: "
            f"got {hit_pos_w.shape[1]}, expected {expected_rays}."
        )

    # A ray represents the cell area extending half a resolution around it.
    # Subtracting that half cell avoids rejecting every 0.30 m stair tread due
    # solely to the 0.05 m scan quantization.
    radius_x = max(
        0,
        math.ceil((0.5 * foot_length + edge_margin) / grid_resolution - 0.5 - 1.0e-9),
    )
    radius_y = max(
        0,
        math.ceil((0.5 * foot_width + edge_margin) / grid_resolution - 0.5 - 1.0e-9),
    )
    kernel_x = 2 * radius_x + 1
    kernel_y = 2 * radius_y + 1
    kernel_area = kernel_x * kernel_y

    batch_size = hit_pos_w.shape[0]
    valid_grid = hit_valid.reshape(batch_size, 1, num_y, num_x)
    height_grid = hit_pos_w[..., 2].reshape(batch_size, 1, num_y, num_x)
    negative_inf = torch.full_like(height_grid, -torch.inf)
    max_input = torch.where(valid_grid, height_grid, negative_inf)
    min_input = torch.where(valid_grid, -height_grid, negative_inf)
    pool_kwargs = {
        "kernel_size": (kernel_y, kernel_x),
        "stride": 1,
        "padding": (radius_y, radius_x),
    }
    max_height = F.max_pool2d(max_input, **pool_kwargs)
    min_height = -F.max_pool2d(min_input, **pool_kwargs)

    count_kernel = torch.ones(
        (1, 1, kernel_y, kernel_x),
        device=hit_pos_w.device,
        dtype=hit_pos_w.dtype,
    )
    valid_count = F.conv2d(
        valid_grid.to(hit_pos_w.dtype),
        count_kernel,
        padding=(radius_y, radius_x),
    )
    full_window = valid_count >= float(kernel_area) - 0.5
    level_window = max_height - min_height <= height_tolerance
    return (full_window & level_window).reshape(batch_size, expected_rays)


def _prefer_nearby_safe_candidates(
    reachable_safe: torch.Tensor,
    nominal_error: torch.Tensor,
    preferred_radius: float,
) -> torch.Tensor:
    """Prefer local safe cells, but fall back to every reachable safe cell.

    The fallback prevents an edge-adjacent nominal point from becoming invalid
    merely because the nearest full-sole-safe tread interior lies outside the
    preferred snap radius.
    """
    if reachable_safe.shape != nominal_error.shape:
        raise ValueError("reachable_safe and nominal_error must have equal shapes.")
    nearby_safe = reachable_safe & (nominal_error <= preferred_radius)
    has_nearby_safe = torch.any(nearby_safe, dim=1, keepdim=True)
    return torch.where(has_nearby_safe, nearby_safe, reachable_safe)


def _progressive_reachable_candidates(
    base_safe: torch.Tensor,
    hit_distance: torch.Tensor,
    hit_swing_lateral: torch.Tensor,
    max_step_distance: float,
    max_gap_step_distance: float,
    max_lateral_deviation: float,
    fallback_lateral_deviation: float,
) -> torch.Tensor:
    """Select the first non-empty reach/lane tier independently per environment.

    Exact forward placement remains the first choice.  A longer gap-crossing
    reach is considered before allowing any lateral displacement, so a point
    directly in front of the swing foot is not replaced by an easier diagonal
    point.  Lateral snapping is only a final fallback for corners and tread
    interiors whose nearest full-sole-safe cell is just outside the strict lane.
    Terrain safety is part of ``base_safe`` and is never relaxed here.
    """
    if not (base_safe.shape == hit_distance.shape == hit_swing_lateral.shape):
        raise ValueError("All progressive-candidate tensors must have equal shapes.")
    if max_gap_step_distance < max_step_distance:
        raise ValueError(
            "max_gap_step_distance must not be smaller than max_step_distance."
        )
    if fallback_lateral_deviation < max_lateral_deviation:
        raise ValueError(
            "fallback_lateral_deviation must not be smaller than max_lateral_deviation."
        )

    normal_reach = hit_distance <= max_step_distance
    gap_reach = hit_distance <= max_gap_step_distance
    strict_lane = hit_swing_lateral <= max_lateral_deviation
    fallback_lane = hit_swing_lateral <= fallback_lateral_deviation
    tiers = (
        base_safe & normal_reach & strict_lane,
        base_safe & gap_reach & strict_lane,
        base_safe & normal_reach & fallback_lane,
        base_safe & gap_reach & fallback_lane,
    )

    selected = torch.zeros_like(base_safe)
    unresolved = torch.ones(
        (base_safe.shape[0], 1),
        dtype=torch.bool,
        device=base_safe.device,
    )
    for tier in tiers:
        use_tier = unresolved & torch.any(tier, dim=1, keepdim=True)
        selected = torch.where(use_tier, tier, selected)
        unresolved &= ~use_tier
    return selected


def _prefer_adjacent_height_transition_candidates(
    reachable_safe: torch.Tensor,
    hit_height: torch.Tensor,
    stance_height: torch.Tensor,
    forward_progress: torch.Tensor,
    min_height_change: float,
    max_height_change: float,
    level_tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prefer the first reachable safe tread at a different terrain height.

    The first changed-height candidate along the commanded forward direction
    identifies the adjacent tread. All safe candidates on that same height
    level remain available, so the downstream cost can still choose a natural
    interior point instead of a hard-coded coordinate. If no stair-sized height
    transition exists, the original reachable set is returned unchanged.
    """
    if not (reachable_safe.shape == hit_height.shape == forward_progress.shape):
        raise ValueError(
            "reachable_safe, hit_height, and forward_progress must have equal shapes."
        )
    if stance_height.shape != (reachable_safe.shape[0],):
        raise ValueError("stance_height must have shape [B].")
    if min_height_change < 0.0:
        raise ValueError("min_height_change must be non-negative.")
    if max_height_change <= min_height_change:
        raise ValueError("max_height_change must exceed min_height_change.")
    if level_tolerance < 0.0:
        raise ValueError("level_tolerance must be non-negative.")

    height_change = hit_height - stance_height[:, None]
    abs_height_change = torch.abs(height_change)
    changed_height = (
        reachable_safe
        & (abs_height_change > min_height_change)
        & (abs_height_change <= max_height_change)
    )
    has_transition = torch.any(changed_height, dim=1)

    transition_forward = torch.where(
        changed_height,
        forward_progress,
        torch.full_like(forward_progress, torch.inf),
    )
    adjacent_id = torch.argmin(transition_forward, dim=1)
    adjacent_height = torch.gather(
        hit_height,
        dim=1,
        index=adjacent_id[:, None],
    ).squeeze(1)
    adjacent_height_change = adjacent_height - stance_height
    same_adjacent_level = (
        torch.abs(hit_height - adjacent_height[:, None]) <= level_tolerance
    )
    adjacent_candidates = changed_height & same_adjacent_level
    preferred = torch.where(
        has_transition[:, None],
        adjacent_candidates,
        reachable_safe,
    )
    adjacent_height_change = torch.where(
        has_transition,
        adjacent_height_change,
        torch.zeros_like(adjacent_height_change),
    )
    return preferred, has_transition, adjacent_height_change


def _observed_swing_foot(
    first_air: torch.Tensor,
    in_air: torch.Tensor,
    in_contact: torch.Tensor,
    fallback_swing: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Infer the physical swing foot, preferring contact events over gait phase.

    A unique liftoff is the strongest signal.  If that event was missed, a
    unique single-support state still identifies the airborne foot.  Double
    support and double flight are deliberately left ambiguous so the caller can
    retain its previously planned alternating foot.
    """
    expected_shape = (fallback_swing.shape[0], 2)
    if not (first_air.shape == in_air.shape == in_contact.shape == expected_shape):
        raise ValueError(
            "Contact tensors must have shape [B, 2] matching fallback_swing."
        )
    if not (
        first_air.dtype == torch.bool
        and in_air.dtype == torch.bool
        and in_contact.dtype == torch.bool
    ):
        raise TypeError("Contact tensors must be boolean.")

    single_liftoff = torch.sum(first_air, dim=1) == 1
    single_support = (torch.sum(in_air, dim=1) == 1) & (
        torch.sum(in_contact, dim=1) == 1
    )
    liftoff_foot = torch.argmax(first_air.to(torch.int64), dim=1)
    airborne_foot = torch.argmax(in_air.to(torch.int64), dim=1)
    observed = torch.where(
        single_liftoff,
        liftoff_foot,
        torch.where(single_support, airborne_foot, fallback_swing),
    )
    return observed, single_liftoff | single_support


def _smooth_foothold_distance_gate(
    target_distance: torch.Tensor,
    full_reward_distance: float,
    max_reward_distance: float,
) -> torch.Tensor:
    """Keep full distance shaping nearby and smoothly gate it to zero far away."""
    if not 0.0 <= full_reward_distance < max_reward_distance:
        raise ValueError(
            "Foothold reward distances must satisfy "
            "0 <= full_reward_distance < max_reward_distance."
        )
    progress = torch.clamp(
        (max_reward_distance - target_distance)
        / (max_reward_distance - full_reward_distance),
        min=0.0,
        max=1.0,
    )
    return progress.square() * (3.0 - 2.0 * progress)


def _command_movement_yaw_w(
    command_xy_b: torch.Tensor,
    heading_w: torch.Tensor,
) -> torch.Tensor:
    """Convert a body-frame planar command direction to world-frame yaw."""
    if command_xy_b.ndim != 2 or command_xy_b.shape[1] != 2:
        raise ValueError("command_xy_b must have shape [B, 2].")
    if heading_w.shape != command_xy_b.shape[:1]:
        raise ValueError("heading_w must have shape [B].")
    command_speed = torch.linalg.vector_norm(command_xy_b, dim=1)
    movement_yaw_b = torch.atan2(command_xy_b[:, 1], command_xy_b[:, 0])
    return torch.where(
        command_speed > 1.0e-6,
        heading_w + movement_yaw_b,
        heading_w,
    )


class sampled_foothold_placement:
    """Sample one stance-relative foothold and reward its touchdown accuracy.

    Contact events identify the physical swing and stance feet.  The next target
    is anchored at the swing foot's last grounded position, and remains fixed
    until that foot physically touches down.  Alternation advances on touchdown;
    ambiguous double-support or flight states retain the previously planned foot.

    The original paper moves a free pillar below each sampled target. CReF
    instead projects the nominal point to a nearby terrain-scan hit constrained
    to the same foot's narrow forward lane. Before selection, the complete
    0.20 x 0.08 m sole plus an edge margin must lie on one observed, level
    terrain window, preventing stair-edge and partial-support targets.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        del cfg
        self.step_dt = env.step_dt
        self._phase: torch.Tensor | None = None
        self._last_swing_foot: torch.Tensor | None = None
        self._target_pos_w: torch.Tensor | None = None
        self._target_pos_s: torch.Tensor | None = None
        self._target_valid: torch.Tensor | None = None
        self._touchdown_scored: torch.Tensor | None = None
        self._swing_started: torch.Tensor | None = None
        self._swing_anchor_pos_w: torch.Tensor | None = None
        self._last_contact_pos_w: torch.Tensor | None = None
        self._last_contact_valid: torch.Tensor | None = None
        self._debug_foot_pos_w: torch.Tensor | None = None
        self._debug_vis_enabled = True
        self._debug_target_radius = 0.065
        self._debug_height_offset = 0.04

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        contact_sensor_name: str,
        terrain_sensor_name: str,
        sole_sensor_names: tuple[str, ...],
        command_name: str,
        asset_cfg: SceneEntityCfg,
        foot_body_cfg: SceneEntityCfg,
        gait_period: float = 1.0,
        step_length_min: float = 0.20,
        step_length_max: float = 0.40,
        direction_deviation: float = 0.0,
        height_offset_min: float = -0.15,
        height_offset_max: float = 0.15,
        min_feet_distance: float = 0.10,
        max_step_distance: float = 0.55,
        max_step_height: float = 0.25,
        min_forward_progress: float = 0.10,
        min_swing_advance: float = 0.02,
        terrain_snap_radius: float = 0.25,
        max_lateral_deviation: float = 0.03,
        fallback_lateral_deviation: float = 0.12,
        max_gap_step_distance: float = 0.80,
        foot_length: float = 0.20,
        foot_width: float = 0.08,
        edge_margin: float = 0.02,
        foothold_height_tolerance: float = 0.02,
        step_transition_height_threshold: float = 0.02,
        max_preferred_step_height: float = 0.22,
        terrain_height_cost_scale: float = 0.01,
        distance_scale: float = 0.18,
        full_reward_distance: float = 0.15,
        max_reward_distance: float = 0.20,
        touchdown_tilt_sigma: float = 0.35,
        ray_origin_height: float = 0.01,
        support_tolerance: float = 0.01,
        support_sigma: float = 0.02,
        command_threshold: float = 0.08,
    ) -> torch.Tensor:
        if gait_period <= 0.0:
            raise ValueError("gait_period must be positive.")
        if not 0.0 <= step_length_min <= step_length_max:
            raise ValueError("Invalid step-length range.")
        if direction_deviation != 0.0:
            raise ValueError(
                "CReF keeps footholds directly ahead of each swing foot; "
                "direction_deviation must be zero."
            )
        if height_offset_min > height_offset_max:
            raise ValueError("Invalid height-offset range.")
        if min_feet_distance < 0.0:
            raise ValueError("min_feet_distance must be non-negative.")
        if max_step_distance <= 0.0 or max_step_height <= 0.0:
            raise ValueError("Step reachability limits must be positive.")
        if min_forward_progress < 0.0 or min_swing_advance < 0.0:
            raise ValueError("Forward-progress limits must be non-negative.")
        if terrain_snap_radius <= 0.0:
            raise ValueError("terrain_snap_radius must be positive.")
        if max_lateral_deviation < 0.0:
            raise ValueError("max_lateral_deviation must be non-negative.")
        if fallback_lateral_deviation < max_lateral_deviation:
            raise ValueError(
                "fallback_lateral_deviation must not be smaller than "
                "max_lateral_deviation."
            )
        if max_gap_step_distance < max_step_distance:
            raise ValueError(
                "max_gap_step_distance must not be smaller than max_step_distance."
            )
        if foot_length <= 0.0 or foot_width <= 0.0:
            raise ValueError("Foot dimensions must be positive.")
        if edge_margin < 0.0:
            raise ValueError("edge_margin must be non-negative.")
        if foothold_height_tolerance < 0.0:
            raise ValueError("foothold_height_tolerance must be non-negative.")
        if not (
            0.0
            <= step_transition_height_threshold
            < max_preferred_step_height
            <= max_step_height
        ):
            raise ValueError(
                "Step-transition heights must satisfy 0 <= threshold < "
                "max_preferred_step_height <= max_step_height."
            )
        if terrain_height_cost_scale < 0.0:
            raise ValueError("terrain_height_cost_scale must be non-negative.")
        if distance_scale <= 0.0 or touchdown_tilt_sigma <= 0.0:
            raise ValueError("Touchdown reward scales must be positive.")
        if not 0.0 <= full_reward_distance < max_reward_distance:
            raise ValueError(
                "Foothold reward distances must satisfy "
                "0 <= full_reward_distance < max_reward_distance."
            )

        asset: Entity = env.scene[asset_cfg.name]
        foot_asset: Entity = env.scene[foot_body_cfg.name]
        contact_sensor: ContactSensor = env.scene[contact_sensor_name]
        terrain_sensor: RayCastSensor = env.scene[terrain_sensor_name]
        command = env.command_manager.get_command(command_name)
        assert command is not None

        foot_pos_w = asset.data.site_pos_w[:, asset_cfg.site_ids, :]
        foot_quat_w = asset.data.site_quat_w[:, asset_cfg.site_ids, :]
        num_feet = foot_pos_w.shape[1]
        if num_feet != 2:
            raise ValueError(
                "sampled_foothold_placement requires exactly two foot sites, "
                f"got {num_feet}."
            )
        if len(sole_sensor_names) != num_feet:
            raise ValueError(
                "sampled_foothold_placement requires one sole sensor per foot, "
                f"got {len(sole_sensor_names)} sensors for {num_feet} feet."
            )
        sole_sensors: list[RayCastSensor] = []
        for sensor_name in sole_sensor_names:
            sensor = env.scene[sensor_name]
            if not isinstance(sensor, RayCastSensor):
                raise TypeError(f"Sole sensor '{sensor_name}' must be a RayCastSensor.")
            sole_sensors.append(sensor)
        num_rays = sole_sensors[0].num_rays
        distances = torch.stack(
            tuple(sensor.data.distances for sensor in sole_sensors),
            dim=1,
        )
        if distances.shape != (env.num_envs, num_feet, num_rays):
            raise ValueError(
                "Unexpected stacked sole-ray shape: "
                f"got {tuple(distances.shape)}, expected "
                f"{(env.num_envs, num_feet, num_rays)}."
            )
        pattern = sole_sensors[0].cfg.pattern
        if not hasattr(pattern, "size") or not hasattr(pattern, "resolution"):
            raise TypeError(
                "sampled_foothold_placement requires grid-pattern sole sensors."
            )
        support_coverage, worst_edge_coverage, support_factor = _sole_support_quality(
            distances=distances,
            grid_size=pattern.size,
            grid_resolution=pattern.resolution,
            ray_origin_height=ray_origin_height,
            support_tolerance=support_tolerance,
            support_sigma=support_sigma,
        )
        self._ensure_buffers(
            num_envs=env.num_envs,
            num_feet=num_feet,
            device=env.device,
            dtype=foot_pos_w.dtype,
        )
        assert self._phase is not None
        assert self._last_swing_foot is not None
        assert self._target_pos_w is not None
        assert self._target_pos_s is not None
        assert self._target_valid is not None
        assert self._touchdown_scored is not None
        assert self._swing_started is not None
        assert self._swing_anchor_pos_w is not None
        assert self._last_contact_pos_w is not None
        assert self._last_contact_valid is not None

        self._debug_foot_pos_w = foot_pos_w.detach()
        active = torch.linalg.vector_norm(command[:, :2], dim=1) > command_threshold

        sensor_data = contact_sensor.data
        if (
            sensor_data.current_air_time is None
            or sensor_data.current_contact_time is None
        ):
            raise RuntimeError(
                f"Contact sensor '{contact_sensor_name}' must track air time."
            )
        first_air = contact_sensor.compute_first_air(dt=self.step_dt)[:, :num_feet]
        first_contact = contact_sensor.compute_first_contact(dt=self.step_dt)[
            :, :num_feet
        ]
        in_air = sensor_data.current_air_time[:, :num_feet] > 0.0
        in_contact = sensor_data.current_contact_time[:, :num_feet] > 0.0

        # Preserve the last grounded position of each foot.  This remains a
        # stable planning anchor after the foot has already moved through the
        # air, which is especially important on descending stairs.
        self._last_contact_pos_w = torch.where(
            in_contact[..., None],
            foot_pos_w,
            self._last_contact_pos_w,
        )
        self._last_contact_valid |= in_contact

        # Score the target that was active on entry to this step before a
        # touchdown starts planning the opposite foot.
        score_mask = (
            first_contact
            & self._target_valid
            & ~self._touchdown_scored
            & self._swing_started[:, None]
        )
        target_distance = torch.linalg.vector_norm(
            foot_pos_w - self._target_pos_w,
            dim=-1,
        )
        body_quat_w = foot_asset.data.body_link_quat_w[:, foot_body_cfg.body_ids, :]
        if body_quat_w.shape[1] != num_feet:
            raise ValueError(
                "sampled_foothold_placement requires one foot body per foot "
                f"site, got {body_quat_w.shape[1]} bodies and {num_feet} sites."
            )
        gravity_w = foot_asset.data.gravity_vec_w
        if gravity_w.ndim == 1:
            gravity_w = gravity_w.view(1, 1, 3).expand(env.num_envs, num_feet, 3)
        else:
            gravity_w = gravity_w.unsqueeze(1).expand(env.num_envs, num_feet, 3)
        gravity_w = gravity_w / torch.clamp(
            torch.linalg.vector_norm(gravity_w, dim=-1, keepdim=True),
            min=1.0e-6,
        )
        projected_gravity = quat_apply_inverse(
            body_quat_w.reshape(-1, 4),
            gravity_w.reshape(-1, 3),
        ).reshape(env.num_envs, num_feet, 3)
        foot_tilt = torch.acos(
            torch.clamp(-projected_gravity[..., 2], min=-1.0, max=1.0)
        )
        orientation_factor = torch.exp(-torch.square(foot_tilt / touchdown_tilt_sigma))
        distance_gate = _smooth_foothold_distance_gate(
            target_distance=target_distance,
            full_reward_distance=full_reward_distance,
            max_reward_distance=max_reward_distance,
        )
        landing_reward = self._score_touchdown(
            env=env,
            foot_pos_w=foot_pos_w,
            target_pos_w=self._target_pos_w,
            target_distance=target_distance,
            distance_scale=distance_scale,
            distance_gate=distance_gate,
            orientation_factor=orientation_factor,
            support_factor=support_factor,
            score_mask=score_mask,
            active=active,
        )
        reward = torch.sum(landing_reward, dim=1) * active.float()
        scored_landings = torch.clamp(torch.sum(score_mask.float()), min=1.0)
        env.extras["log"]["Metrics/sampled_foothold_support_coverage"] = (
            torch.sum(support_coverage * score_mask.float()) / scored_landings
        )
        env.extras["log"]["Metrics/sampled_foothold_worst_edge_coverage"] = (
            torch.sum(worst_edge_coverage * score_mask.float()) / scored_landings
        )
        env.extras["log"]["Metrics/sampled_foothold_support_factor"] = (
            torch.sum(support_factor * score_mask.float()) / scored_landings
        )
        env.extras["log"]["Metrics/sampled_foothold_distance_gate"] = (
            torch.sum(distance_gate * score_mask.float()) / scored_landings
        )
        self._touchdown_scored |= score_mask

        new_swing = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        initialized_ids, initialized_swing = self._initialize_swing_foot(
            active=active,
            command=command,
            asset=asset,
            foot_pos_w=foot_pos_w,
        )
        if initialized_ids.numel() > 0:
            self._begin_swing(
                env_ids=initialized_ids,
                swing_foot=initialized_swing,
                foot_pos_w=foot_pos_w,
                started=torch.zeros_like(initialized_swing, dtype=torch.bool),
            )
            new_swing[initialized_ids] = True

        fallback_swing = torch.clamp(self._last_swing_foot, min=0)
        observed_swing, observed_valid = _observed_swing_foot(
            first_air=first_air,
            in_air=in_air,
            in_contact=in_contact,
            fallback_swing=fallback_swing,
        )
        observed_valid &= active & (self._last_swing_foot >= 0)
        swing_mismatch = observed_valid & (observed_swing != self._last_swing_foot)
        mismatch_ids = torch.nonzero(swing_mismatch, as_tuple=False).flatten()
        if mismatch_ids.numel() > 0:
            mismatch_swing = observed_swing[mismatch_ids]
            self._begin_swing(
                env_ids=mismatch_ids,
                swing_foot=mismatch_swing,
                foot_pos_w=foot_pos_w,
                started=torch.ones_like(mismatch_swing, dtype=torch.bool),
            )
            new_swing[mismatch_ids] = True

        # A matching physical liftoff locks the last grounded position.  A
        # unique single-support state also recovers this state after a missed
        # one-step liftoff event.
        planned_swing = torch.clamp(self._last_swing_foot, min=0)
        matching_observation = (
            observed_valid & (observed_swing == planned_swing) & ~self._swing_started
        )
        matching_ids = torch.nonzero(matching_observation, as_tuple=False).flatten()
        if matching_ids.numel() > 0:
            matching_swing = planned_swing[matching_ids]
            matching_anchor = torch.where(
                self._last_contact_valid[matching_ids, matching_swing, None],
                self._last_contact_pos_w[matching_ids, matching_swing],
                foot_pos_w[matching_ids, matching_swing],
            )
            self._swing_anchor_pos_w[matching_ids, matching_swing] = matching_anchor
            self._swing_started[matching_ids] = True

        # Advance to the opposite foot only after the planned foot has
        # physically lifted and touched down.  This keeps the target alive
        # through long downhill flight phases instead of expiring at 0.5 s.
        planned_swing = torch.clamp(self._last_swing_foot, min=0)
        env_row = torch.arange(env.num_envs, device=env.device)
        planned_touchdown = first_contact[env_row, planned_swing]
        completed_swing = (
            active
            & (self._last_swing_foot >= 0)
            & self._swing_started
            & planned_touchdown
        )
        completed_ids = torch.nonzero(completed_swing, as_tuple=False).flatten()
        if completed_ids.numel() > 0:
            next_swing = 1 - planned_swing[completed_ids]
            self._begin_swing(
                env_ids=completed_ids,
                swing_foot=next_swing,
                foot_pos_w=foot_pos_w,
                started=torch.zeros_like(next_swing, dtype=torch.bool),
            )
            new_swing[completed_ids] = True

        # While waiting for liftoff, follow the foot's latest grounded pose.
        # Once airborne, the anchor remains frozen.
        planned_swing = torch.clamp(self._last_swing_foot, min=0)
        waiting_for_liftoff = (
            active & (self._last_swing_foot >= 0) & ~self._swing_started
        )
        waiting_ids = torch.nonzero(waiting_for_liftoff, as_tuple=False).flatten()
        if waiting_ids.numel() > 0:
            waiting_swing = planned_swing[waiting_ids]
            waiting_anchor = torch.where(
                self._last_contact_valid[waiting_ids, waiting_swing, None],
                self._last_contact_pos_w[waiting_ids, waiting_swing],
                foot_pos_w[waiting_ids, waiting_swing],
            )
            self._swing_anchor_pos_w[waiting_ids, waiting_swing] = waiting_anchor

        # Retry an initially empty search every control step, but only while the
        # opposite foot is genuinely supporting the robot.  Once a valid target
        # appears it is locked until physical touchdown.
        planned_swing = torch.clamp(self._last_swing_foot, min=0)
        planned_stance = 1 - planned_swing
        target_is_valid = self._target_valid[env_row, planned_swing]
        stance_is_contacting = in_contact[env_row, planned_stance]
        needs_target = (
            active
            & (self._last_swing_foot >= 0)
            & ~target_is_valid
            & stance_is_contacting
        )
        plan_env_ids = torch.nonzero(needs_target, as_tuple=False).flatten()
        if plan_env_ids.numel() > 0:
            self._sample_targets(
                env_ids=plan_env_ids,
                swing_foot=self._last_swing_foot,
                command=command,
                foot_pos_w=foot_pos_w,
                foot_quat_w=foot_quat_w,
                terrain_sensor=terrain_sensor,
                asset=asset,
                step_length_min=step_length_min,
                step_length_max=step_length_max,
                height_offset_min=height_offset_min,
                height_offset_max=height_offset_max,
                min_feet_distance=min_feet_distance,
                max_step_distance=max_step_distance,
                max_step_height=max_step_height,
                min_forward_progress=min_forward_progress,
                min_swing_advance=min_swing_advance,
                terrain_snap_radius=terrain_snap_radius,
                max_lateral_deviation=max_lateral_deviation,
                fallback_lateral_deviation=fallback_lateral_deviation,
                max_gap_step_distance=max_gap_step_distance,
                foot_length=foot_length,
                foot_width=foot_width,
                edge_margin=edge_margin,
                foothold_height_tolerance=foothold_height_tolerance,
                step_transition_height_threshold=step_transition_height_threshold,
                max_preferred_step_height=max_preferred_step_height,
                terrain_height_cost_scale=terrain_height_cost_scale,
            )

        standing_env_ids = torch.nonzero(~active, as_tuple=False).flatten()
        if standing_env_ids.numel() > 0:
            self._target_valid[standing_env_ids] = False
            self._touchdown_scored[standing_env_ids] = False
            self._last_swing_foot[standing_env_ids] = -1
            self._swing_started[standing_env_ids] = False

        # Publish the same locked target for swing-clearance shaping.
        setattr(
            env,
            "_cref_foothold_target_pos_w",
            self._target_pos_w.detach().clone(),
        )
        setattr(
            env,
            "_cref_foothold_target_valid",
            self._target_valid.detach().clone(),
        )

        num_landings = torch.clamp(torch.sum(score_mask.float()), min=1.0)
        env.extras["log"]["Metrics/sampled_foothold_dist"] = (
            torch.sum(
                torch.where(
                    score_mask,
                    target_distance,
                    torch.zeros_like(target_distance),
                )
            )
            / num_landings
        )
        env.extras["log"]["Metrics/sampled_foothold_no_target_rate"] = torch.mean(
            torch.where(
                new_swing,
                ~torch.any(self._target_valid, dim=1),
                torch.zeros_like(new_swing),
            ).float()
        )
        valid_targets = self._target_valid
        num_targets = torch.clamp(torch.sum(valid_targets.float()), min=1.0)
        env.extras["log"]["Metrics/sampled_foothold_step_length"] = (
            torch.sum(
                torch.linalg.vector_norm(self._target_pos_s[..., :2], dim=-1)
                * valid_targets.float()
            )
            / num_targets
        )
        env.extras["log"]["Metrics/sampled_foothold_height"] = (
            torch.sum(self._target_pos_s[..., 2] * valid_targets.float()) / num_targets
        )
        env.extras["log"]["Metrics/sampled_foothold_step_transition_rate"] = (
            torch.sum(
                (
                    torch.abs(self._target_pos_s[..., 2])
                    > step_transition_height_threshold
                ).float()
                * valid_targets.float()
            )
            / num_targets
        )

        # Retain a phase timer for diagnostics and configuration compatibility;
        # target ownership itself advances only on physical contact events.
        self._phase = torch.where(
            active,
            torch.remainder(self._phase + self.step_dt / gait_period, 1.0),
            self._phase,
        )
        return reward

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
        """Score the current target before contact-driven replanning.

        Subclasses may replace scoring without changing target selection,
        touchdown ownership, reset, or swing-clearance target publication.
        """
        del env, foot_pos_w, target_pos_w, active
        return (
            torch.exp(-target_distance / distance_scale)
            * distance_gate
            * orientation_factor
            * support_factor
            * score_mask.float()
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if self._phase is None:
            return
        if env_ids is None:
            env_ids = slice(None)
        self._phase[env_ids] = 0.0
        assert self._last_swing_foot is not None
        assert self._target_valid is not None
        assert self._touchdown_scored is not None
        assert self._swing_started is not None
        assert self._last_contact_valid is not None
        self._last_swing_foot[env_ids] = -1
        self._target_valid[env_ids] = False
        self._touchdown_scored[env_ids] = False
        self._swing_started[env_ids] = False
        self._last_contact_valid[env_ids] = False

    def debug_vis(self, visualizer: DebugVisualizer) -> None:
        if (
            not self._debug_vis_enabled
            or self._target_pos_w is None
            or self._target_valid is None
        ):
            return
        env_indices = visualizer.get_env_indices(self._target_pos_w.shape[0])
        if not env_indices:
            return

        target_pos = self._target_pos_w.detach()
        target_valid = self._target_valid.detach()
        foot_pos = self._debug_foot_pos_w
        offset = torch.tensor(
            (0.0, 0.0, self._debug_height_offset),
            device=target_pos.device,
            dtype=target_pos.dtype,
        )
        colors = (
            (0.0, 0.8, 1.0, 1.0),
            (1.0, 0.2, 0.8, 1.0),
        )
        for env_id in env_indices:
            for foot_id in range(target_pos.shape[1]):
                if not bool(target_valid[env_id, foot_id].item()):
                    continue
                target = target_pos[env_id, foot_id] + offset
                color = colors[foot_id]
                visualizer.add_sphere(
                    center=target.cpu().numpy(),
                    radius=self._debug_target_radius,
                    color=color,
                    label=f"sampled_foothold_target_{env_id}_{foot_id}",
                )
                if foot_pos is not None:
                    start = foot_pos[env_id, foot_id] + offset
                    visualizer.add_arrow(
                        start=start.cpu().numpy(),
                        end=target.cpu().numpy(),
                        color=color,
                        width=0.022,
                        label=f"sampled_foothold_link_{env_id}_{foot_id}",
                    )

    def _sample_targets(
        self,
        env_ids: torch.Tensor,
        swing_foot: torch.Tensor,
        command: torch.Tensor,
        foot_pos_w: torch.Tensor,
        foot_quat_w: torch.Tensor,
        terrain_sensor: RayCastSensor,
        asset: Entity,
        step_length_min: float,
        step_length_max: float,
        height_offset_min: float,
        height_offset_max: float,
        min_feet_distance: float,
        max_step_distance: float,
        max_step_height: float,
        min_forward_progress: float,
        min_swing_advance: float,
        terrain_snap_radius: float,
        max_lateral_deviation: float,
        fallback_lateral_deviation: float,
        max_gap_step_distance: float,
        foot_length: float,
        foot_width: float,
        edge_margin: float,
        foothold_height_tolerance: float,
        step_transition_height_threshold: float,
        max_preferred_step_height: float,
        terrain_height_cost_scale: float,
    ) -> None:
        assert self._target_pos_w is not None
        assert self._target_pos_s is not None
        assert self._target_valid is not None
        assert self._touchdown_scored is not None

        count = env_ids.numel()
        local_swing = swing_foot[env_ids]
        local_stance = 1 - local_swing
        row = torch.arange(count, device=env_ids.device)
        stance_pos_w = foot_pos_w[env_ids, local_stance]
        stance_quat_w = foot_quat_w[env_ids, local_stance]
        assert self._swing_anchor_pos_w is not None
        swing_pos_w = self._swing_anchor_pos_w[env_ids, local_swing]

        movement_yaw = _command_movement_yaw_w(
            command_xy_b=command[env_ids, :2],
            heading_w=asset.data.heading_w[env_ids],
        )
        step_length = torch.empty(count, device=env_ids.device).uniform_(
            step_length_min,
            step_length_max,
        )
        desired_height = stance_pos_w[:, 2] + torch.empty(
            count,
            device=env_ids.device,
        ).uniform_(height_offset_min, height_offset_max)
        forward_axis = torch.stack(
            (torch.cos(movement_yaw), torch.sin(movement_yaw)),
            dim=1,
        )
        nominal_xy = _swing_forward_nominal_xy(
            swing_pos_w=swing_pos_w,
            forward_axis=forward_axis,
            step_length=step_length,
        )

        # Keep each target in the forward lane through its own swing foot. The
        # stance-foot side test below still prevents leg crossing.
        left_axis = torch.stack(
            (-torch.sin(movement_yaw), torch.cos(movement_yaw)),
            dim=1,
        )
        side_sign = torch.where(
            local_swing == 0,
            torch.ones(count, device=env_ids.device),
            -torch.ones(count, device=env_ids.device),
        )
        swing_forward = torch.sum(
            (swing_pos_w[:, :2] - stance_pos_w[:, :2]) * forward_axis,
            dim=1,
        )
        required_forward = torch.maximum(
            torch.full_like(swing_forward, min_forward_progress),
            swing_forward + min_swing_advance,
        )

        scan = terrain_sensor.data
        hit_pos_w = scan.hit_pos_w[env_ids]
        finite_hit = (scan.distances[env_ids] >= 0.0) & torch.all(
            torch.isfinite(hit_pos_w), dim=-1
        )
        pattern = terrain_sensor.cfg.pattern
        if not hasattr(pattern, "size") or not hasattr(pattern, "resolution"):
            raise TypeError(
                "sampled_foothold_placement requires a grid-pattern terrain sensor."
            )
        safe_foothold_center = _safe_foothold_centers(
            hit_pos_w=hit_pos_w,
            hit_valid=finite_hit,
            grid_size=pattern.size,
            grid_resolution=pattern.resolution,
            foot_length=foot_length,
            foot_width=foot_width,
            edge_margin=edge_margin,
            height_tolerance=foothold_height_tolerance,
        )
        hit_delta = hit_pos_w - stance_pos_w[:, None, :]
        hit_swing_delta = hit_pos_w[..., :2] - swing_pos_w[:, None, :2]
        hit_distance = torch.linalg.vector_norm(hit_delta[..., :2], dim=-1)
        hit_forward = torch.sum(
            hit_delta[..., :2] * forward_axis[:, None, :],
            dim=-1,
        )
        hit_swing_forward = torch.sum(
            hit_swing_delta * forward_axis[:, None, :],
            dim=-1,
        )
        hit_swing_lateral = torch.abs(
            torch.sum(hit_swing_delta * left_axis[:, None, :], dim=-1)
        )
        hit_signed_lateral = (
            torch.sum(hit_delta[..., :2] * left_axis[:, None, :], dim=-1)
            * side_sign[:, None]
        )
        nominal_error = torch.linalg.vector_norm(
            hit_pos_w[..., :2] - nominal_xy[:, None, :],
            dim=-1,
        )
        height_error = torch.abs(hit_pos_w[..., 2] - desired_height[:, None])
        base_safe = (
            finite_hit
            & safe_foothold_center
            & (torch.abs(hit_delta[..., 2]) <= max_step_height)
            & (hit_forward >= required_forward[:, None])
            & (hit_swing_forward >= min_swing_advance)
            & (hit_signed_lateral >= min_feet_distance)
        )
        reachable_safe = _progressive_reachable_candidates(
            base_safe=base_safe,
            hit_distance=hit_distance,
            hit_swing_lateral=hit_swing_lateral,
            max_step_distance=max_step_distance,
            max_gap_step_distance=max_gap_step_distance,
            max_lateral_deviation=max_lateral_deviation,
            fallback_lateral_deviation=fallback_lateral_deviation,
        )
        reachable_safe, _, _ = _prefer_adjacent_height_transition_candidates(
            reachable_safe=reachable_safe,
            hit_height=hit_pos_w[..., 2],
            stance_height=stance_pos_w[:, 2],
            forward_progress=hit_forward,
            min_height_change=step_transition_height_threshold,
            max_height_change=max_preferred_step_height,
            level_tolerance=foothold_height_tolerance,
        )
        feasible = _prefer_nearby_safe_candidates(
            reachable_safe=reachable_safe,
            nominal_error=nominal_error,
            preferred_radius=terrain_snap_radius,
        )
        cost = nominal_error + terrain_height_cost_scale * height_error
        cost = torch.where(
            feasible,
            cost,
            torch.full_like(cost, torch.inf),
        )
        selected_cost, selected_id = torch.min(cost, dim=1)
        selected_valid = torch.isfinite(selected_cost)
        selected_pos_w = hit_pos_w[row, selected_id]

        self._target_valid[env_ids] = False
        self._touchdown_scored[env_ids] = False
        self._target_pos_w[env_ids, local_swing] = selected_pos_w
        target_rel_s = quat_apply_inverse(
            yaw_quat(stance_quat_w),
            selected_pos_w - stance_pos_w,
        )
        self._target_pos_s[env_ids, local_swing] = target_rel_s
        self._target_valid[env_ids, local_swing] = selected_valid

    def _initialize_swing_foot(
        self,
        active: torch.Tensor,
        command: torch.Tensor,
        asset: Entity,
        foot_pos_w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the rear foot for newly active environments."""
        assert self._phase is not None
        assert self._last_swing_foot is not None
        initialize = active & (self._last_swing_foot < 0)
        env_ids = torch.nonzero(initialize, as_tuple=False).flatten()
        if env_ids.numel() == 0:
            return env_ids, torch.empty(0, device=env_ids.device, dtype=torch.long)
        movement_yaw = _command_movement_yaw_w(
            command_xy_b=command[env_ids, :2],
            heading_w=asset.data.heading_w[env_ids],
        )
        forward_axis = torch.stack(
            (torch.cos(movement_yaw), torch.sin(movement_yaw)),
            dim=1,
        )
        foot_progress = torch.sum(
            foot_pos_w[env_ids, :, :2] * forward_axis[:, None, :],
            dim=-1,
        )
        rear_foot = torch.argmin(foot_progress, dim=1)
        return env_ids, rear_foot

    def _begin_swing(
        self,
        env_ids: torch.Tensor,
        swing_foot: torch.Tensor,
        foot_pos_w: torch.Tensor,
        started: torch.Tensor,
    ) -> None:
        """Start or redirect one contact-driven swing and freeze its anchor."""
        assert self._phase is not None
        assert self._last_swing_foot is not None
        assert self._target_valid is not None
        assert self._touchdown_scored is not None
        assert self._swing_started is not None
        assert self._swing_anchor_pos_w is not None
        assert self._last_contact_pos_w is not None
        assert self._last_contact_valid is not None
        if not (
            env_ids.shape == swing_foot.shape == started.shape
            and swing_foot.dtype == torch.long
            and started.dtype == torch.bool
        ):
            raise ValueError("Invalid contact-driven swing batch.")

        anchor = torch.where(
            self._last_contact_valid[env_ids, swing_foot, None],
            self._last_contact_pos_w[env_ids, swing_foot],
            foot_pos_w[env_ids, swing_foot],
        )
        self._last_swing_foot[env_ids] = swing_foot
        self._phase[env_ids] = swing_foot.to(self._phase.dtype) * 0.5
        self._swing_started[env_ids] = started
        self._swing_anchor_pos_w[env_ids, swing_foot] = anchor
        self._target_valid[env_ids] = False
        self._touchdown_scored[env_ids] = False

    def _ensure_buffers(
        self,
        num_envs: int,
        num_feet: int,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> None:
        if (
            self._target_pos_w is not None
            and self._target_pos_w.shape == (num_envs, num_feet, 3)
            and self._target_pos_w.device == torch.device(device)
            and self._target_pos_w.dtype == dtype
        ):
            return
        self._phase = torch.zeros(num_envs, device=device, dtype=dtype)
        self._last_swing_foot = torch.full(
            (num_envs,),
            -1,
            device=device,
            dtype=torch.long,
        )
        self._target_pos_w = torch.zeros(
            (num_envs, num_feet, 3),
            device=device,
            dtype=dtype,
        )
        self._target_pos_s = torch.zeros_like(self._target_pos_w)
        self._target_valid = torch.zeros(
            (num_envs, num_feet),
            device=device,
            dtype=torch.bool,
        )
        self._touchdown_scored = torch.zeros_like(self._target_valid)
        self._swing_started = torch.zeros(
            num_envs,
            device=device,
            dtype=torch.bool,
        )
        self._swing_anchor_pos_w = torch.zeros_like(self._target_pos_w)
        self._last_contact_pos_w = torch.zeros_like(self._target_pos_w)
        self._last_contact_valid = torch.zeros_like(self._target_valid)
