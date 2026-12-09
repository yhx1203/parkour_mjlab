"""Five mutually exclusive flat modes; obstacle lanes retain forward commands."""

from dataclasses import dataclass
import math

import torch

from mjlab.managers.command_manager import CommandTerm
from src.tasks.cref.mdp.terrain_velocity_command import (
    TerrainAwareVelocityCommand, TerrainAwareVelocityCommandCfg,
)


class CReFVelocityCommand(TerrainAwareVelocityCommand):
    cfg: "CReFVelocityCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.target_command_b = torch.zeros_like(self.vel_command_b)
        # 0=stand, 1=pivot, 2=straight, 3=gentle, 4=sharp; -1=obstacle.
        self.flat_mode = torch.full((self.num_envs,), -1, device=self.device, dtype=torch.long)
        self._command_dt = env.step_dt
        self._acceleration = torch.tensor(cfg.command_acceleration, device=self.device)
        self.metrics["pivot_fraction"] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        previous = self.vel_command_b[env_ids].clone()
        # Keep the parent's heading/standing behavior for obstacle lanes.
        super()._resample_command(env_ids)
        flat = self.is_flat_env[env_ids]
        obstacle_ids = env_ids[~flat]
        self.vel_command_b[obstacle_ids, 0] = torch.empty(
            len(obstacle_ids), device=self.device
        ).uniform_(*self.cfg.obstacle_lin_vel_x)
        self.flat_mode[env_ids] = -1
        flat_ids = env_ids[flat]
        cutoffs = torch.tensor(self.cfg.flat_mode_probabilities, device=self.device).cumsum(0)
        modes = torch.bucketize(torch.rand(len(flat_ids), device=self.device), cutoffs[:-1])
        self.flat_mode[flat_ids] = modes
        self.vel_command_b[flat_ids] = 0.0
        self.is_standing_env[flat_ids] = modes == 0
        self.is_heading_env[flat_ids] = modes == 2
        self.is_turning_env[flat_ids] = (modes == 1) | (modes >= 3)
        for mode, speed_range in (
            (2, self.cfg.straight_lin_vel_x),
            (3, self.cfg.gentle_lin_vel_x),
            (4, self.cfg.sharp_lin_vel_x),
        ):
            ids = flat_ids[modes == mode]
            self.vel_command_b[ids, 0] = torch.empty(len(ids), device=self.device).uniform_(*speed_range)
        ids = flat_ids[modes == 3]
        self.vel_command_b[ids, 2] = torch.empty(len(ids), device=self.device).uniform_(
            *self.cfg.gentle_ang_vel_z
        )
        for mode, yaw_range in ((1, self.cfg.pivot_ang_vel_z), (4, self.cfg.full_turning_ang_vel_z)):
            ids = flat_ids[modes == mode]
            magnitude = torch.empty(len(ids), device=self.device).uniform_(*yaw_range)
            sign = torch.where(torch.rand(len(ids), device=self.device) < 0.5, -1.0, 1.0)
            self.vel_command_b[ids, 2] = magnitude * sign
        self.vel_command_b[env_ids[self.is_standing_env[env_ids]]] = 0.0
        self.target_command_b[env_ids] = self.vel_command_b[env_ids]
        # Resampling changes the target, never the command observed by the policy.
        self.vel_command_b[env_ids] = previous

    def compute(self, dt):
        self._command_dt = dt
        # Apply GUI targets inside _update_command so they use the same ramp.
        CommandTerm.compute(self, dt)

    def _update_command(self):
        previous = self.vel_command_b.clone()
        self.vel_command_b.copy_(self.target_command_b)
        super()._update_command()
        stop_id = None
        if self._joystick_enabled is not None and self._joystick_enabled.value:
            idx = self._joystick_get_env_idx()
            gui = torch.tensor([s.value for s in self._joystick_sliders], device=self.device,
                               dtype=self.vel_command_b.dtype)
            self._apply_gui_command(idx, gui)
            if bool(torch.all(gui == 0)):
                stop_id = idx
        self.target_command_b.copy_(self.vel_command_b)
        limit = self._acceleration * self._command_dt
        self.vel_command_b.copy_(previous + torch.clamp(self.target_command_b - previous, -limit, limit))
        if stop_id is not None:
            self.vel_command_b[stop_id] = 0.0

    def _apply_gui_command(self, env_id, command):
        super()._apply_gui_command(env_id, command)
        if bool(torch.all(command == 0)):
            # Explicit GUI stop must not introduce heading correction or coasting.
            self.vel_command_b[env_id] = 0.0
            self.is_heading_env[env_id] = False
            self.is_turning_env[env_id] = False

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        self.vel_command_b[env_ids] = 0.0
        return extras

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["pivot_fraction"] += (self.flat_mode == 1).float() * (
            self._command_dt / self.cfg.resampling_time_range[1]
        )


@dataclass(kw_only=True)
class CReFVelocityCommandCfg(TerrainAwareVelocityCommandCfg):
    # Probabilities include standing, unlike the inherited conditional yaw modes.
    flat_mode_probabilities: tuple[float, float, float, float, float] = (.10, .15, .35, .25, .15)
    straight_lin_vel_x: tuple[float, float] = (.15, .8)
    gentle_lin_vel_x: tuple[float, float] = (.2, .7)
    sharp_lin_vel_x: tuple[float, float] = (.1, .4)
    pivot_ang_vel_z: tuple[float, float] = (.5, 1.0)
    obstacle_lin_vel_x: tuple[float, float] = (.4, .8)
    # Per-axis slew limits: m/s^2, m/s^2, rad/s^2. 0 -> .8 takes .5 s.
    command_acceleration: tuple[float, float, float] = (1.6, 1.6, 1.6)
    joystick_max_speed: float = .8

    def build(self, env):
        return CReFVelocityCommand(self, env)

    def __post_init__(self):
        super().__post_init__()
        if len(self.flat_mode_probabilities) != 5 or not all(
            math.isfinite(p) for p in self.flat_mode_probabilities
        ):
            raise ValueError("Expected five finite flat mode probabilities.")
        self._validate_probabilities("flat modes", self.flat_mode_probabilities)
        if len(self.command_acceleration) != 3 or not all(
            math.isfinite(a) and a > 0 for a in self.command_acceleration
        ):
            raise ValueError("Command acceleration must contain three positive finite limits.")
        for name in ("straight_lin_vel_x", "gentle_lin_vel_x", "sharp_lin_vel_x", "obstacle_lin_vel_x"):
            low, high = getattr(self, name)
            if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high <= .8):
                raise ValueError(f"Invalid CReF range: {name}.")
        low, high = self.pivot_ang_vel_z
        if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
            raise ValueError("Invalid CReF range: pivot_ang_vel_z.")
        if self.ranges.ang_vel_z[0] > -high or self.ranges.ang_vel_z[1] < high:
            raise ValueError("pivot_ang_vel_z exceeds ranges.ang_vel_z in one or both directions.")
        if self.init_velocity_prob != 0:
            raise ValueError("CReF ramps start from rest; init_velocity_prob must be zero.")
