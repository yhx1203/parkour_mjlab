from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import (
    quat_apply,
    wrap_to_pi,
)

if TYPE_CHECKING:
    import viser

    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer


class UniformVelocityCommand(CommandTerm):
    cfg: UniformVelocityCommandCfg

    def __init__(self, cfg: UniformVelocityCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)

        if self.cfg.heading_command and self.cfg.ranges.heading is None:
            raise ValueError("heading_command=True but ranges.heading is set to None.")
        if self.cfg.ranges.heading and not self.cfg.heading_command:
            raise ValueError("ranges.heading is set but heading_command=False.")

        self.robot: Entity = env.scene[cfg.entity_name]

        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_target = torch.zeros(self.num_envs, device=self.device)
        self.heading_error = torch.zeros(self.num_envs, device=self.device)
        self.is_heading_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_standing_env = torch.zeros_like(self.is_heading_env)

        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

        # Set by create_gui() when the viewer is active.
        self._joystick_enabled: viser.GuiCheckboxHandle | None = None
        self._joystick_sliders: list[viser.GuiSliderHandle] = []
        self._joystick_get_env_idx: Callable[[], int] | None = None

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _update_metrics(self) -> None:
        max_command_time = self.cfg.resampling_time_range[1]
        max_command_step = max_command_time / self._env.step_dt
        self.metrics["error_vel_xy"] += (
            torch.norm(
                self.vel_command_b[:, :2] - self.robot.data.root_link_lin_vel_b[:, :2],
                dim=-1,
            )
            / max_command_step
        )
        self.metrics["error_vel_yaw"] += (
            torch.abs(
                self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]
            )
            / max_command_step
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.ang_vel_z)
        self.vel_command_b[env_ids, :] *= (
            torch.norm(self.vel_command_b[env_ids, :], dim=1) > 0.1
        ).unsqueeze(1)
        if self.cfg.heading_command:
            assert self.cfg.ranges.heading is not None
            self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            self.is_heading_env[env_ids] = (
                r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
            )
        self.is_standing_env[env_ids] = (
            r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
        )

        init_vel_mask = r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob
        init_vel_env_ids = env_ids[init_vel_mask]
        if len(init_vel_env_ids) > 0:
            root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
            root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
            root_lin_vel_b = self.robot.data.root_link_lin_vel_b[
                init_vel_env_ids
            ].clone()
            root_lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
            root_lin_vel_w = quat_apply(root_quat, root_lin_vel_b)
            root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids]
            root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
            root_state = torch.cat(
                [root_pos, root_quat, root_lin_vel_w, root_ang_vel_b], dim=-1
            )
            self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)

    def _update_command(self) -> None:
        if self.cfg.heading_command:
            self.heading_error = wrap_to_pi(
                self.heading_target - self.robot.data.heading_w
            )
            env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()
            self.vel_command_b[env_ids, 2] = torch.clip(
                self.cfg.heading_control_stiffness * self.heading_error[env_ids],
                min=self.cfg.ranges.ang_vel_z[0],
                max=self.cfg.ranges.ang_vel_z[1],
            )
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()
        self.vel_command_b[standing_env_ids, :] = 0.0

    # GUI.

    def create_gui(
        self,
        name: str,
        server: "viser.ViserServer",
        get_env_idx: Callable[[], int],
    ) -> None:
        """Create velocity joystick sliders in the Viser viewer."""
        from viser import Icon

        ranges = self.cfg.ranges

        axes = [
            ("lin_vel_x", ranges.lin_vel_x),
            ("lin_vel_y", ranges.lin_vel_y),
            ("ang_vel_z", ranges.ang_vel_z),
        ]
        sliders: list = []

        with server.gui.add_folder(name.capitalize()):
            enabled = server.gui.add_checkbox("Enable", initial_value=False)

            for label, axis_range in axes:
                max_val = max(abs(axis_range[0]), abs(axis_range[1]))
                max_input = server.gui.add_slider(
                    f"Max {label}",
                    initial_value=max_val,
                    step=0.1,
                    min=0.0,
                    max=10.0,
                )
                slider = server.gui.add_slider(
                    label,
                    min=-max_val,
                    max=max_val,
                    step=0.05,
                    initial_value=0.0,
                )

                @max_input.on_update
                def _(_ev, _s=slider, _m=max_input) -> None:
                    _s.min = -_m.value
                    _s.max = _m.value

                sliders.append(slider)

            zero_btn = server.gui.add_button("Zero", icon=Icon.SQUARE_X)

            @zero_btn.on_click
            def _(_) -> None:
                for s in sliders:
                    s.value = 0.0

        # Store GUI state for compute() override.
        self._joystick_enabled = enabled
        self._joystick_sliders = sliders
        self._joystick_get_env_idx = get_env_idx

    def compute(self, dt: float) -> None:
        super().compute(dt)
        if self._joystick_enabled is not None and self._joystick_enabled.value:
            assert self._joystick_get_env_idx is not None
            idx = self._joystick_get_env_idx()
            gui_command = torch.tensor(
                [slider.value for slider in self._joystick_sliders],
                device=self.device,
                dtype=self.vel_command_b.dtype,
            )
            self._apply_gui_command(idx, gui_command)

    def _apply_gui_command(self, env_id: int, command: torch.Tensor) -> None:
        """Apply one body-frame GUI command, including direct yaw control."""
        self.vel_command_b[env_id] = command
        moving = torch.linalg.vector_norm(command[:2]) + torch.abs(command[2]) > 0.1
        self.is_standing_env[env_id] = ~moving
        if not self.cfg.heading_command:
            return
        manual_yaw = torch.abs(command[2]) > 1.0e-6
        self.is_heading_env[env_id] = ~manual_yaw
        if not manual_yaw:
            heading_error = wrap_to_pi(
                self.heading_target[env_id : env_id + 1]
                - self.robot.data.heading_w[env_id : env_id + 1]
            )
            self.heading_error[env_id : env_id + 1] = heading_error
            self.vel_command_b[env_id, 2] = torch.clip(
                self.cfg.heading_control_stiffness * heading_error.squeeze(0),
                min=self.cfg.ranges.ang_vel_z[0],
                max=self.cfg.ranges.ang_vel_z[1],
            )

    # Visualization.

    def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
        """Draw velocity command and actual velocity arrows."""
        env_indices = visualizer.get_env_indices(self.num_envs)
        if not env_indices:
            return

        cmds = self.command.cpu().numpy()
        base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
        heading_ws = self.robot.data.heading_w.cpu().numpy()
        lin_vel_ws = self.robot.data.root_link_lin_vel_w.cpu().numpy()
        ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

        scale = self.cfg.viz.scale
        z_offset = self.cfg.viz.z_offset

        for batch in env_indices:
            base_pos_w = base_pos_ws[batch]
            cmd = cmds[batch]
            heading = heading_ws[batch]
            lin_vel_w = lin_vel_ws[batch]
            ang_vel_b = ang_vel_bs[batch]

            # Skip if robot appears uninitialized (at origin).
            if np.linalg.norm(base_pos_w) < 1e-6:
                continue

            # Command linear velocity arrow (blue).
            cmd_lin_from = base_pos_w + np.array([0, 0, z_offset]) * scale
            cmd_lin_w = np.array(
                [
                    np.cos(heading) * cmd[0] - np.sin(heading) * cmd[1],
                    np.sin(heading) * cmd[0] + np.cos(heading) * cmd[1],
                    0.0,
                ]
            )
            cmd_lin_to = cmd_lin_from + cmd_lin_w * scale
            visualizer.add_arrow(
                cmd_lin_from, cmd_lin_to, color=(0.2, 0.2, 0.6, 0.6), width=0.015
            )

            # Command angular velocity arrow (green).
            cmd_ang_from = cmd_lin_from
            cmd_ang_to = cmd_ang_from + np.array([0, 0, cmd[2]]) * scale
            visualizer.add_arrow(
                cmd_ang_from, cmd_ang_to, color=(0.2, 0.6, 0.2, 0.6), width=0.015
            )

            # Actual linear velocity arrow (cyan).
            act_lin_from = cmd_lin_from
            act_lin_to = (
                act_lin_from + np.array([lin_vel_w[0], lin_vel_w[1], 0]) * scale
            )
            visualizer.add_arrow(
                act_lin_from, act_lin_to, color=(0.0, 0.6, 1.0, 0.7), width=0.015
            )

            # Actual angular velocity arrow (light green).
            act_ang_from = act_lin_from
            act_ang_to = act_ang_from + np.array([0, 0, ang_vel_b[2]]) * scale
            visualizer.add_arrow(
                act_ang_from, act_ang_to, color=(0.0, 1.0, 0.4, 0.7), width=0.015
            )


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(CommandTermCfg):
    """Body-frame planar velocity command with optional world-heading control."""

    entity_name: str
    heading_command: bool = False
    heading_control_stiffness: float = 1.0
    rel_standing_envs: float = 0.0
    rel_heading_envs: float = 1.0
    init_velocity_prob: float = 0.0

    @dataclass
    class Ranges:
        lin_vel_x: tuple[float, float]
        lin_vel_y: tuple[float, float]
        ang_vel_z: tuple[float, float]
        heading: tuple[float, float] | None = None

    ranges: Ranges

    @dataclass
    class VizCfg:
        z_offset: float = 0.2
        scale: float = 0.5

    viz: VizCfg = field(default_factory=VizCfg)

    def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
        return UniformVelocityCommand(self, env)

    def __post_init__(self):
        if self.heading_command and self.ranges.heading is None:
            raise ValueError(
                "The velocity command has heading commands active (heading_command=True) but "
                "the `ranges.heading` parameter is set to None."
            )


YawModeProbabilities = tuple[float, float, float]


def _yaw_modes(
    flat_mask: torch.Tensor,
    mode_samples: torch.Tensor,
    flat_probabilities: YawModeProbabilities,
    obstacle_probabilities: YawModeProbabilities,
) -> torch.Tensor:
    """Select 0=straight, 1=gentle turn, or 2=full turn per environment."""
    straight_probability = torch.where(
        flat_mask,
        flat_probabilities[0],
        obstacle_probabilities[0],
    )
    gentle_cutoff = straight_probability + torch.where(
        flat_mask,
        flat_probabilities[1],
        obstacle_probabilities[1],
    )

    modes = torch.zeros_like(mode_samples, dtype=torch.long)
    modes[mode_samples >= straight_probability] = 1
    modes[mode_samples >= gentle_cutoff] = 2
    return modes


class TerrainAwareVelocityCommand(UniformVelocityCommand):
    """Allow walking turns on flat terrain while keeping obstacle lanes straight."""

    cfg: TerrainAwareVelocityCommandCfg

    def __init__(
        self,
        cfg: TerrainAwareVelocityCommandCfg,
        env: ManagerBasedRlEnv,
    ) -> None:
        super().__init__(cfg, env)
        self.is_flat_env = torch.zeros_like(self.is_heading_env)
        self.is_turning_env = torch.zeros_like(self.is_heading_env)
        self.metrics["flat_fraction"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["turning_fraction"] = torch.zeros(
            self.num_envs, device=self.device
        )
        self.metrics["turning_error_vel_yaw"] = torch.zeros(
            self.num_envs, device=self.device
        )

    def _update_metrics(self) -> None:
        super()._update_metrics()
        max_command_step = self.cfg.resampling_time_range[1] / self._env.step_dt
        turning = self.is_turning_env.float()
        self.metrics["flat_fraction"] += self.is_flat_env.float() / max_command_step
        self.metrics["turning_fraction"] += turning / max_command_step
        self.metrics["turning_error_vel_yaw"] += (
            torch.abs(
                self.vel_command_b[:, 2] - self.robot.data.root_link_ang_vel_b[:, 2]
            )
            * turning
            / max_command_step
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.lin_vel_x)
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.lin_vel_y)
        self.vel_command_b[env_ids, 2] = 0.0
        if self.cfg.heading_command:
            assert self.cfg.ranges.heading is not None
            self.heading_target[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            self.is_heading_env[env_ids] = (
                r.uniform_(0.0, 1.0) <= self.cfg.rel_heading_envs
            )

        standing = r.uniform_(0.0, 1.0) <= self.cfg.rel_standing_envs
        flat_mask = self._flat_terrain_mask(env_ids)
        modes = _yaw_modes(
            flat_mask=flat_mask,
            mode_samples=torch.rand(len(env_ids), device=self.device),
            flat_probabilities=self.cfg.flat_yaw_probabilities,
            obstacle_probabilities=self.cfg.obstacle_yaw_probabilities,
        )
        turning = (modes != 0) & ~standing

        self.is_standing_env[env_ids] = standing
        self.is_flat_env[env_ids] = flat_mask
        self.is_turning_env[env_ids] = turning

        turning_env_ids = env_ids[turning]
        if len(turning_env_ids) > 0:
            self.is_heading_env[turning_env_ids] = False

        gentle_env_ids = env_ids[(modes == 1) & ~standing]
        if len(gentle_env_ids) > 0:
            self.vel_command_b[gentle_env_ids, 2] = torch.empty(
                len(gentle_env_ids), device=self.device
            ).uniform_(*self.cfg.gentle_ang_vel_z)

        full_env_ids = env_ids[(modes == 2) & ~standing]
        if len(full_env_ids) > 0:
            min_yaw_rate, max_yaw_rate = self.cfg.full_turning_ang_vel_z
            yaw_rate = torch.empty(len(full_env_ids), device=self.device).uniform_(
                min_yaw_rate, max_yaw_rate
            )
            turn_sign = torch.where(
                torch.rand(len(full_env_ids), device=self.device) < 0.5,
                -torch.ones_like(yaw_rate),
                torch.ones_like(yaw_rate),
            )
            self.vel_command_b[full_env_ids, 2] = turn_sign * yaw_rate

        init_vel_mask = r.uniform_(0.0, 1.0) < self.cfg.init_velocity_prob
        init_vel_env_ids = env_ids[init_vel_mask]
        if len(init_vel_env_ids) > 0:
            root_pos = self.robot.data.root_link_pos_w[init_vel_env_ids]
            root_quat = self.robot.data.root_link_quat_w[init_vel_env_ids]
            root_lin_vel_b = self.robot.data.root_link_lin_vel_b[
                init_vel_env_ids
            ].clone()
            root_lin_vel_b[:, :2] = self.vel_command_b[init_vel_env_ids, :2]
            root_lin_vel_w = quat_apply(root_quat, root_lin_vel_b)
            root_ang_vel_b = self.robot.data.root_link_ang_vel_b[init_vel_env_ids]
            root_ang_vel_b[:, 2] = self.vel_command_b[init_vel_env_ids, 2]
            root_state = torch.cat(
                [root_pos, root_quat, root_lin_vel_w, root_ang_vel_b], dim=-1
            )
            self.robot.write_root_state_to_sim(root_state, init_vel_env_ids)

    def _apply_gui_command(self, env_id: int, command: torch.Tensor) -> None:
        """Permit manual yaw on flat terrain and keep obstacle lanes forward."""
        env_ids = torch.tensor([env_id], device=self.device)
        is_flat = bool(self._flat_terrain_mask(env_ids)[0].item())
        requested_turn = is_flat and bool(torch.abs(command[2]).item() > 1.0e-6)
        applied_command = command.clone()
        if not is_flat:
            applied_command[2] = 0.0
        super()._apply_gui_command(env_id, applied_command)
        self.is_flat_env[env_id] = is_flat
        self.is_turning_env[env_id] = requested_turn

    def _flat_terrain_mask(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Return which selected environments are assigned to flat terrain."""
        terrain = self._env.scene.terrain
        if terrain is None or terrain.cfg.terrain_generator is None:
            return torch.ones(len(env_ids), dtype=torch.bool, device=self.device)

        terrain_generator = terrain.cfg.terrain_generator
        terrain_names = list(terrain_generator.sub_terrains)
        if "flat" not in terrain_names:
            return torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)

        proportions = torch.tensor(
            [cfg.proportion for cfg in terrain_generator.sub_terrains.values()],
            device=self.device,
            dtype=torch.float,
        )
        cumulative_proportions = torch.cumsum(proportions / proportions.sum(), dim=0)
        column_fractions = (
            torch.arange(
                terrain_generator.num_cols,
                device=self.device,
                dtype=torch.float,
            )
            / terrain_generator.num_cols
            + 0.001
        )
        column_terrain_ids = torch.sum(
            column_fractions.unsqueeze(1) >= cumulative_proportions.unsqueeze(0),
            dim=1,
        ).clamp(max=len(terrain_names) - 1)
        env_terrain_ids = column_terrain_ids[terrain.terrain_types[env_ids]]
        return env_terrain_ids == terrain_names.index("flat")


@dataclass(kw_only=True)
class TerrainAwareVelocityCommandCfg(UniformVelocityCommandCfg):
    """Terrain-conditioned straight/gentle/full walking-turn command."""

    flat_yaw_probabilities: YawModeProbabilities = (0.20, 0.40, 0.40)
    obstacle_yaw_probabilities: YawModeProbabilities = (1.00, 0.00, 0.00)
    gentle_ang_vel_z: tuple[float, float] = (-0.30, 0.30)
    full_turning_ang_vel_z: tuple[float, float] = (0.30, 0.80)

    def build(self, env: ManagerBasedRlEnv) -> TerrainAwareVelocityCommand:
        return TerrainAwareVelocityCommand(self, env)

    def __post_init__(self) -> None:
        super().__post_init__()
        self._validate_probabilities("flat", self.flat_yaw_probabilities)
        self._validate_probabilities("obstacle", self.obstacle_yaw_probabilities)
        if self.gentle_ang_vel_z[0] > self.gentle_ang_vel_z[1]:
            raise ValueError("gentle_ang_vel_z must be an increasing range.")
        min_yaw_rate, max_yaw_rate = self.full_turning_ang_vel_z
        if not 0.0 < min_yaw_rate <= max_yaw_rate:
            raise ValueError(
                "full_turning_ang_vel_z must be a positive increasing range."
            )
        configured_max_yaw = max(abs(value) for value in self.ranges.ang_vel_z)
        if max_yaw_rate > configured_max_yaw:
            raise ValueError("full_turning_ang_vel_z exceeds ranges.ang_vel_z.")

    @staticmethod
    def _validate_probabilities(
        terrain_name: str,
        probabilities: YawModeProbabilities,
    ) -> None:
        if any(probability < 0.0 for probability in probabilities):
            raise ValueError(f"{terrain_name} yaw probabilities must be non-negative.")
        if abs(sum(probabilities) - 1.0) > 1.0e-6:
            raise ValueError(f"{terrain_name} yaw probabilities must sum to 1.")
