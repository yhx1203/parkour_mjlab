"""Play the G1 CReF policy."""

import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

# Use the task and assets from this checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src  # noqa: E402, F401

from typing import Any, Literal

import mjlab
import mujoco
import numpy as np
import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


class NativeVelocityKeyboardController:
    """Keyboard velocity override for native MuJoCo play mode."""

    def __init__(
        self,
        env: RslRlVecEnvWrapper,
        command_name: str = "twist",
        lin_vel_step: float = 0.05,
        yaw_vel_step: float = 0.05,
    ) -> None:
        self.command_name = command_name
        self.lin_vel_step = lin_vel_step
        self.yaw_vel_step = yaw_vel_step
        self.enabled = False
        self.command = torch.zeros(3, device=env.unwrapped.device)
        self.term = env.unwrapped.command_manager.get_term(command_name)
        self.ranges = getattr(self.term.cfg, "ranges", None)
        self._command_buffer = self._resolve_command_buffer()

        original_compute = self.term.compute

        def compute_with_keyboard(dt: float) -> None:
            original_compute(dt)
            self.apply()

        self.term.compute = compute_with_keyboard

    def handle_key(self, key: int) -> None:
        from mjlab.viewer.native.keys import (
            KEY_DOWN,
            KEY_KP_2,
            KEY_KP_4,
            KEY_KP_6,
            KEY_KP_8,
            KEY_LEFT,
            KEY_RIGHT,
            KEY_UP,
        )

        if key in (KEY_UP, KEY_KP_8):
            self.command[0] += self.lin_vel_step
        elif key in (KEY_DOWN, KEY_KP_2):
            self.command[0] -= self.lin_vel_step
        elif key in (KEY_LEFT, KEY_KP_4):
            self.command[2] += self.yaw_vel_step
        elif key in (KEY_RIGHT, KEY_KP_6):
            self.command[2] -= self.yaw_vel_step
        else:
            return

        self.enabled = True
        self._clamp_command()
        self.apply()
        print(
            "[CMD] "
            f"lin_vel_x={self.command[0].item():+.2f} m/s, "
            f"ang_vel_z={self.command[2].item():+.2f} rad/s"
        )

    def apply(self) -> None:
        if not self.enabled:
            return
        self._command_buffer[:, :] = self.command
        if hasattr(self.term, "is_heading_env"):
            self.term.is_heading_env[:] = False
        if hasattr(self.term, "is_standing_env"):
            self.term.is_standing_env[:] = False

    def _resolve_command_buffer(self) -> torch.Tensor:
        """Support both body-frame MJLab and world-frame CReF command terms."""
        for field_name in ("vel_command_b", "vel_command_w"):
            buffer = getattr(self.term, field_name, None)
            if isinstance(buffer, torch.Tensor):
                return buffer

        buffer = getattr(self.term, "command", None)
        if (
            isinstance(buffer, torch.Tensor)
            and buffer.ndim == 2
            and buffer.shape[-1] == 3
        ):
            return buffer
        raise TypeError(
            f"Command term {type(self.term).__name__!r} does not expose a writable "
            "3-axis velocity command buffer."
        )

    def _clamp_command(self) -> None:
        if self.ranges is None:
            return
        self.command[0] = torch.clamp(
            self.command[0],
            min=self.ranges.lin_vel_x[0],
            max=self.ranges.lin_vel_x[1],
        )
        self.command[1] = torch.clamp(
            self.command[1],
            min=self.ranges.lin_vel_y[0],
            max=self.ranges.lin_vel_y[1],
        )
        self.command[2] = torch.clamp(
            self.command[2],
            min=self.ranges.ang_vel_z[0],
            max=self.ranges.ang_vel_z[1],
        )


class FootholdPlacementDebugAdapter:
    """Expose the foothold reward debug drawing to older MJLab viewers."""

    def __init__(self, env: ManagerBasedRlEnv, term_name: str) -> None:
        self.env = env
        self.term_name = term_name
        self._debug_vis_enabled = True

    def debug_vis(self, visualizer) -> None:
        if not self._debug_vis_enabled:
            return
        term = self._get_reward_func()
        if term is not None and hasattr(term, "debug_vis"):
            term.debug_vis(visualizer)

    def _get_reward_func(self) -> Any | None:
        reward_manager = self.env.reward_manager
        if not hasattr(reward_manager, "get_term_cfg"):
            return None
        try:
            return reward_manager.get_term_cfg(self.term_name).func
        except ValueError:
            return None


def _install_foothold_debug_visualizer(
    env: ManagerBasedRlEnv,
    term_name: str = "guidance_point_tracking",
) -> None:
    """Register landing-target visualization on MJLab builds without reward GUI."""
    reward_manager = env.reward_manager
    if hasattr(reward_manager, "get_visualizable_terms"):
        try:
            if any(
                name == term_name for name, _ in reward_manager.get_visualizable_terms()
            ):
                return
        except Exception:
            pass
    if not hasattr(reward_manager, "get_term_cfg"):
        return
    try:
        term = reward_manager.get_term_cfg(term_name).func
    except ValueError:
        return
    if not hasattr(term, "debug_vis"):
        return

    adapter = FootholdPlacementDebugAdapter(env, term_name)
    if hasattr(env, "manager_visualizers"):
        env.manager_visualizers[term_name] = adapter

    command_manager = env.command_manager
    if getattr(command_manager, "_foothold_debug_gui_installed", False):
        return
    original_create_debug_vis_gui = command_manager.create_debug_vis_gui

    label = (
        "Guidance point"
        if term_name == "guidance_point_tracking"
        else "Foothold placement"
    )

    def create_debug_vis_gui_with_foothold(server, *args, **kwargs):
        result = original_create_debug_vis_gui(server, *args, **kwargs)
        checkbox = server.gui.add_checkbox(
            label,
            initial_value=adapter._debug_vis_enabled,
        )

        @checkbox.on_update
        def _(_) -> None:
            adapter._debug_vis_enabled = checkbox.value
            on_change = kwargs.get("on_change")
            if on_change is not None:
                on_change()

        return result

    command_manager.create_debug_vis_gui = create_debug_vis_gui_with_foothold
    command_manager._foothold_debug_gui_installed = True
    print(f"[INFO]: {label} debug visualization enabled for play.")


def _colorize_depth(depth: np.ndarray, max_depth: float) -> np.ndarray:
    """Convert metric depth to an RGB image (near=warm, far=cool)."""
    valid = np.isfinite(depth) & (depth > 0.0)
    normalized = np.nan_to_num(
        depth / max_depth,
        nan=1.0,
        posinf=1.0,
        neginf=0.0,
    )
    normalized = np.clip(normalized, 0.0, 1.0)

    color_stops = np.array(
        (
            (255, 55, 20),
            (255, 220, 45),
            (40, 210, 210),
            (40, 90, 220),
            (15, 20, 55),
        ),
        dtype=np.float32,
    )
    scaled = normalized * (len(color_stops) - 1)
    lower = np.minimum(scaled.astype(np.int32), len(color_stops) - 2)
    blend = (scaled - lower)[..., None]
    image = color_stops[lower] * (1.0 - blend) + color_stops[lower + 1] * blend
    image[~valid] = 0.0
    return image.astype(np.uint8)


def _network_depth_for_display(
    env: ManagerBasedRlEnv,
    env_idx: int,
    group_name: str,
    term_name: str,
) -> torch.Tensor:
    """Return one environment's exact network-depth tensor as ``(C, H, W)``."""
    obs_buf = env.obs_buf
    if group_name not in obs_buf:
        raise ValueError(
            f"Network-depth observation group {group_name!r} is unavailable; "
            f"available groups: {tuple(obs_buf)}."
        )
    depth = obs_buf[group_name]
    if isinstance(depth, dict):
        if term_name not in depth:
            raise ValueError(
                f"Network-depth group {group_name!r} has no term {term_name!r}."
            )
        depth = depth[term_name]
    if not isinstance(depth, torch.Tensor):
        raise TypeError(
            f"Network-depth observation must be a tensor, got {type(depth).__name__}."
        )
    if env_idx < 0 or env_idx >= depth.shape[0]:
        raise IndexError(
            f"Network-depth env index {env_idx} is outside batch size {depth.shape[0]}."
        )
    if depth.ndim == 4:
        return depth[env_idx]
    if depth.ndim != 2:
        raise ValueError(
            "Expected network depth with shape (N,C,H,W) or flattened (N,D), "
            f"got {tuple(depth.shape)}."
        )

    term_cfg = env.observation_manager.get_term_cfg(group_name, term_name)
    params = term_cfg.params
    history_length = int(
        params.get("frame_history_length", max(1, int(term_cfg.history_length)))
    )
    sensor_name = params.get("sensor_name")
    if not isinstance(sensor_name, str):
        raise ValueError(
            f"Network-depth term {group_name!r}/{term_name!r} has no sensor_name."
        )
    sensor = env.scene[sensor_name]
    image_cfg = getattr(sensor.cfg, "pattern", sensor.cfg)
    height = int(image_cfg.height)
    width = int(image_cfg.width)

    crop_region = params.get("crop_region", getattr(sensor.cfg, "crop_region", None))
    if crop_region is not None:
        crop_up, crop_down, crop_left, crop_right = crop_region
        height -= int(crop_up) + int(crop_down)
        width -= int(crop_left) + int(crop_right)
    else:
        height -= int(params.get("crop_up", 0)) + int(params.get("crop_down", 0))
        width -= int(params.get("crop_left", 0)) + int(params.get("crop_right", 0))

    expected_size = history_length * height * width
    if height <= 0 or width <= 0 or depth.shape[-1] != expected_size:
        raise ValueError(
            f"Cannot reshape network depth {tuple(depth.shape)} as "
            f"({history_length}, {height}, {width}); expected {expected_size} values."
        )
    return depth[env_idx].reshape(history_length, height, width)


class NativeDepthMujocoViewer(NativeMujocoViewer):
    """Native MuJoCo viewer with a live camera-depth image overlay."""

    def __init__(
        self,
        env,
        policy,
        sensor_name: str,
        max_depth: float,
        display_scale: int,
        key_callback=None,
    ) -> None:
        if max_depth <= 0.0:
            raise ValueError("--depth-max must be positive.")
        if display_scale <= 0:
            raise ValueError("--depth-display-scale must be positive.")
        super().__init__(env, policy, key_callback=key_callback)
        self._depth_sensor_name = sensor_name
        self._depth_max = max_depth
        self._depth_display_scale = display_scale
        self._depth_warned = False

    def _update_debug_visualizers(self, viewer) -> None:
        super()._update_debug_visualizers(viewer)
        self._update_depth_overlay(viewer)

    def _update_depth_overlay(self, viewer) -> None:
        try:
            sensor = self.env.unwrapped.scene[self._depth_sensor_name]
            depth_data = sensor.data.depth
        except (KeyError, AttributeError) as exc:
            if not self._depth_warned:
                print(
                    f"[WARN]: Cannot display depth sensor {self._depth_sensor_name!r}: {exc}"
                )
                self._depth_warned = True
            viewer.clear_images()
            return

        if depth_data is None or self.env_idx >= depth_data.shape[0]:
            if not self._depth_warned:
                print(
                    f"[WARN]: Depth sensor {self._depth_sensor_name!r} has no depth data."
                )
                self._depth_warned = True
            viewer.clear_images()
            return

        depth = depth_data[self.env_idx].detach().float().cpu().numpy().squeeze(-1)
        image = _colorize_depth(depth, self._depth_max)
        image = np.repeat(image, self._depth_display_scale, axis=0)
        image = np.repeat(image, self._depth_display_scale, axis=1)
        image = self._fit_image_to_viewport(image, viewer.viewport)

        margin = 12
        height, width = image.shape[:2]
        viewport = mujoco.MjrRect(
            max(0, int(viewer.viewport.width) - width - margin),
            max(0, int(viewer.viewport.height) - height - margin),
            width,
            height,
        )
        viewer.set_images((viewport, image))

    @staticmethod
    def _fit_image_to_viewport(
        image: np.ndarray,
        viewport: mujoco.MjrRect,
        margin: int = 12,
    ) -> np.ndarray:
        available_width = max(1, int(viewport.width) - 2 * margin)
        available_height = max(1, int(viewport.height) - 2 * margin)
        height, width = image.shape[:2]
        fit_scale = min(1.0, available_width / width, available_height / height)
        if fit_scale >= 1.0:
            return image

        target_width = max(1, int(width * fit_scale))
        target_height = max(1, int(height * fit_scale))
        x_idx = np.linspace(0, width - 1, target_width).round().astype(np.int32)
        y_idx = np.linspace(0, height - 1, target_height).round().astype(np.int32)
        return image[y_idx][:, x_idx]

    def close(self) -> None:
        if self.viewer is not None and self.viewer.is_running():
            self.viewer.clear_images()
        super().close()


class _NetworkDepthViserMixin:
    """Viser panel showing the newest exact depth frame consumed by the policy."""

    def __init__(
        self,
        env,
        policy,
        *args,
        network_depth_group: str = "camera",
        network_depth_term: str = "front_depth",
        **kwargs,
    ) -> None:
        self._network_depth_group = network_depth_group
        self._network_depth_term = network_depth_term
        super().__init__(env, policy, *args, **kwargs)

    def setup(self) -> None:
        super().setup()
        depth = self._get_network_depth()
        channels, height, width = depth.shape
        display_scale = max(1, 256 // width)
        display_height = height * display_scale
        display_width = width * display_scale

        with self._server.gui.add_folder("Policy Network Depth"):
            self._server.gui.add_markdown(
                "Newest channel of the exact depth observation after cropping, invalid "
                "sample handling, Gaussian blur, and normalization."
            )
            self._network_depth_handle = self._server.gui.add_image(
                image=np.zeros((display_height, display_width, 3), dtype=np.uint8),
                label=(
                    f"{self._network_depth_group} newest ({height}×{width}, "
                    f"channel {channels}/{channels})"
                ),
                format="png",
            )
        self._network_depth_display_scale = display_scale
        self._update_network_depth_image()

    def _get_network_depth(self) -> torch.Tensor:
        return _network_depth_for_display(
            self.env.unwrapped,
            int(self._scene.env_idx),
            self._network_depth_group,
            self._network_depth_term,
        )

    def _update_network_depth_image(self) -> None:
        raw = self._get_network_depth().detach()
        depth = raw.float() / 255.0 if raw.dtype == torch.uint8 else raw.float()
        depth = depth.clamp(0.0, 1.0)
        newest = (depth[-1].cpu().numpy() * 255.0).astype(np.uint8)
        if self._network_depth_display_scale > 1:
            newest = np.repeat(
                np.repeat(newest, self._network_depth_display_scale, axis=0),
                self._network_depth_display_scale,
                axis=1,
            )
        self._network_depth_handle.image = np.repeat(newest[..., None], 3, axis=-1)

    def sync_env_to_viewer(self) -> None:
        super().sync_env_to_viewer()
        self._update_network_depth_image()


class NetworkDepthViserPlayViewer(_NetworkDepthViserMixin, ViserPlayViewer):
    """Standard Viser playback with exact policy-depth visualization."""


class AttentionViserPlayViewer(ViserPlayViewer):
    """Viser viewer that overlays terrain-attention weights on ray-hit points."""

    def __init__(
        self,
        env,
        policy,
        sensor_name: str = "terrain_scan",
        radius: float = 0.018,
        top_k: int = 24,
    ) -> None:
        super().__init__(env, policy)
        self._attention_sensor_name = sensor_name
        self._attention_radius = radius
        self._attention_top_k = top_k
        self._attention_enabled = True
        self._attention_warned = False

    def setup(self) -> None:
        super().setup()
        with self._server.gui.add_folder("Attention"):
            checkbox = self._server.gui.add_checkbox(
                "Terrain attention",
                initial_value=self._attention_enabled,
            )

            @checkbox.on_update
            def _(_) -> None:
                self._attention_enabled = checkbox.value
                self._scene.needs_update = True

    def _queue_debug_visualizers(self) -> None:
        super()._queue_debug_visualizers()
        if not self._attention_enabled:
            return
        with self._sim_lock:
            self._queue_attention_visualization()

    def _queue_attention_visualization(self) -> None:
        attn = getattr(self.policy, "last_attention_weights", None)
        if attn is None:
            if not self._attention_warned:
                print(
                    "[WARN]: Policy has no last_attention_weights; attention overlay is idle."
                )
                self._attention_warned = True
            return

        env = self.env.unwrapped
        try:
            sensor = env.scene[self._attention_sensor_name]
        except Exception:
            if not self._attention_warned:
                print(
                    f"[WARN]: Attention sensor not found: {self._attention_sensor_name}"
                )
                self._attention_warned = True
            return

        data = sensor.data
        env_idx = int(getattr(self._scene, "env_idx", 0))
        if env_idx >= data.hit_pos_w.shape[0]:
            return

        attn_vec = self._get_attention_vector(attn, env_idx)
        if attn_vec is None or attn_vec.numel() == 0:
            return

        hits, distances = self._select_attention_hits(
            data.hit_pos_w[env_idx],
            data.distances[env_idx],
            int(attn_vec.numel()),
        )
        if hits is None or distances is None:
            return

        n = min(int(attn_vec.numel()), int(hits.shape[0]))
        hits = hits[:n]
        distances = distances[:n]
        attn_vec = attn_vec[:n]

        valid = distances >= 0
        if not bool(valid.any()):
            return

        hits = hits[valid].detach().cpu()
        attn_vec = attn_vec[valid].detach().cpu()
        if self._attention_top_k > 0 and attn_vec.numel() > self._attention_top_k:
            keep = torch.topk(attn_vec, k=self._attention_top_k).indices
            hits = hits[keep]
            attn_vec = attn_vec[keep]

        attn_norm = (attn_vec - attn_vec.min()) / (
            attn_vec.max() - attn_vec.min() + 1e-6
        )

        for idx in range(hits.shape[0]):
            weight = float(attn_norm[idx])
            point = hits[idx].clone()
            point[2] += 0.05
            radius = self._attention_radius * (0.8 + 2.2 * weight)
            color = (1.0, 0.18 + 0.62 * weight, 0.05, 0.95)
            self._scene.add_sphere(
                center=point,
                radius=radius,
                color=color,
                label=f"attention_{idx}",
            )

    @staticmethod
    def _get_attention_vector(attn: torch.Tensor, env_idx: int) -> torch.Tensor | None:
        attn = attn.detach()
        if env_idx >= attn.shape[0]:
            return None
        if attn.ndim == 2:
            return attn[env_idx]
        if attn.ndim == 3:
            # PyTorch MultiheadAttention with averaged heads: [batch, target_len, src_len].
            return attn[env_idx, 0]
        if attn.ndim == 4:
            # Non-averaged heads: [batch, heads, target_len, src_len].
            return attn[env_idx, :, 0].mean(dim=0)
        return None

    def _select_attention_hits(
        self,
        hits: torch.Tensor,
        distances: torch.Tensor,
        n_attn: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        n_rays = int(hits.shape[0])
        if n_rays == n_attn:
            return hits, distances

        if n_rays > n_attn:
            selected = self._select_downsampled_hits(hits, distances, n_attn)
            if selected is not None:
                return selected

            sample_idx = (
                torch.linspace(
                    0,
                    n_rays - 1,
                    steps=n_attn,
                    device=hits.device,
                )
                .round()
                .long()
            )
            return hits[sample_idx], distances[sample_idx]

        return hits, distances

    def _select_downsampled_hits(
        self,
        hits: torch.Tensor,
        distances: torch.Tensor,
        n_attn: int,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        rows = getattr(self.policy, "W", None)
        cols = getattr(self.policy, "L", None)
        if rows is None or cols is None:
            return None
        rows = int(rows)
        cols = int(cols)
        if rows <= 0 or cols <= 0 or rows * cols != int(hits.shape[0]):
            return None

        hits_grid = hits.reshape(rows, cols, 3)
        dist_grid = distances.reshape(rows, cols)
        if bool(getattr(self.policy, "cnn_downsample", False)):
            ds_hits = hits_grid[::2, ::2, :].reshape(-1, 3)
            ds_dist = dist_grid[::2, ::2].reshape(-1)
        else:
            ds_hits = hits_grid.reshape(-1, 3)
            ds_dist = dist_grid.reshape(-1)

        if int(ds_hits.shape[0]) != n_attn:
            return None
        return ds_hits, ds_dist


class AttentionNetworkDepthViserPlayViewer(
    _NetworkDepthViserMixin,
    AttentionViserPlayViewer,
):
    """Viser playback combining terrain attention and policy-depth panels."""


def _set_play_terrain_origin(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | slice | None,
    terrain_level: int | None = None,
    terrain_type: int | None = None,
) -> None:
    """Select a fixed terrain row/type for play resets."""
    terrain = env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
        return

    device = terrain.terrain_levels.device
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=device, dtype=torch.long)

    num_rows, num_cols = terrain.terrain_origins.shape[:2]
    num_envs = len(env_ids)

    if terrain_level is None:
        levels = torch.randint(0, num_rows, (num_envs,), device=device)
    else:
        if terrain_level < 0 or terrain_level >= num_rows:
            raise ValueError(
                f"terrain_level={terrain_level} is out of range [0, {num_rows - 1}]"
            )
        levels = torch.full((num_envs,), terrain_level, device=device, dtype=torch.long)

    if terrain_type is None:
        types = torch.randint(0, num_cols, (num_envs,), device=device)
    else:
        if terrain_type < 0 or terrain_type >= num_cols:
            raise ValueError(
                f"terrain_type={terrain_type} is out of range [0, {num_cols - 1}]"
            )
        types = torch.full((num_envs,), terrain_type, device=device, dtype=torch.long)

    terrain.terrain_levels[env_ids] = levels
    terrain.terrain_types[env_ids] = types
    terrain.env_origins[env_ids] = terrain.terrain_origins[levels, types]


def _configure_play_terrain_selection(env_cfg, cfg: "PlayConfig") -> None:
    if (
        cfg.terrain_level is None
        and cfg.terrain_type is None
        and cfg.terrain_name is None
    ):
        return

    if cfg.terrain_type is not None and cfg.terrain_name is not None:
        raise ValueError("Use either --terrain-type or --terrain-name, not both.")

    terrain_cfg = env_cfg.scene.terrain
    terrain_generator = None if terrain_cfg is None else terrain_cfg.terrain_generator
    if terrain_generator is None:
        raise ValueError("Terrain selection requires a generated terrain.")

    terrain_type = cfg.terrain_type
    terrain_names = tuple(terrain_generator.sub_terrains.keys())

    # Play config may use random terrain generation for visual variety. Fixed
    # terrain selection needs curriculum mode so rows represent difficulty again.
    terrain_generator.curriculum = True
    terrain_generator.num_rows = max(terrain_generator.num_rows, 10)

    if cfg.terrain_name is not None:
        if cfg.terrain_name not in terrain_names:
            options = ", ".join(terrain_names)
            raise ValueError(
                f"Unknown terrain_name={cfg.terrain_name!r}. Available: {options}"
            )
        terrain_generator.sub_terrains = {
            cfg.terrain_name: terrain_generator.sub_terrains[cfg.terrain_name]
        }
        terrain_generator.num_cols = 1
        terrain_names = (cfg.terrain_name,)
        terrain_type = 0
    else:
        # Older mjlab releases allocate curriculum columns from sub-terrain
        # proportions. Use equal proportions here so play exposes every terrain type
        # exactly once instead of dropping low-proportion types when num_cols is
        # small.
        terrain_generator.sub_terrains = {
            name: replace(sub_cfg, proportion=1.0)
            for name, sub_cfg in terrain_generator.sub_terrains.items()
        }
        terrain_generator.num_cols = len(terrain_names)

    if cfg.terrain_level is not None:
        num_rows = terrain_generator.num_rows
        if cfg.terrain_level < 0 or cfg.terrain_level >= num_rows:
            raise ValueError(
                f"terrain_level={cfg.terrain_level} is out of range [0, {num_rows - 1}]"
            )
    if terrain_type is not None:
        num_cols = terrain_generator.num_cols
        if terrain_type < 0 or terrain_type >= num_cols:
            raise ValueError(
                f"terrain_type={terrain_type} is out of range [0, {num_cols - 1}]"
            )

    env_cfg.events.pop("randomize_terrain", None)
    select_terrain_event = EventTermCfg(
        func=_set_play_terrain_origin,
        mode="reset",
        params={
            "terrain_level": cfg.terrain_level,
            "terrain_type": terrain_type,
        },
    )
    env_cfg.events = {
        "select_terrain": select_terrain_event,
        **env_cfg.events,
    }

    terrain_desc = (
        terrain_names[terrain_type] if terrain_type is not None else "random type"
    )
    level_desc = (
        str(cfg.terrain_level) if cfg.terrain_level is not None else "random level"
    )
    print(f"[INFO]: Play terrain selection: level={level_desc}, type={terrain_desc}")


def _configure_play_sensor_visualization(env_cfg, cfg: "PlayConfig") -> None:
    """Apply play-only sensor visualization overrides before scene creation."""
    # Inspect the configured sensor rather than importing another task package.
    # Rendered cameras (e.g. V1) need not expose a debug visualization toggle.
    sensors = getattr(env_cfg.scene, "sensors", ()) or ()
    for sensor_cfg in sensors:
        data_types = getattr(sensor_cfg, "data_types", ())
        if hasattr(sensor_cfg, "debug_vis") and (
            "depth" in data_types or "distance_to_image_plane" in data_types
        ):
            sensor_cfg.debug_vis = cfg.camera_frustum

    if not cfg.hide_volume_points:
        return

    for sensor_cfg in sensors:
        if getattr(sensor_cfg, "name", None) == cfg.volume_sensor_name:
            sensor_cfg.debug_vis = False
            print(
                f"[INFO]: Volume-points visualization disabled: {cfg.volume_sensor_name}"
            )
            return
    print(f"[WARN]: Volume-points sensor not found: {cfg.volume_sensor_name}")


def _validate_depth_sensor(env: ManagerBasedRlEnv, sensor_name: str) -> None:
    try:
        sensor = env.scene[sensor_name]
    except KeyError as exc:
        available = ", ".join(env.scene.sensors.keys())
        raise ValueError(
            f"Depth sensor {sensor_name!r} not found. Available sensors: {available}"
        ) from exc
    data_types = getattr(sensor.cfg, "data_types", ())
    if "depth" not in data_types and "distance_to_image_plane" not in data_types:
        raise ValueError(f"Sensor {sensor_name!r} does not provide depth data.")


@dataclass(frozen=True)
class PlayConfig:
    agent: Literal["zero", "random", "trained"] = "trained"
    checkpoint_file: str | None = None
    motion_file: str | None = None
    num_envs: int | None = None
    device: str | None = None
    video: bool = False
    video_length: int = 200
    video_height: int | None = None
    video_width: int | None = None
    camera: int | str | None = None
    viewer: Literal["auto", "native", "viser"] = "auto"
    no_terminations: bool = False
    """Disable all termination conditions (useful for viewing motions with dummy agents)."""
    terrain_level: int | None = None
    """Fixed generated-terrain difficulty row for play resets."""
    terrain_type: int | None = None
    """Fixed generated-terrain type column index for play resets."""
    terrain_name: str | None = None
    """Fixed generated-terrain name for play resets."""
    vis_attention: bool = False
    """Draw terrain-attention weights on Viser ray-hit points."""
    attention_sensor_name: str = "terrain_scan"
    """Ray-cast sensor used for terrain-attention visualization."""
    attention_radius: float = 0.018
    """Base sphere radius for terrain-attention visualization."""
    attention_top_k: int = 24
    """Number of strongest terrain-attention tokens to draw; use 0 to draw all."""
    attention_show_scan: bool = False
    """Keep the underlying ray-cast hit-point debug visualization visible."""
    hide_volume_points: bool = False
    """Hide the foot/terrain volume-points debug drawing during replay."""
    volume_sensor_name: str = "leg_volume_points"
    """Volume-points sensor whose debug drawing should be hidden."""
    show_depth: bool = False
    """Show the selected depth sensor as an overlay in the native viewer."""
    camera_frustum: bool = True
    """Draw head-camera raw (cyan) and policy-cropped (orange) frusta during play."""
    depth_sensor_name: str = "front_depth"
    """Camera sensor used by the native depth overlay."""
    depth_max: float = 3.0
    """Maximum metric depth represented by the overlay color scale."""
    depth_display_scale: int = 4
    """Nearest-neighbor scale for the native depth overlay."""
    network_depth_vis: bool = False
    """Show the newest exact network-depth input in the Viser GUI."""
    network_depth_group: str = "camera"
    """Observation group containing the policy depth input."""
    network_depth_term: str = "front_depth"
    """Observation term containing the policy depth input."""

    # Internal flag used by demo script.
    _demo_mode: tyro.conf.Suppress[bool] = False


def run_play(task_id: str, cfg: PlayConfig):
    configure_torch_backends()

    device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env_cfg = load_env_cfg(task_id, play=True)
    agent_cfg = load_rl_cfg(task_id)
    _configure_play_terrain_selection(env_cfg, cfg)
    _configure_play_sensor_visualization(env_cfg, cfg)
    if cfg.vis_attention and not cfg.attention_show_scan:
        for sensor_cfg in getattr(env_cfg.scene, "sensors", ()):
            if getattr(sensor_cfg, "name", None) == cfg.attention_sensor_name:
                sensor_cfg.debug_vis = False

    DUMMY_MODE = cfg.agent in {"zero", "random"}
    TRAINED_MODE = not DUMMY_MODE

    # Disable terminations if requested (useful for viewing motions).
    if cfg.no_terminations:
        env_cfg.terminations = {}
        print("[INFO]: Terminations disabled")

    log_dir: Path | None = None
    resume_path: Path | None = None
    if TRAINED_MODE:
        log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
        if cfg.checkpoint_file is not None:
            resume_path = Path(cfg.checkpoint_file)
            if not resume_path.exists():
                raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
            print(f"[INFO]: Loading checkpoint: {resume_path.name}")
        else:
            raise ValueError("Trained replay requires --checkpoint-file.")
        log_dir = resume_path.parent

    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = cfg.num_envs
    if cfg.video_height is not None:
        env_cfg.viewer.height = cfg.video_height
    if cfg.video_width is not None:
        env_cfg.viewer.width = cfg.video_width

    render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
    if cfg.video and DUMMY_MODE:
        print(
            "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
        )
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
    if cfg.show_depth:
        _validate_depth_sensor(env, cfg.depth_sensor_name)

    if TRAINED_MODE and cfg.video:
        print("[INFO] Recording videos during play")
        assert log_dir is not None  # log_dir is set in TRAINED_MODE block
        env = VideoRecorder(
            env,
            video_folder=log_dir / "videos" / "play",
            step_trigger=lambda step: step == 0,
            video_length=cfg.video_length,
            disable_logger=True,
        )

    debug_term_name = (
        "guidance_point_tracking"
        if "guidance_point_tracking" in env.unwrapped.reward_manager.active_terms
        else "foothold_placement"
    )
    _install_foothold_debug_visualizer(
        env.unwrapped,
        term_name=debug_term_name,
    )

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    if DUMMY_MODE:
        action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
        if cfg.agent == "zero":

            class PolicyZero:
                def __call__(self, obs) -> torch.Tensor:
                    del obs
                    return torch.zeros(action_shape, device=env.unwrapped.device)

            policy = PolicyZero()
        else:

            class PolicyRandom:
                def __call__(self, obs) -> torch.Tensor:
                    del obs
                    return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

            policy = PolicyRandom()
    else:
        runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
        runner = runner_cls(env, asdict(agent_cfg), device=device)
        runner.load(
            str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
        )
        policy = runner.get_inference_policy(device=device)

    # Handle "auto" viewer selection.
    if cfg.viewer == "auto":
        has_display = bool(
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        )
        resolved_viewer = "native" if has_display else "viser"
        del has_display
    else:
        resolved_viewer = cfg.viewer

    if cfg.network_depth_vis and resolved_viewer != "viser":
        raise ValueError("--network-depth-vis requires --viewer=viser.")

    if resolved_viewer == "native":
        key_callback = None
        if "twist" in env.unwrapped.command_manager.active_terms:
            keyboard_controller = NativeVelocityKeyboardController(env)
            key_callback = keyboard_controller.handle_key
            print(
                "[INFO]: Native velocity keyboard enabled: "
                "Up/Down adjusts lin_vel_x, Left/Right adjusts ang_vel_z."
            )
        if cfg.show_depth:
            print(
                "[INFO]: Native depth overlay enabled: "
                f"sensor={cfg.depth_sensor_name}, range=0-{cfg.depth_max:g} m "
                "(warm=near, cool=far)."
            )
            NativeDepthMujocoViewer(
                env,
                policy,
                sensor_name=cfg.depth_sensor_name,
                max_depth=cfg.depth_max,
                display_scale=cfg.depth_display_scale,
                key_callback=key_callback,
            ).run()
        else:
            NativeMujocoViewer(env, policy, key_callback=key_callback).run()
    elif resolved_viewer == "viser":
        if cfg.show_depth:
            print(
                "[INFO]: Viser exposes camera depth feeds in its Cameras controls; "
                "the native-only depth overlay flag is not needed."
            )
        if cfg.vis_attention and cfg.network_depth_vis:
            AttentionNetworkDepthViserPlayViewer(
                env,
                policy,
                sensor_name=cfg.attention_sensor_name,
                radius=cfg.attention_radius,
                top_k=cfg.attention_top_k,
                network_depth_group=cfg.network_depth_group,
                network_depth_term=cfg.network_depth_term,
            ).run()
        elif cfg.vis_attention:
            AttentionViserPlayViewer(
                env,
                policy,
                sensor_name=cfg.attention_sensor_name,
                radius=cfg.attention_radius,
                top_k=cfg.attention_top_k,
            ).run()
        elif cfg.network_depth_vis:
            NetworkDepthViserPlayViewer(
                env,
                policy,
                network_depth_group=cfg.network_depth_group,
                network_depth_term=cfg.network_depth_term,
            ).run()
        else:
            ViserPlayViewer(env, policy).run()
    else:
        raise RuntimeError(f"Unsupported viewer backend: {resolved_viewer}")

    env.close()


def main():
    import src.tasks  # noqa: F401

    args = tyro.cli(PlayConfig, config=mjlab.TYRO_FLAGS)
    run_play("Unitree-G1-CReF-Play", args)


if __name__ == "__main__":
    main()
