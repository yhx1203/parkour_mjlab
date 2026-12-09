"""P-BFM G1 optical_z_maxcrop18_reset_v2 depth on the local MJLab backend.

See SOURCE.md for the camera geometry and processing provenance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco_warp as mjwarp
import torch
import torch.nn.functional as F
import warp as wp

from mjlab.sensor import (
    ObjRef,
    PinholeCameraPatternCfg,
    RayCastSensor,
    RayCastSensorCfg,
)
from mjlab.sensor.raycast_sensor import RayCastData
from mjlab.utils.buffers import CircularBuffer
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply, quat_mul, quat_from_euler_xyz


@dataclass
class HeadCameraPatternCfg(PinholeCameraPatternCfg):
    """Pixel-centre rays with the source's independently specified apertures."""

    width: int = 64
    height: int = 36
    fovy: float = 58.29
    focal_length: float = 1.0
    horizontal_aperture: float = 2 * math.tan(math.radians(89.51) / 2)
    vertical_aperture: float = 2 * math.tan(math.radians(58.29) / 2)
    horizontal_aperture_offset: float = 0.0
    vertical_aperture_offset: float = 0.0

    def intrinsic_matrix(self, device: str) -> torch.Tensor:
        fx = self.width * self.focal_length / self.horizontal_aperture
        fy = self.height * self.focal_length / self.vertical_aperture
        cx = self.width / 2 + self.horizontal_aperture_offset * fx
        cy = self.height / 2 + self.vertical_aperture_offset * fy
        return torch.tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device
        )

    def generate_rays(self, mj_model, device: str):
        del mj_model
        intrinsic = self.intrinsic_matrix(device)
        x, y = torch.meshgrid(
            torch.arange(self.width, device=device, dtype=torch.float32),
            torch.arange(self.height, device=device, dtype=torch.float32),
            indexing="xy",
        )
        pixels = torch.stack(
            (x.flatten() + 0.5, y.flatten() + 0.5, torch.ones_like(x).flatten())
        )
        image_rays = torch.linalg.inv(intrinsic) @ pixels
        # Image x-right/y-down/z-forward -> camera x-forward/y-left/z-up.
        directions = image_rays[[2, 0, 1]].T * image_rays.new_tensor([1.0, -1.0, -1.0])
        directions = F.normalize(directions, dim=-1)
        return torch.zeros_like(directions), directions


@dataclass(kw_only=True)
class HeadCameraCfg(RayCastSensorCfg):
    frame: ObjRef = field(
        default_factory=lambda: ObjRef(type="body", name="torso_link", entity="robot")
    )
    pattern: HeadCameraPatternCfg = field(default_factory=HeadCameraPatternCfg)
    offset_pos: tuple[float, float, float] = (
        0.0487988662332928,
        0.01,
        0.4378029937970051,
    )
    offset_rot: tuple[float, float, float, float] = (
        0.9135367613482678,
        0.004363309284746571,
        0.4067366430758002,
        0.0,
    )
    ray_alignment: str = "base"
    min_distance: float = 0.0
    # Ray range is derived from optical depth in __post_init__.
    max_distance: float = 2.5
    include_geom_groups: tuple[int, ...] = (0, 2, 5)
    exclude_parent_body: bool = False
    update_period: float = 0.0
    depth_clipping_behavior: str = "max"
    data_types: tuple[str, ...] = ("distance_to_image_plane",)
    crop_region: tuple[int, int, int, int] = (18, 0, 16, 16)
    blur_kernel_size: int = 3
    blur_sigma: float = 1.0
    depth_range: tuple[float, float] = (0.0, 2.5)
    output_range: tuple[float, float] = (0.0, 1.0)
    history_length: int = 37
    position_error: float = 0.01
    angle_error_rpy: tuple[float, float, float] = tuple(
        math.radians(v) for v in (2.0, 10.0, 2.0)
    )

    def __post_init__(self):
        # A 2.5 m optical-Z hit can be farther away along an oblique ray.
        _, rays = self.pattern.generate_rays(None, "cpu")
        self.max_distance = self.depth_range[1] / float(rays[:, 0].min()) + 1e-4
        if self.depth_range != (0.0, 2.5) or self.output_range != (0.0, 1.0):
            raise ValueError("P-BFM G1 depth requires 0..2.5 m mapped to 0..1.")
        if self.min_distance != 0.0:
            raise ValueError("P-BFM G1 depth retains near hits (min_distance=0).")
        if self.position_error < 0 or any(v < 0 for v in self.angle_error_rpy):
            raise ValueError("Camera installation error bounds must be nonnegative.")

    def build(self) -> HeadCamera:
        return HeadCamera(self)


def process_head_depth(depth: torch.Tensor, cfg: HeadCameraCfg) -> torch.Tensor:
    """Sanitize/clamp, crop, Gaussian blur, normalize, round to uint8. BHWC."""
    low, high = cfg.depth_range
    depth = torch.where(torch.isfinite(depth) & (depth >= 0), depth, high)
    depth = depth.clamp(low, high)
    top, bottom, left, right = cfg.crop_region
    depth = depth[:, top : depth.shape[1] - bottom, left : depth.shape[2] - right, :]
    radius = cfg.blur_kernel_size // 2
    coords = torch.arange(-radius, radius + 1, device=depth.device, dtype=depth.dtype)
    kernel = torch.exp(-0.5 * (coords / cfg.blur_sigma).square())
    kernel = kernel / kernel.sum()
    kernel = torch.outer(kernel, kernel)[None, None]
    depth = F.conv2d(
        F.pad(depth.permute(0, 3, 1, 2), (radius,) * 4, mode="reflect"), kernel
    )
    low, high = cfg.depth_range
    depth = (depth.clamp(low, high) - low) / (high - low)
    depth = depth * (cfg.output_range[1] - cfg.output_range[0]) + cfg.output_range[0]
    return depth.mul(255.0).round().to(torch.uint8).permute(0, 2, 3, 1)


@dataclass
class HeadCameraData(RayCastData):
    depth: torch.Tensor
    """Raw distance-to-image-plane in metres, BHWC (also used by play viewer)."""


class HeadCamera(RayCastSensor):
    cfg: HeadCameraCfg

    def __init__(self, cfg: HeadCameraCfg):
        super().__init__(cfg)
        if cfg.update_period != 0.0 or cfg.depth_clipping_behavior != "max":
            raise ValueError(
                "This source camera adapter requires update_period=0 and max clipping."
            )
        if cfg.frame.type != "body" or cfg.data_types != ("distance_to_image_plane",):
            raise ValueError(
                "Head camera requires a body attachment and image-plane depth."
            )
        if not 0 <= cfg.min_distance < cfg.max_distance or cfg.history_length < 2:
            raise ValueError("Invalid camera distance range or history length.")
        self.history: CircularBuffer | None = None
        self._depth: torch.Tensor | None = None
        self._fresh = False

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        self._offset_pos = torch.tensor(self.cfg.offset_pos, device=device)
        self._offset_quat = torch.tensor(self.cfg.offset_rot, device=device)
        self.history = CircularBuffer(self.cfg.history_length, data.nworld, device)
        self._position_delta = torch.zeros(data.nworld, 3, device=device)
        self._rotation_delta = torch.zeros(data.nworld, 4, device=device)
        self.randomize_installation()
        self._fresh = False

    def randomize_installation(self, env_ids=None) -> None:
        """Sample each episode's errors in the nominal camera_link (FLU) frame."""
        ids = slice(None) if env_ids is None else env_ids
        positions = self._position_delta[ids]
        self._position_delta[ids] = torch.empty_like(positions).uniform_(
            -self.cfg.position_error, self.cfg.position_error
        )
        bounds = positions.new_tensor(self.cfg.angle_error_rpy)
        angles = torch.empty_like(positions).uniform_(-1.0, 1.0) * bounds
        self._rotation_delta[ids] = quat_from_euler_xyz(*angles.unbind(-1))

    def debug_vis(self, visualizer) -> None:
        """Draw raw and cropped frusta using the actual ray-camera world pose."""
        if (not self.cfg.debug_vis or self._cached_frame_pos is None
                or self._cached_frame_mat is None):
            return
        positions = self._cached_frame_pos
        indices = list(visualizer.get_env_indices(positions.shape[0]))
        if not indices:
            return
        pattern = self.cfg.pattern
        intrinsic = pattern.intrinsic_matrix(str(positions.device))
        top, bottom, left, right = self.cfg.crop_region
        regions = (
            ("raw", (0, pattern.width, 0, pattern.height), (0.1, 0.7, 1.0, 0.7)),
            ("policy", (left, pattern.width - right, top, pattern.height - bottom),
             (1.0, 0.65, 0.1, 0.9)),
        )
        # Short display extent avoids covering the scene; this is not the range limit.
        extent = min(0.2, self.cfg.max_distance)
        origins = positions[indices].detach().cpu().numpy()
        rotations = self._cached_frame_mat[indices].detach().cpu().numpy()
        for region, (x0, x1, y0, y1), color in regions:
            pixels = intrinsic.new_tensor(((x0, y0, 1), (x1, y0, 1),
                                           (x1, y1, 1), (x0, y1, 1)))
            image_rays = pixels @ torch.linalg.inv(intrinsic).T
            corners = image_rays[:, [2, 0, 1]] * image_rays.new_tensor([1, -1, -1])
            corners = (corners * extent).detach().cpu().numpy()
            for env_index, origin, rotation in zip(indices, origins, rotations):
                world = corners @ rotation.T + origin
                for i in range(4):
                    label = f"{self.cfg.name}_{region}_{env_index}_{i}"
                    visualizer.add_cylinder(
                        start=origin, end=world[i], radius=0.0015,
                        color=color, label=label + "_ray",
                    )
                    visualizer.add_cylinder(
                        start=world[i], end=world[(i + 1) % 4], radius=0.0015,
                        color=color, label=label + "_edge",
                    )

    def prepare_rays(self) -> None:
        # Match GroupedRayCasterCamera._compute_camera_world_poses: full torso
        # rotation applies to both the translation and the camera orientation.
        assert self._data is not None and self._local_directions is not None
        body_pos = self._data.xpos[:, self._frame_body_id]
        body_quat = self._data.xquat[:, self._frame_body_id]
        camera_pos = body_pos + quat_apply(
            body_quat, self._offset_pos.expand_as(body_pos)
        )
        camera_quat = quat_mul(body_quat, self._offset_quat.expand_as(body_quat))
        camera_pos = camera_pos + quat_apply(camera_quat, self._position_delta)
        camera_quat = quat_mul(camera_quat, self._rotation_delta)
        directions = quat_apply(
            camera_quat[:, None, :].expand(-1, self.num_rays, -1).reshape(-1, 4),
            self._local_directions[None]
            .expand(body_pos.shape[0], -1, -1)
            .reshape(-1, 3),
        ).reshape(body_pos.shape[0], self.num_rays, 3)
        self._camera_quat = camera_quat
        origins = camera_pos[:, None, :].expand_as(directions)
        wp.to_torch(self._ray_pnt).reshape_as(origins).copy_(origins)
        wp.to_torch(self._ray_vec).reshape_as(directions).copy_(directions)
        self._cached_world_origins = origins
        self._cached_world_rays = directions
        self._cached_frame_pos = camera_pos
        self._cached_frame_mat = matrix_from_quat(camera_quat)

    def postprocess_rays(self) -> None:
        super().postprocess_rays()
        # Local forward component equals the optical unit-ray Z, including when
        # installation jitter rotates the entire camera in world coordinates.
        depth = self._distances * self._local_directions[None, :, 0]
        high = self.cfg.depth_range[1]
        valid = torch.isfinite(self._distances) & (self._distances >= 0)
        depth = torch.where(valid, depth, high)
        self._depth = depth.clamp(0.0, high).reshape(
            -1, self.cfg.pattern.height, self.cfg.pattern.width, 1
        )
        assert self.history is not None
        self.history.append(process_head_depth(self._depth, self.cfg))
        self._fresh = True
        self._invalidate_cache()

    def _compute_data(self) -> HeadCameraData:
        if not self._fresh:
            if self._ctx is None:
                raise RuntimeError(
                    "Head camera must be attached to a SensorContext before reading."
                )
            self.prepare_rays()
            with wp.ScopedDevice(self._wp_device):
                mjwarp.refit_bvh(
                    self._model.struct, self._data.struct, self._ctx.render_context
                )
                self.raycast_kernel(self._ctx.render_context)
            self.postprocess_rays()
        ray = super()._compute_data()
        return HeadCameraData(**vars(ray), depth=self._depth)

    def reset(self, env_ids=None) -> None:
        super().reset(env_ids)
        if self.history is not None:
            # CircularBuffer accepts a tensor or None, including subset resets.
            if isinstance(env_ids, slice):
                env_ids = torch.arange(self.history.batch_size, device=self._device)[
                    env_ids
                ]
            self.history.reset(batch_ids=env_ids)
            self.randomize_installation(env_ids)
        self._fresh = False

    def update(self, dt: float) -> None:
        super().update(dt)
        self._fresh = False
