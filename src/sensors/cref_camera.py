"""Batched optical-Z ray camera for the CReF policy input."""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
import warp as wp
from mjlab.sensor import PinholeCameraPatternCfg, RayCastSensor, RayCastSensorCfg
from mjlab.utils.buffers import CircularBuffer
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
)

from src.sensors import cref_depth as depth


@dataclass
class CReFPixelPattern(PinholeCameraPatternCfg):
    width: int = depth.RAW_HW[1]
    height: int = depth.RAW_HW[0]
    fovy: float = depth.FOV_Y

    def generate_rays(self, mj_model, device):
        if (self.height, self.width, self.fovy) != (*depth.RAW_HW, depth.FOV_Y):
            raise ValueError(f"{depth.PROFILE} requires fixed camera intrinsics")
        gl = torch.as_tensor(depth.camera_rays(), dtype=torch.float32, device=device)
        flu = torch.stack((-gl[:, 2], -gl[:, 0], gl[:, 1]), dim=1)
        return torch.zeros_like(flu), flu


@dataclass(kw_only=True)
class CReFCameraCfg(RayCastSensorCfg):
    pos: tuple[float, float, float]
    mount_quat: tuple[float, float, float, float]
    randomize_mount: bool = True
    pattern: CReFPixelPattern = field(default_factory=CReFPixelPattern)
    exclude_parent_body: bool = False
    include_geom_groups: tuple[int, ...] = depth.GEOM_GROUPS
    # Keep oblique hits up to the far optical plane.
    max_distance: float = (
        depth.MAX_METRES / float(-depth.camera_rays()[:, 2].max()) + 1e-4
    )

    def build(self):
        return CReFCamera(self)


class CReFCamera(RayCastSensor):
    cfg: CReFCameraCfg

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        self.nominal_pos = torch.tensor(self.cfg.pos, device=device)
        self.nominal_quat = F.normalize(
            torch.tensor(self.cfg.mount_quat, device=device), dim=0
        )
        self.mount_pos = self.nominal_pos.repeat(data.nworld, 1)
        self.mount_quat = self.nominal_quat.repeat(data.nworld, 1)
        self.kernel = torch.as_tensor(depth.gaussian_kernel(), device=device)[
            None, None
        ]
        self.history = CircularBuffer(depth.BUFFER_LENGTH, data.nworld, device)
        self.delay = torch.empty(data.nworld, dtype=torch.long, device=device)
        self.reset()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.history.reset(ids)
        self.delay[ids] = torch.randint_like(self.delay[ids], depth.MAX_DELAY + 1)
        if self.cfg.randomize_mount:
            delta = torch.empty_like(self.mount_pos[ids]).uniform_(-0.01, 0.01)
            nominal = self.nominal_quat.expand(len(delta), -1)
            self.mount_pos[ids] = self.nominal_pos + quat_apply(nominal, delta)
            angles = (
                torch.empty_like(delta).uniform_(-1, 1)
                * delta.new_tensor((2, 10, 2)).deg2rad()
            )
            self.mount_quat[ids] = quat_mul(
                nominal, quat_from_euler_xyz(*angles.unbind(-1))
            )

    def prepare_rays(self):
        body_pos = self._data.xpos[:, self._frame_body_id]
        body_quat = self._data.xquat[:, self._frame_body_id]
        origin = body_pos + quat_apply(body_quat, self.mount_pos)
        rotation = matrix_from_quat(quat_mul(body_quat, self.mount_quat))
        rays = self._local_directions @ rotation.transpose(1, 2)
        origins = origin[:, None].expand_as(rays)
        wp.to_torch(self._ray_pnt).view_as(rays).copy_(origins)
        wp.to_torch(self._ray_vec).view_as(rays).copy_(rays)
        self._cached_frame_pos, self._cached_frame_mat = origin, rotation
        self._cached_world_origins, self._cached_world_rays = origins, rays

    def postprocess_rays(self):
        super().postprocess_rays()
        self.history.append(
            encode_ray_depth(self._distances, self._local_directions[:, 0], self.kernel)
        )


def encode_ray_depth(ranges, forward, kernel):
    # The forward component of a unit ray projects range onto the image normal.
    z = ranges * forward
    z = torch.where(torch.isfinite(z) & (z >= 0), z, depth.MAX_METRES)
    image = z.clamp_max(depth.MAX_METRES).view(-1, 1, *depth.RAW_HW)
    top, bottom, left, right = depth.CROP_TBLR
    crop = image[:, :, top : depth.RAW_HW[0] - bottom, left : depth.RAW_HW[1] - right]
    blurred = F.conv2d(F.pad(crop, (1, 1, 1, 1), mode="reflect"), kernel)
    return (
        (blurred[:, 0].clamp(0, depth.MAX_METRES) / depth.MAX_METRES * 255)
        .round()
        .byte()
    )


def cref_depth_history(env, sensor_name):
    camera = env.scene[sensor_name]
    if camera.history.is_initialized:
        frames = torch.stack(
            [camera.history[camera.delay + age] for age in depth.FRAME_AGES], dim=1
        )
    else:
        # The observation manager probes shapes before the first sim.sense().
        frames = torch.full(
            (env.num_envs, *depth.SHAPE), 255, dtype=torch.uint8, device=env.device
        )
    return frames
