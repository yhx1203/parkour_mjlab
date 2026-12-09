"""CReF depth geometry and ONNX input encoding shared by PHP and PIE."""

from __future__ import annotations

import math
from collections import deque

import numpy as np


PROFILE = "optical_z_maxcrop18_reset_v2"
RAW_HW = (36, 64)
FOV_X = 89.51
FOV_Y = 58.29
CROP_TBLR = (18, 0, 16, 16)
MAX_METRES = 2.5
FRAME_AGES = tuple(range(35, -1, -5))
MAX_DELAY = 1
BUFFER_LENGTH = FRAME_AGES[0] + MAX_DELAY + 1
SHAPE = (
    len(FRAME_AGES),
    RAW_HW[0] - sum(CROP_TBLR[:2]),
    RAW_HW[1] - sum(CROP_TBLR[2:]),
)
GEOM_GROUPS = (0, 2, 5)

# Nominal mounts in body coordinates. Mount axes are forward, left, up.
G1_POS = (0.0487988662332928, 0.01, 0.4378029937970051)
G1_QUAT = (0.9135367613482678, 0.004363309284746571, 0.4067366430758002, 0.0)
GO2_POS = (0.345, 0.0, 0.07)
GO2_QUAT = (math.cos(math.radians(10)), 0.0, math.sin(math.radians(10)), 0.0)


def camera_rays(raw_hw=RAW_HW, fovy=FOV_Y, fovx=FOV_X):
    """Unit rays through pixel centres in MuJoCo camera coordinates (+X right, -Z forward)."""
    height, width = raw_hw
    fy = 0.5 * height / math.tan(math.radians(fovy) / 2)
    fx = fy if fovx is None else 0.5 * width / math.tan(math.radians(fovx) / 2)
    x, y = np.meshgrid(
        (np.arange(width) + 0.5 - width / 2) / fx,
        (height / 2 - np.arange(height) - 0.5) / fy,
    )
    rays = np.stack((x, y, -np.ones_like(x)), axis=-1).reshape(-1, 3)
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def gaussian_kernel():
    weights = np.exp(-0.5 * np.square(np.arange(-1, 2, dtype=np.float32)))
    weights /= weights.sum()
    return np.outer(weights, weights)


def encode_optical_z(optical_z: np.ndarray) -> np.ndarray:
    """One metric optical-Z frame to uint8, in the order used by CReF training."""
    z = np.asarray(optical_z, dtype=np.float32)
    if z.shape != RAW_HW:
        raise ValueError(f"Expected optical depth {RAW_HW}, got {z.shape}")
    z = np.where(np.isfinite(z) & (z >= 0), np.minimum(z, MAX_METRES), MAX_METRES)
    top, bottom, left, right = CROP_TBLR
    crop = z[top : RAW_HW[0] - bottom, left : RAW_HW[1] - right]
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(crop, 1, mode="reflect"), (3, 3)
    )
    blurred = (windows * gaussian_kernel()).sum(axis=(-1, -2))
    return np.rint(blurred.clip(0, MAX_METRES) / MAX_METRES * 255).astype(np.uint8)


class CReFDepthHistory:
    """One byte frame per control step, sampled as normalized ONNX channels."""

    def __init__(self, lag="random", seed=None):
        if lag not in ("random", "0", "1"):
            raise ValueError("CReF depth lag must be random, 0 or 1")
        self.lag = lag
        self.rng = np.random.default_rng(seed)
        self.frames = deque(maxlen=BUFFER_LENGTH)
        self.reset()

    def reset(self):
        self.frames.clear()
        self.delay = (
            int(self.rng.integers(MAX_DELAY + 1))
            if self.lag == "random"
            else int(self.lag)
        )

    def push(self, optical_z):
        self.frames.append(encode_optical_z(optical_z))
        # Clamp to the episode's first frame until each requested age exists.
        frames = [
            self.frames[max(0, len(self.frames) - 1 - self.delay - age)]
            for age in FRAME_AGES
        ]
        return np.stack(frames)[None].astype(np.float32) / 255.0


def metadata():
    return {
        "profile": PROFILE,
        "raw_hw": list(RAW_HW),
        "crop_tblr": list(CROP_TBLR),
        "range_m": [0.0, MAX_METRES],
        "input_measurement": "optical_axis_metres",
        "gaussian_blur": {"kernel_size": 3, "sigma": 1.0, "padding": "reflect"},
        "encoding": "uint8 history / 255, float32 ONNX input",
        "frame_ages": list(FRAME_AGES),
        "episode_delay_frames": [0, MAX_DELAY],
    }
