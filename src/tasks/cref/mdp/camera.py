"""P-BFM eight-frame depth history, ordered oldest to newest."""

from __future__ import annotations

import torch
from mjlab.managers import ManagerTermBase

from src.tasks.cref.sensors.head_camera import HeadCamera


class delayed_head_depth(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        self.sensor_name = cfg.params["sensor_name"]
        self.delay_range = cfg.params.get("delayed_frame_ranges", (0, 1))
        count = cfg.params.get("frame_history_length", 8)
        stride = cfg.params.get("history_skip_frames", 5)
        if count < 1 or stride < 1:
            raise ValueError("Camera history count and stride must be positive.")
        low, high = self.delay_range
        if low < 0 or high < low or int(low) != low or int(high) != high:
            raise ValueError("Camera delays must be nonnegative integer bounds.")
        self.ages = tuple(range((count - 1) * stride, -1, -stride))
        sensor = env.scene[self.sensor_name]
        if self.ages[0] + high >= sensor.cfg.history_length:
            raise ValueError("Camera history and delay exceed the sensor buffer.")
        self.delay = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.reset()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        low, high = self.delay_range
        self.delay[ids] = torch.randint(
            low, high + 1, self.delay[ids].shape, device=self.delay.device
        )

    def __call__(self, env, sensor_name: str, delayed_frame_ranges=(0, 1),
                 frame_history_length=8, history_skip_frames=5):
        del sensor_name, delayed_frame_ranges, frame_history_length, history_skip_frames
        sensor = env.scene[self.sensor_name]
        assert isinstance(sensor, HeadCamera)
        _ = sensor.data
        history = sensor.history
        assert history is not None
        # Gather only eight frames, without materializing the full 37-frame ring.
        return torch.stack([history[self.delay + age] for age in self.ages], dim=1).squeeze(-1)
