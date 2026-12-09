"""Regressions for PHP/PIE training and native policy depth alignment."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
from mjlab.utils.buffers import CircularBuffer

from src.sensors import cref_depth as depth
from src.sensors.cref_camera import (
    CReFPixelPattern,
    encode_ray_depth,
    cref_depth_history,
)


class CReFDepthTest(unittest.TestCase):
    def test_optical_projection_crop_and_quantization(self):
        # Each quadrant is a fronto-parallel surface at a different optical Z.
        # Include misses, true zero and a far discontinuity in the kept region.
        z = np.full(depth.RAW_HW, 2.0, np.float32)
        z[:18] = 1.0
        z[18:, 16:32] = 0.0
        z[18:, 32:48] = 0.5
        z[20:24, 18:26] = -1.0
        z[30:34, 19:24] = np.nan
        z[22:28, 36:40] = 100.0
        frame = depth.encode_optical_z(z)
        self.assertEqual(frame.shape, (18, 32))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual((frame[0, 0], frame[-1, -1]), (0, 51))
        self.assertEqual((frame[3, 5], frame[14, 5], frame[6, 21]), (255, 255, 255))
        self.assertEqual(frame[0, 15], 14)  # Gaussian mixing at the internal edge.
        _, rays = CReFPixelPattern().generate_rays(None, "cpu")
        forward = rays[:, 0]
        ranges = torch.from_numpy(z).reshape(1, -1) / forward
        kernel = torch.from_numpy(depth.gaussian_kernel())[None, None]
        np.testing.assert_array_equal(
            encode_ray_depth(ranges, forward, kernel)[0], frame
        )

    def test_history_stride_delay_and_per_environment_reset(self):
        ring = CircularBuffer(depth.BUFFER_LENGTH, 2, "cpu")
        camera = SimpleNamespace(history=ring, delay=torch.tensor([0, 1]))
        env = SimpleNamespace(scene={"cam": camera}, num_envs=2, device="cpu")
        native = [depth.CReFDepthHistory(lag=str(i)) for i in (0, 1)]
        for step in range(82):
            if step == 41:
                ring.reset([1])
                native[1].reset()
            ring.append(torch.full((2, 18, 32), step, dtype=torch.uint8))
            obs = cref_depth_history(env, "cam")
            for i, history in enumerate(native):
                raw = np.full(depth.RAW_HW, step * depth.MAX_METRES / 255.0, np.float32)
                actual = history.push(raw)
                np.testing.assert_array_equal(
                    actual[0], obs[i].numpy().astype(np.float32) / 255
                )
            if step == 41:
                self.assertEqual(
                    obs[0, :, 0, 0].tolist(), [6, 11, 16, 21, 26, 31, 36, 41]
                )
                self.assertEqual(obs[1, :, 0, 0].tolist(), [41] * 8)
        self.assertEqual(obs[1, :, 0, 0].tolist(), [45, 50, 55, 60, 65, 70, 75, 80])


if __name__ == "__main__":
    unittest.main()
