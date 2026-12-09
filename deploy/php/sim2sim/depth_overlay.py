"""Display the exact delayed PHP policy input in the native MuJoCo viewer."""

import mujoco
import numpy as np

from src.sensors import cref_depth


class DepthOverlay:
    def __init__(self, viewer):
        self.viewer = viewer

    def update(self, depth):
        depth = np.asarray(depth)
        if (
            depth.shape not in ((1, 1, 58, 87), (1, *cref_depth.SHAPE))
            or not np.isfinite(depth).all()
        ):
            raise ValueError(f"Invalid PHP student depth {depth.shape}")
        viewport = self.viewer.viewport
        if viewport is None or viewport.width <= 0 or viewport.height <= 0:
            return
        offset = 0.5 if depth.shape[1] == 1 else 0.0
        gray = np.rint(np.clip(depth[0, -1] + offset, 0, 1) * 255).astype(np.uint8)
        h, w = gray.shape
        margin = min(12, (viewport.width - 1) // 2, (viewport.height - 1) // 2)
        scale = min(
            4,
            (viewport.width - 2 * margin) / w,
            (viewport.height - 2 * margin) / h,
        )
        width, height = max(1, int(w * scale)), max(1, int(h * scale))
        # Nearest-neighbour enlargement preserves the actual input pixels.
        x = np.minimum(np.arange(width) * w // width, w - 1)
        y = np.minimum(np.arange(height) * h // height, h - 1)
        image = np.repeat(gray[y[:, None], x][..., None], 3, axis=-1)
        target = mujoco.MjrRect(
            viewport.left + viewport.width - width - margin,
            viewport.bottom + viewport.height - height - margin,
            width, height,
        )
        self.viewer.set_images((target, image))
