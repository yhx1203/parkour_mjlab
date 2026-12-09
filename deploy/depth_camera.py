"""Native MuJoCo optical-Z acquisition for depth-conditioned policies."""

import mujoco
import numpy as np

from src.sensors import cref_depth


def add_cref_camera(body, name, pos, mount_quat):
    """Attach a MuJoCo camera at the training mount using both pixel focal lengths."""
    # MuJoCo camera (+X right, +Y up, -Z forward) in the forward-left-up mount.
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, np.asarray(mount_quat), np.array((0.5, 0.5, -0.5, -0.5)))
    quat /= np.linalg.norm(quat)
    height, width = cref_depth.RAW_HW
    return body.add_camera(
        name=name,
        pos=pos,
        quat=quat,
        resolution=(width, height),
        sensor_size=(width, height),
        focal_pixel=(
            width / (2 * np.tan(np.deg2rad(cref_depth.FOV_X) / 2)),
            height / (2 * np.tan(np.deg2rad(cref_depth.FOV_Y) / 2)),
        ),
    )


class OpticalDepthCamera:
    def __init__(
        self,
        model,
        camera_id,
        backend="ray",
        *,
        raw_hw=cref_depth.RAW_HW,
        fovx=cref_depth.FOV_X,
        groups=cref_depth.GEOM_GROUPS,
        far=cref_depth.MAX_METRES,
    ):
        self.model = model
        self.camera_id = camera_id
        self.raw_hw = raw_hw
        self.far = far
        self.groups = np.zeros(6, dtype=np.uint8)
        self.groups[list(groups)] = 1
        self.renderer = None
        if backend == "renderer":
            self.renderer = mujoco.Renderer(model, height=raw_hw[0], width=raw_hw[1])
            self.renderer.enable_depth_rendering()
            self.option = mujoco.MjvOption()
            self.option.geomgroup[:] = self.groups
        elif backend == "ray":
            self.directions = cref_depth.camera_rays(
                raw_hw, model.cam_fovy[camera_id], fovx
            )
            self.distance = np.empty(len(self.directions))
            self.geom_ids = np.empty(len(self.directions), dtype=np.int32)
        else:
            raise ValueError(f"Unknown depth backend {backend}")

    def capture(self, data):
        if self.renderer is not None:
            self.renderer.update_scene(
                data, camera=self.camera_id, scene_option=self.option
            )
            return self.renderer.render().astype(np.float32, copy=True)
        rotation = data.cam_xmat[self.camera_id].reshape(3, 3)
        vectors = np.ascontiguousarray(self.directions @ rotation.T)
        # mj_multiRay's cutoff culls by geom origin, including the infinite floor.
        # Apply the optical far plane after ray intersection.
        mujoco.mj_multiRay(
            self.model,
            data,
            data.cam_xpos[self.camera_id],
            vectors.ravel(),
            self.groups,
            True,
            -1,
            self.geom_ids,
            self.distance,
            None,
            len(self.distance),
            mujoco.mjMAXVAL,
        )
        z = np.where(
            self.distance >= 0, self.distance * -self.directions[:, 2], self.far
        )
        return z.reshape(self.raw_hw).astype(np.float32)

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
