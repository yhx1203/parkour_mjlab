"""Runtime constants and observation preprocessing for PIE sim-to-sim."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np


CONTROL_DT = 0.02
PHYSICS_DT = 0.005
PHYSICS_STEPS_PER_CONTROL = 4

ACTUATED_JOINT_NAMES = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
)
NUM_ACTIONS = len(ACTUATED_JOINT_NAMES)

DEFAULT_JOINT_POS = np.asarray(
    (
        -0.1,
        0.9,
        -1.8,
        0.1,
        0.9,
        -1.8,
        -0.1,
        0.9,
        -1.8,
        0.1,
        0.9,
        -1.8,
    ),
    dtype=np.float32,
)
ACTION_SCALE = np.full(NUM_ACTIONS, 0.25, dtype=np.float32)

JOINT_STIFFNESS = np.asarray(
    tuple(value for _ in range(4) for value in (20.0, 20.0, 40.0)),
    dtype=np.float64,
)
JOINT_DAMPING = np.asarray(
    tuple(value for _ in range(4) for value in (1.0, 1.0, 2.0)),
    dtype=np.float64,
)
JOINT_EFFORT_LIMIT = np.asarray(
    tuple(value for _ in range(4) for value in (23.5, 23.5, 45.0)),
    dtype=np.float64,
)
JOINT_ARMATURE = np.asarray(
    tuple(value for _ in range(4) for value in (0.01, 0.01, 0.02)),
    dtype=np.float64,
)

OBSERVATION_NAMES = (
    "base_ang_vel",
    "projected_gravity",
    "command",
    "joint_pos",
    "joint_vel",
    "actions",
)
OBSERVATION_TERM_DIMS = (3, 3, 3, NUM_ACTIONS, NUM_ACTIONS, NUM_ACTIONS)
OBS_DIM = sum(OBSERVATION_TERM_DIMS)
PROPRIO_HISTORY_LENGTH = 10
PROPRIO_HISTORY_DIM = OBS_DIM * PROPRIO_HISTORY_LENGTH


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


for _constant_array in (
    DEFAULT_JOINT_POS,
    ACTION_SCALE,
    JOINT_STIFFNESS,
    JOINT_DAMPING,
    JOINT_EFFORT_LIMIT,
    JOINT_ARMATURE,
):
    _readonly(_constant_array)


def quaternion_wxyz_to_rotation(quaternion_wxyz: Sequence[float]) -> np.ndarray:
    """Return the body-to-world rotation for a normalized wxyz quaternion."""
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError(f"Invalid quaternion: {quaternion}.")
    norm = float(np.linalg.vector_norm(quaternion))
    if norm <= 1.0e-12:
        raise ValueError("Quaternion norm is zero.")
    w, x, y, z = quaternion / norm
    return np.asarray(
        (
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ),
            (
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ),
            (
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ),
        dtype=np.float64,
    )


def projected_gravity(quaternion_wxyz: Sequence[float]) -> np.ndarray:
    """Project world gravity direction into the Go2 base frame."""
    rotation = quaternion_wxyz_to_rotation(quaternion_wxyz)
    return np.asarray(rotation.T @ np.asarray((0.0, 0.0, -1.0)), dtype=np.float32)


def build_proprioception(
    base_ang_vel: Sequence[float],
    quaternion_wxyz: Sequence[float],
    command: Sequence[float],
    joint_pos: Sequence[float],
    joint_vel: Sequence[float],
    last_action: Sequence[float],
) -> np.ndarray:
    """Build the exact clean 45-D PIE actor observation."""
    values = (
        np.asarray(base_ang_vel, dtype=np.float32).reshape(3),
        projected_gravity(quaternion_wxyz),
        np.asarray(command, dtype=np.float32).reshape(3),
        np.asarray(joint_pos, dtype=np.float32).reshape(NUM_ACTIONS)
        - DEFAULT_JOINT_POS,
        np.asarray(joint_vel, dtype=np.float32).reshape(NUM_ACTIONS),
        np.asarray(last_action, dtype=np.float32).reshape(NUM_ACTIONS),
    )
    observation = np.concatenate(values).astype(np.float32, copy=False)
    if observation.shape != (OBS_DIM,) or not np.all(np.isfinite(observation)):
        raise FloatingPointError(
            f"Invalid PIE proprioception with shape {observation.shape}."
        )
    return np.ascontiguousarray(observation)


class ProprioHistory:
    """PIE's term-major, oldest-to-newest 10-step observation history."""

    def __init__(self, length: int = PROPRIO_HISTORY_LENGTH) -> None:
        if length <= 0:
            raise ValueError("Proprioception history length must be positive.")
        self.length = int(length)
        self._frames: deque[np.ndarray] = deque(maxlen=self.length)

    def reset(self) -> None:
        self._frames.clear()

    def append(self, observation: Sequence[float]) -> None:
        frame = np.asarray(observation, dtype=np.float32).reshape(OBS_DIM)
        if not np.all(np.isfinite(frame)):
            raise FloatingPointError("Cannot append non-finite proprioception.")
        if not self._frames:
            for _ in range(self.length):
                self._frames.append(frame.copy())
            return
        self._frames.append(frame.copy())

    @property
    def array(self) -> np.ndarray:
        if len(self._frames) != self.length:
            raise RuntimeError("Append one observation before reading history.")
        frames = np.stack(tuple(self._frames), axis=0)
        # MJLab stores a separate CircularBuffer for each observation term and
        # concatenates those flattened buffers.  This is deliberately not the
        # simpler frames.reshape(-1) ordering.
        chunks: list[np.ndarray] = []
        start = 0
        for dim in OBSERVATION_TERM_DIMS:
            chunks.append(frames[:, start : start + dim].reshape(-1))
            start += dim
        history = np.concatenate(chunks).astype(np.float32, copy=False)
        if history.shape != (PROPRIO_HISTORY_DIM,):
            raise AssertionError("Internal proprioception history shape mismatch.")
        return np.ascontiguousarray(history)


__all__ = [
    "ACTION_SCALE",
    "ACTUATED_JOINT_NAMES",
    "CONTROL_DT",
    "DEFAULT_JOINT_POS",
    "JOINT_ARMATURE",
    "JOINT_DAMPING",
    "JOINT_EFFORT_LIMIT",
    "JOINT_STIFFNESS",
    "NUM_ACTIONS",
    "OBSERVATION_NAMES",
    "OBSERVATION_TERM_DIMS",
    "OBS_DIM",
    "PHYSICS_DT",
    "PHYSICS_STEPS_PER_CONTROL",
    "PROPRIO_HISTORY_DIM",
    "PROPRIO_HISTORY_LENGTH",
    "ProprioHistory",
    "build_proprioception",
    "projected_gravity",
    "quaternion_wxyz_to_rotation",
]
