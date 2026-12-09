"""Expert-state loader matching InstinctMJ's 10-frame Wasabi observation."""

from __future__ import annotations

import glob
import hashlib
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from mjlab.utils.lab_api.math import (
  axis_angle_from_quat,
  quat_apply_inverse,
  quat_conjugate,
  quat_mul,
)


class InstinctMotionLoader:
  """Build source-format expert histories from retargeted G1 NPZ motions.

  Each frame contains projected gravity, 29 relative joint positions, scaled
  joint velocity, body-frame base linear velocity, and body-frame angular
  velocity.  Ten chronological frames are flattened term-by-term to 670 values.
  Concatenated NPZ files are split at implausible root-velocity transitions so
  neither velocity estimation nor sampled histories cross clip boundaries.
  """

  FRAME_DIM = 3 + 29 + 29 + 3 + 3

  def __init__(
    self,
    motion_files: str | Sequence[str],
    default_joint_pos: Sequence[float],
    joint_names: Sequence[str],
    device: str,
    history_length: int = 10,
    history_stride: int = 1,
    velocity_scale: float = 0.05,
    symmetric_augmentation: bool = True,
    max_transition_speed: float | None = 5.0,
    sampling_group_weights: dict[str, float] | None = None,
    sampling_group_manifest: str | None = None,
  ) -> None:
    self.device = device
    if (sampling_group_weights is None) != (sampling_group_manifest is None):
      raise ValueError("Group weights and a reviewed sampling manifest must be provided together.")
    self.sampling_group_weights = None
    self._sampling_manifest = None
    if sampling_group_weights is not None:
      if not sampling_group_weights or any(
        not isinstance(name, str) or not name
        or not math.isfinite(weight) or weight < 0
        for name, weight in sampling_group_weights.items()
      ) or sum(sampling_group_weights.values()) <= 0:
        raise ValueError("Sampling group weights must be finite, non-negative, and have positive sum.")
      self.sampling_group_weights = dict(sampling_group_weights)
      self._sampling_manifest = json.loads(Path(sampling_group_manifest).expanduser().read_text())
      if self._sampling_manifest.get("schema_version") != 1:
        raise ValueError("Unsupported AMP sampling manifest schema.")
    self.history_length = int(history_length)
    self.history_stride = int(history_stride)
    if self.history_length < 1:
      raise ValueError("history_length must be positive.")
    if self.history_stride < 1:
      raise ValueError("history_stride must be positive.")
    self.window_span = 1 + (self.history_length - 1) * self.history_stride
    self.velocity_scale = float(velocity_scale)
    self.symmetric_augmentation = bool(symmetric_augmentation)
    self.max_transition_speed = (
      None if max_transition_speed is None else float(max_transition_speed)
    )
    if self.max_transition_speed is not None and self.max_transition_speed <= 0.0:
      raise ValueError("max_transition_speed must be positive or None.")
    self.default_joint_pos = torch.tensor(
      default_joint_pos,
      dtype=torch.float32,
      device=device,
    )
    self.joint_names = tuple(joint_names)
    if self.default_joint_pos.numel() != len(self.joint_names):
      raise ValueError("default_joint_pos and joint_names must have equal length.")
    self.mirror_joint_indices = torch.tensor(
      [self.joint_names.index(self._mirror_joint_name(name)) for name in self.joint_names],
      dtype=torch.long,
      device=device,
    )
    self.mirror_joint_sign = torch.tensor(
      [
        -1.0 if "_roll_joint" in name or "_yaw_joint" in name else 1.0
        for name in self.joint_names
      ],
      dtype=torch.float32,
      device=device,
    )

    self.trajectories: list[tuple[torch.Tensor, ...]] = []
    self.num_valid_windows: list[int] = []
    self.trajectory_groups: list[str | None] = []
    self.num_detected_boundaries = 0
    paths = self._expand_motion_files(motion_files)
    if not paths:
      raise FileNotFoundError(f"No motion files found from {motion_files}.")
    for path in paths:
      segments, num_frames, num_boundaries, groups = self._load_npz(path)
      self.num_detected_boundaries += num_boundaries
      num_usable_segments = 0
      for terms, group in zip(segments, groups, strict=True):
        segment_frames = int(terms[0].shape[0])
        num_windows = segment_frames - self.window_span + 1
        if num_windows <= 0:
          continue
        self.trajectories.append(terms)
        self.num_valid_windows.append(num_windows)
        self.trajectory_groups.append(group)
        num_usable_segments += 1
      print(
        f"Loaded Instinct Wasabi motion {path}: {num_frames} frames, "
        f"detected {num_boundaries} boundaries, "
        f"kept {num_usable_segments}/{len(segments)} segments, "
        f"history={self.history_length}, stride={self.history_stride}, "
        f"span={self.window_span} frames."
      )
    if not self.trajectories:
      raise ValueError(
        "No motion segment is long enough for "
        f"history_length={self.history_length}: {motion_files}."
      )

    weights = torch.tensor(self.num_valid_windows, dtype=torch.float32, device=device)
    self.trajectory_weights = weights / weights.sum()
    if self.sampling_group_weights is not None:
      # Equivalent to drawing a category first, then a uniform valid window
      # within that category. Keep the existing window sampler unchanged.
      self.trajectory_weights = torch.zeros_like(weights)
      total_mass = sum(self.sampling_group_weights.values())
      for group, mass in self.sampling_group_weights.items():
        mask = torch.tensor([g == group for g in self.trajectory_groups], device=device)
        window_count = weights[mask].sum()
        if mass > 0 and window_count <= 0:
          raise ValueError(f"AMP sampling group '{group}' has no usable history windows.")
        if window_count > 0:
          self.trajectory_weights[mask] = (mass / total_mass) * weights[mask] / window_count
        print(f"AMP sampling group {group}: probability={mass / total_mass:.1%}, "
              f"clips={int(mask.sum())}, valid_windows={int(window_count)}")

  @property
  def observation_dim(self) -> int:
    return self.FRAME_DIM * self.history_length

  def sample(self, batch_size: int) -> torch.Tensor:
    trajectory_ids = torch.multinomial(
      self.trajectory_weights,
      batch_size,
      replacement=True,
    )
    samples = torch.empty(
      batch_size,
      self.observation_dim,
      device=self.device,
    )
    for trajectory_id in torch.unique(trajectory_ids).tolist():
      mask = trajectory_ids == trajectory_id
      sample_ids = torch.where(mask)[0]
      count = int(sample_ids.numel())
      window_start = torch.randint(
        0,
        self.num_valid_windows[trajectory_id],
        (count,),
        device=self.device,
      )
      frame_offsets = (
        torch.arange(self.history_length, device=self.device) * self.history_stride
      )
      frame_ids = window_start.unsqueeze(1) + frame_offsets.unsqueeze(0)
      terms = self.trajectories[trajectory_id]
      term_histories = [term[frame_ids].reshape(count, -1) for term in terms]
      samples[sample_ids] = torch.cat(term_histories, dim=-1)
    if self.symmetric_augmentation:
      mirror_mask = torch.randint(
        0,
        2,
        (batch_size,),
        dtype=torch.bool,
        device=self.device,
      )
      samples[mirror_mask] = self._mirror_states(samples[mirror_mask])
    return samples

  def feed_forward_generator(self, num_batches: int, batch_size: int):
    for _ in range(num_batches):
      yield self.sample(batch_size)

  def _load_npz(
    self,
    path: Path,
  ) -> tuple[list[tuple[torch.Tensor, ...]], int, int, list[str | None]]:
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    required = {"framerate", "joint_names", "joint_pos", "base_pos_w", "base_quat_w"}
    missing = required.difference(data.files)
    if missing:
      raise ValueError(f"Motion '{path}' is missing keys: {sorted(missing)}.")

    file_joint_names = tuple(str(name) for name in data["joint_names"].tolist())
    try:
      joint_indices = [file_joint_names.index(name) for name in self.joint_names]
    except ValueError as exc:
      raise ValueError(
        f"Motion '{path}' does not contain every configured G1 joint."
      ) from exc

    fps = float(np.asarray(data["framerate"]).item())
    if not np.isfinite(fps) or fps <= 0.0:
      raise ValueError(f"Motion '{path}' has invalid framerate={fps}.")
    dt = 1.0 / fps
    joint_pos = torch.as_tensor(
      np.asarray(data["joint_pos"][:, joint_indices]).copy(),
      dtype=torch.float32,
      device=self.device,
    )
    base_pos_w = torch.as_tensor(
      np.asarray(data["base_pos_w"]).copy(),
      dtype=torch.float32,
      device=self.device,
    )
    base_quat_w = torch.as_tensor(
      np.asarray(data["base_quat_w"]).copy(),
      dtype=torch.float32,
      device=self.device,
    )
    base_quat_w = base_quat_w / torch.linalg.vector_norm(
      base_quat_w, dim=-1, keepdim=True
    ).clamp_min(1.0e-8)

    num_frames = int(joint_pos.shape[0])
    if base_pos_w.shape[0] != num_frames or base_quat_w.shape[0] != num_frames:
      raise ValueError(f"Motion '{path}' arrays have inconsistent frame counts.")

    split_points = [0, num_frames]
    if "segment_starts" in data:
      # Converted files preserve source clip boundaries even if changing the
      # root frame changes the apparent translational jump at a splice.
      starts = np.asarray(data["segment_starts"])
      if (
        starts.ndim != 1
        or starts.size == 0
        or not np.issubdtype(starts.dtype, np.integer)
        or starts[0] != 0
        or np.any(starts < 0)
        or np.any(starts >= num_frames)
        or np.any(np.diff(starts) <= 0)
      ):
        raise ValueError(f"Motion '{path}' has invalid segment_starts.")
      split_points.extend(starts.tolist())
    if self.max_transition_speed is not None and num_frames > 1:
      transition_speed = torch.linalg.vector_norm(
        base_pos_w[1:] - base_pos_w[:-1], dim=-1
      ) / dt
      boundaries = torch.where(
        transition_speed > self.max_transition_speed
      )[0]
      split_points.extend(boundaries.add(1).detach().cpu().tolist())

    split_points = sorted(set(split_points))
    groups = self._segment_groups(path, data, split_points)

    segments = [
      self._build_motion_terms(
        joint_pos[start:end],
        base_pos_w[start:end],
        base_quat_w[start:end],
        dt,
      )
      for start, end in zip(split_points[:-1], split_points[1:], strict=True)
    ]
    data.close()
    return segments, num_frames, len(split_points) - 2, groups

  def _segment_groups(self, path, data, split_points) -> list[str | None]:
    if self._sampling_manifest is None:
      return [None] * (len(split_points) - 1)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    entry = self._sampling_manifest.get("motions", {}).get(digest)
    if entry is None:
      raise ValueError(f"Motion '{path}' SHA-256 is not in the reviewed AMP sampling manifest.")
    if "segment_starts" not in data or "source_clip_ids" not in data:
      raise ValueError("Grouped sampling requires explicit segment_starts and source_clip_ids.")
    starts = np.asarray(data["segment_starts"])
    source_ids = np.asarray(data["source_clip_ids"])
    if (
      source_ids.shape != starts.shape
      or not np.issubdtype(source_ids.dtype, np.integer)
      or len(np.unique(source_ids)) != len(source_ids)
    ):
      raise ValueError("Invalid source_clip_ids for grouped AMP sampling.")
    group_ids = entry.get("groups", {})
    if set(group_ids) != set(self.sampling_group_weights):
      raise ValueError("Configured AMP categories must match the reviewed manifest categories.")
    source_groups = {}
    for group, clip_ids in group_ids.items():
      for clip_id in clip_ids:
        if type(clip_id) is not int or clip_id in source_groups:
          raise ValueError("Manifest clip IDs must be integers assigned to exactly one category.")
        source_groups[clip_id] = group
    if set(source_groups) != set(source_ids.tolist()):
      raise ValueError("AMP manifest must classify exactly all source clips in the archive.")
    # A heuristic velocity split inside an explicit clip inherits its category;
    # no window can cross either explicit or newly detected boundaries.
    indices = np.searchsorted(starts, split_points[:-1], side="right") - 1
    return [source_groups[int(source_ids[index])] for index in indices]

  def _build_motion_terms(
    self,
    joint_pos: torch.Tensor,
    base_pos_w: torch.Tensor,
    base_quat_w: torch.Tensor,
    dt: float,
  ) -> tuple[torch.Tensor, ...]:
    # Keep the source one-sided difference, but never difference across clips.
    joint_vel = self._frontward_difference(joint_pos, dt)
    base_lin_vel_w = self._frontward_difference(base_pos_w, dt)
    next_quat = torch.roll(base_quat_w, shifts=-1, dims=0)
    next_quat[-1] = base_quat_w[-1]
    next_quat = torch.where(
      torch.sum(base_quat_w * next_quat, dim=-1, keepdim=True) < 0.0,
      -next_quat,
      next_quat,
    )
    quat_delta = quat_mul(next_quat, quat_conjugate(base_quat_w))
    base_ang_vel_w = axis_angle_from_quat(quat_delta) / dt

    gravity_w = torch.zeros_like(base_pos_w)
    gravity_w[:, 2] = -1.0
    projected_gravity = quat_apply_inverse(base_quat_w, gravity_w)
    joint_pos_rel = joint_pos - self.default_joint_pos
    base_lin_vel_b = quat_apply_inverse(base_quat_w, base_lin_vel_w)
    base_ang_vel_b = quat_apply_inverse(base_quat_w, base_ang_vel_w)
    return (
      projected_gravity,
      joint_pos_rel,
      joint_vel * self.velocity_scale,
      base_lin_vel_b,
      base_ang_vel_b,
    )

  @staticmethod
  def _frontward_difference(values: torch.Tensor, dt: float) -> torch.Tensor:
    next_values = torch.roll(values, shifts=-1, dims=0)
    next_values[-1] = values[-1]
    return (next_values - values) / dt

  def _mirror_states(self, states: torch.Tensor) -> torch.Tensor:
    if states.shape[0] == 0:
      return states
    history = self.history_length
    gravity_end = history * 3
    joint_pos_end = gravity_end + history * len(self.joint_names)
    joint_vel_end = joint_pos_end + history * len(self.joint_names)
    lin_vel_end = joint_vel_end + history * 3

    gravity = states[:, :gravity_end].reshape(-1, history, 3).clone()
    joint_pos = states[:, gravity_end:joint_pos_end].reshape(
      -1, history, len(self.joint_names)
    )
    joint_vel = states[:, joint_pos_end:joint_vel_end].reshape(
      -1, history, len(self.joint_names)
    )
    lin_vel = states[:, joint_vel_end:lin_vel_end].reshape(-1, history, 3).clone()
    ang_vel = states[:, lin_vel_end:].reshape(-1, history, 3).clone()

    gravity[..., 1] *= -1.0
    joint_pos = (
      joint_pos[..., self.mirror_joint_indices] * self.mirror_joint_sign
    )
    joint_vel = (
      joint_vel[..., self.mirror_joint_indices] * self.mirror_joint_sign
    )
    lin_vel[..., 1] *= -1.0
    ang_vel[..., 0] *= -1.0
    ang_vel[..., 2] *= -1.0
    return torch.cat(
      (
        gravity.reshape(states.shape[0], -1),
        joint_pos.reshape(states.shape[0], -1),
        joint_vel.reshape(states.shape[0], -1),
        lin_vel.reshape(states.shape[0], -1),
        ang_vel.reshape(states.shape[0], -1),
      ),
      dim=-1,
    )

  @staticmethod
  def _mirror_joint_name(name: str) -> str:
    if name.startswith("left_"):
      return "right_" + name.removeprefix("left_")
    if name.startswith("right_"):
      return "left_" + name.removeprefix("right_")
    return name

  @staticmethod
  def _expand_motion_files(motion_files: str | Sequence[str]) -> list[Path]:
    patterns = (motion_files,) if isinstance(motion_files, str) else motion_files
    paths: list[Path] = []
    for pattern in patterns:
      matches = sorted(glob.glob(str(pattern)))
      if not matches and Path(pattern).is_file():
        matches = [str(pattern)]
      paths.extend(Path(match).resolve() for match in matches)
    return list(dict.fromkeys(paths))
