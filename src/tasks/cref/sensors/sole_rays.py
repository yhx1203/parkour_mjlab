"""Ray pattern for measuring terrain support beneath a foot sole."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import torch

from mjlab.sensor import GridPatternCfg


@dataclass
class SoleGridPatternCfg(GridPatternCfg):
  """A regular sole grid whose ray origins sit above the sole contact plane."""

  origin_height: float = 0.01

  def generate_rays(
    self, mj_model: mujoco.MjModel | None, device: str
  ) -> tuple[torch.Tensor, torch.Tensor]:
    offsets, directions = super().generate_rays(mj_model, device)
    offsets[:, 2] = self.origin_height
    return offsets, directions
