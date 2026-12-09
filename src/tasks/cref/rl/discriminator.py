"""WASABI discriminator ported from the source InstinctRL task."""

from __future__ import annotations

import torch
import torch.nn as nn


class WasabiDiscriminator(nn.Module):
  """MLP discriminator with quadratic source reward."""

  def __init__(
    self,
    input_dim: int,
    hidden_dims: tuple[int, ...] = (1024, 512),
    reward_coef: float = 0.25,
  ) -> None:
    super().__init__()
    layers: list[nn.Module] = []
    for hidden_dim in hidden_dims:
      layers.extend([nn.Linear(input_dim, hidden_dim), nn.ReLU()])
      input_dim = hidden_dim
    self.trunk = nn.Sequential(*layers)
    self.logit = nn.Linear(input_dim, 1)
    self.reward_coef = float(reward_coef)

  def forward(self, states: torch.Tensor) -> torch.Tensor:
    return self.logit(self.trunk(states))

  @torch.no_grad()
  def reward(
    self,
    states: torch.Tensor,
    task_reward: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    logits = self(states)
    style_reward = torch.clamp(
      1.0 - 0.25 * torch.square(logits - 1.0),
      min=0.0,
    ).squeeze(-1)
    return task_reward.reshape_as(style_reward) + self.reward_coef * style_reward, logits.squeeze(-1)

  def gradient_penalty(
    self,
    actor_states: torch.Tensor,
    reference_states: torch.Tensor,
    coefficient: float,
  ) -> torch.Tensor:
    combined = torch.cat((actor_states, reference_states), dim=0)
    combined = combined.detach().requires_grad_(True)
    logits = self(combined)
    gradient = torch.autograd.grad(
      outputs=logits,
      inputs=combined,
      grad_outputs=torch.ones_like(logits),
      create_graph=True,
      retain_graph=True,
      only_inputs=True,
    )[0]
    return coefficient * torch.square(torch.linalg.vector_norm(gradient, dim=-1)).mean()

  def weight_decay_loss(self) -> torch.Tensor:
    return sum(torch.sum(torch.square(parameter)) for parameter in self.parameters())

  def logit_weight_decay_loss(self) -> torch.Tensor:
    return torch.sum(torch.square(self.logit.weight))

