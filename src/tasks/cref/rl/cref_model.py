from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from rsl_rl.modules import EmpiricalNormalization, MLP
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import resolve_callable, resolve_nn_activation, unpad_trajectories
from tensordict import TensorDict


class CReFActorModel(nn.Module):
  """CReF actor with depth tokens, cross-modal fusion, and recurrent memory."""

  is_recurrent: bool = True

  def __init__(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
    output_dim: int,
    hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
    activation: str = "elu",
    obs_normalization: bool = False,
    distribution_cfg: dict[str, Any] | None = None,
    cnn_cfg: dict[str, Any] | None = None,
  ) -> None:
    super().__init__()
    cfg = dict(cnn_cfg or {})

    self.token_dim = int(cfg.get("token_dim", 128))
    self.attention_heads = int(cfg.get("attention_heads", 4))
    self.estimator_hidden_dim = int(cfg.get("estimator_hidden_dim", 128))
    self.estimator_num_layers = int(cfg.get("estimator_num_layers", 1))
    self.recurrent_hidden_dim = int(cfg.get("recurrent_hidden_dim", 256))
    self.recurrent_num_layers = int(cfg.get("recurrent_num_layers", 1))
    self.depth_range = float(cfg.get("depth_range", 3.0))
    self.estimator_target_group = str(cfg.get("estimator_target_group", "estimator_target"))
    self.configured_proprio_group = cfg.get("proprio_group")
    self.configured_depth_group = cfg.get("depth_group")
    configured_depth_shape = cfg.get("depth_shape")
    self.configured_depth_shape = (
      tuple(int(v) for v in configured_depth_shape)
      if configured_depth_shape is not None
      else None
    )

    self.obs_groups, self.proprio_group, self.depth_group = self._resolve_actor_groups(
      obs, obs_groups, obs_set
    )
    self.proprio_dim = int(obs[self.proprio_group].shape[-1])
    self.depth_shape = self._resolve_depth_shape(obs[self.depth_group])
    self.depth_channels = self.depth_shape[0]
    self.depth_hw = self.depth_shape[1:]
    self.depth_flat_dim = int(self.depth_channels * self.depth_hw[0] * self.depth_hw[1])
    self.obs_dim = self.proprio_dim

    self.obs_normalization = obs_normalization
    if obs_normalization:
      self.obs_normalizer = EmpiricalNormalization(self.proprio_dim)
    else:
      self.obs_normalizer = nn.Identity()

    self.depth_encoder = self._make_depth_encoder(cfg)
    self.depth_token_norm = nn.LayerNorm(self.token_dim)
    self.depth_compressor = nn.Sequential(
      nn.LayerNorm(self.token_dim),
      nn.Linear(self.token_dim, self.token_dim),
      resolve_nn_activation(activation),
    )

    estimator_input_dim = self.proprio_dim + self.token_dim
    self.velocity_lstm = nn.LSTM(
      input_size=estimator_input_dim,
      hidden_size=self.estimator_hidden_dim,
      num_layers=self.estimator_num_layers,
    )
    self.velocity_head = nn.Linear(self.estimator_hidden_dim, 3)

    self.proprio_tokenizer = nn.Sequential(
      nn.Linear(self.proprio_dim + 3, self.token_dim),
      resolve_nn_activation(activation),
      nn.Linear(self.token_dim, self.token_dim),
    )
    self.proprio_token_norm = nn.LayerNorm(self.token_dim)
    self.cross_attention = nn.MultiheadAttention(
      embed_dim=self.token_dim,
      num_heads=self.attention_heads,
      batch_first=True,
    )

    fusion_dim = 2 * self.token_dim
    self.fusion_norm = nn.LayerNorm(fusion_dim)
    self.fusion_proj = nn.Sequential(
      nn.Linear(fusion_dim, fusion_dim),
      resolve_nn_activation(activation),
    )
    self.fusion_gate = nn.Linear(fusion_dim, 2 * fusion_dim)

    self.recurrent_gru = nn.GRU(
      input_size=fusion_dim,
      hidden_size=self.recurrent_hidden_dim,
      num_layers=self.recurrent_num_layers,
    )
    self.recurrent_proj = nn.Linear(self.recurrent_hidden_dim, fusion_dim)
    self.highway_gate = nn.Linear(2 * fusion_dim, fusion_dim)

    if distribution_cfg is not None:
      dist_cfg = dict(distribution_cfg)
      dist_class: type[Distribution] = resolve_callable(dist_cfg.pop("class_name"))  # type: ignore[assignment]
      self.distribution: Distribution | None = dist_class(output_dim, **dist_cfg)
      mlp_output_dim = self.distribution.input_dim
    else:
      self.distribution = None
      mlp_output_dim = output_dim

    self.mlp = MLP(fusion_dim, mlp_output_dim, hidden_dims, activation)
    if self.distribution is not None:
      self.distribution.init_mlp_weights(self.mlp)

    self.velocity_estimator_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    self.recurrent_hidden: torch.Tensor | None = None

  def forward(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state=None,
    stochastic_output: bool = False,
    return_auxiliary_loss: bool = False,
  ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Optionally share the encoder/estimator graph with the PPO auxiliary loss.

    Return the loss explicitly so no batch's autograd graph is cached on the
    model. Rollout and export callers keep the original tensor-only interface.
    """
    latent, v_hat, _new_hidden = self._compute_latent(
      obs[self.proprio_group],
      obs[self.depth_group],
      masks=masks,
      hidden_state=hidden_state,
      update_internal=masks is None and hidden_state is None,
    )
    mlp_output = self.mlp(latent)
    if self.distribution is not None:
      if stochastic_output:
        self.distribution.update(mlp_output)
        actions = self.distribution.sample()
      else:
        actions = self.distribution.deterministic_output(mlp_output)
    else:
      actions = mlp_output
    if return_auxiliary_loss:
      return actions, self._velocity_loss(obs, v_hat, masks)
    return actions

  def auxiliary_loss(
    self,
    obs: TensorDict,
    masks: torch.Tensor | None = None,
    hidden_state=None,
  ) -> torch.Tensor:
    if self.estimator_target_group not in obs:
      return torch.zeros((), device=obs[self.proprio_group].device)
    v_hat = self._predict_velocity(
      obs[self.proprio_group],
      obs[self.depth_group],
      masks=masks,
      hidden_state=hidden_state,
      update_internal=False,
    )
    return self._velocity_loss(obs, v_hat, masks)

  def _velocity_loss(
    self,
    obs: TensorDict,
    v_hat: torch.Tensor,
    masks: torch.Tensor | None,
  ) -> torch.Tensor:
    if self.estimator_target_group not in obs:
      return v_hat.new_zeros(())
    target = obs[self.estimator_target_group]
    error = torch.square(v_hat - target).mean(dim=-1)
    if masks is not None:
      mask = masks.to(dtype=error.dtype)
      return torch.sum(error * mask) / torch.clamp(torch.sum(mask), min=1.0)
    return torch.mean(error)

  def reset(self, dones: torch.Tensor | None = None, hidden_state=None) -> None:
    if dones is None:
      if hidden_state is None:
        self.velocity_estimator_hidden = None
        self.recurrent_hidden = None
      else:
        self.velocity_estimator_hidden, self.recurrent_hidden = self._split_hidden_state(hidden_state)
      return

    if self.velocity_estimator_hidden is not None:
      for state in self.velocity_estimator_hidden:
        state[:, dones == 1, :] = 0.0
    if self.recurrent_hidden is not None:
      self.recurrent_hidden[:, dones == 1, :] = 0.0

  def get_hidden_state(self):
    if self.velocity_estimator_hidden is None or self.recurrent_hidden is None:
      return None
    est_h, est_c = self.velocity_estimator_hidden
    return (est_h, est_c, self.recurrent_hidden)

  def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
    del dones
    if self.velocity_estimator_hidden is not None:
      self.velocity_estimator_hidden = tuple(
        state.detach() for state in self.velocity_estimator_hidden
      )  # type: ignore[assignment]
    if self.recurrent_hidden is not None:
      self.recurrent_hidden = self.recurrent_hidden.detach()

  def update_normalization(self, obs: TensorDict) -> None:
    if self.obs_normalization:
      self.obs_normalizer.update(obs[self.proprio_group])  # type: ignore[attr-defined]

  @property
  def output_mean(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.mean

  @property
  def output_std(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.std

  @property
  def output_entropy(self) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.entropy

  @property
  def output_distribution_params(self) -> tuple[torch.Tensor, ...]:
    assert self.distribution is not None
    return self.distribution.params

  def get_output_log_prob(self, outputs: torch.Tensor) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.log_prob(outputs)

  def get_kl_divergence(
    self, old_params: tuple[torch.Tensor, ...], new_params: tuple[torch.Tensor, ...]
  ) -> torch.Tensor:
    assert self.distribution is not None
    return self.distribution.kl_divergence(old_params, new_params)

  def as_jit(self) -> nn.Module:
    return _ExportCReFActor(self)

  def as_onnx(self, verbose: bool = False) -> nn.Module:
    del verbose
    return _ExportCReFActor(self)

  def _compute_latent(
    self,
    proprio: torch.Tensor,
    depth: torch.Tensor,
    masks: torch.Tensor | None,
    hidden_state,
    update_internal: bool,
  ) -> tuple[torch.Tensor, torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]]:
    estimator_hidden, recurrent_hidden = self._split_hidden_state(hidden_state)
    proprio_norm = self.obs_normalizer(proprio)
    depth_tokens = self._encode_depth(depth)
    depth_context = self.depth_compressor(depth_tokens.mean(dim=-2))

    estimator_input = torch.cat([proprio_norm, depth_context], dim=-1)
    v_hat, new_estimator_hidden = self._estimate_velocity(
      estimator_input,
      masks=masks,
      hidden_state=estimator_hidden,
      update_internal=update_internal,
    )

    proprio_token = self.proprio_tokenizer(torch.cat([proprio_norm, v_hat], dim=-1))
    proprio_token = self.proprio_token_norm(proprio_token)
    attended_depth = self._attend_depth(proprio_token, depth_tokens)
    fusion_input = torch.cat([proprio_token, attended_depth], dim=-1)
    fused = self._gated_residual_fusion(fusion_input)
    latent, new_recurrent_hidden = self._recurrent_fusion(
      fused,
      masks=masks,
      hidden_state=recurrent_hidden,
      update_internal=update_internal,
    )
    return latent, v_hat, (new_estimator_hidden, new_recurrent_hidden)

  def _predict_velocity(
    self,
    proprio: torch.Tensor,
    depth: torch.Tensor,
    masks: torch.Tensor | None,
    hidden_state,
    update_internal: bool,
  ) -> torch.Tensor:
    estimator_hidden, _recurrent_hidden = self._split_hidden_state(hidden_state)
    proprio_norm = self.obs_normalizer(proprio)
    depth_tokens = self._encode_depth(depth)
    depth_context = self.depth_compressor(depth_tokens.mean(dim=-2))
    estimator_input = torch.cat([proprio_norm, depth_context], dim=-1)
    v_hat, _new_estimator_hidden = self._estimate_velocity(
      estimator_input,
      masks=masks,
      hidden_state=estimator_hidden,
      update_internal=update_internal,
    )
    return v_hat

  def _make_depth_encoder(self, cfg: dict[str, Any]) -> nn.Sequential:
    channels = list(cfg.get("output_channels", [32, 64, self.token_dim]))
    channels[-1] = self.token_dim
    kernels = list(cfg.get("kernel_size", [5, 3, 3]))
    strides = list(cfg.get("stride", [2, 2, 2]))
    padding = cfg.get("padding", 1)
    activation = str(cfg.get("activation", "elu"))

    layers: list[nn.Module] = []
    in_channels = self.depth_channels
    for idx, out_channels in enumerate(channels):
      kernel = kernels[idx] if idx < len(kernels) else kernels[-1]
      stride = strides[idx] if idx < len(strides) else strides[-1]
      if isinstance(padding, str):
        pad = kernel // 2 if padding == "same" else 0
      elif isinstance(padding, (tuple, list)):
        pad = padding[idx] if idx < len(padding) else padding[-1]
      else:
        pad = int(padding)
      layers.append(nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=pad))
      layers.append(resolve_nn_activation(activation))
      in_channels = out_channels
    return nn.Sequential(*layers)

  def _encode_depth(self, depth: torch.Tensor) -> torch.Tensor:
    depth = self._format_depth(depth)
    # Collection and PPO storage keep quantized bytes. Export accepts normalized
    # floating-point images, with exactly the same centering below.
    if depth.dtype == torch.uint8:
      depth = depth.to(dtype=self.depth_encoder[0].weight.dtype) / 255.0
    leading_shape = depth.shape[:-3]
    flat_depth = depth.reshape(-1, *self.depth_shape) - 0.5
    features = self.depth_encoder(flat_depth)
    tokens = features.flatten(start_dim=2).transpose(1, 2)
    tokens = self.depth_token_norm(tokens)
    return tokens.reshape(*leading_shape, tokens.shape[-2], tokens.shape[-1])

  def _format_depth(self, depth: torch.Tensor) -> torch.Tensor:
    if len(depth.shape) >= 3 and tuple(int(v) for v in depth.shape[-3:]) == self.depth_shape:
      return depth
    if depth.shape[-1] != self.depth_flat_dim:
      raise ValueError(
        "CReFActorModel depth observation has incompatible shape: "
        f"got {tuple(depth.shape)}, expected trailing {self.depth_shape} "
        f"or flattened dim {self.depth_flat_dim}."
      )
    return depth.reshape(*depth.shape[:-1], *self.depth_shape)

  def _estimate_velocity(
    self,
    estimator_input: torch.Tensor,
    masks: torch.Tensor | None,
    hidden_state: tuple[torch.Tensor, torch.Tensor] | None,
    update_internal: bool,
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    if masks is not None:
      if hidden_state is None:
        raise ValueError("CReF velocity estimator needs hidden state during recurrent updates.")
      estimator_out, new_hidden = self.velocity_lstm(estimator_input, hidden_state)
    else:
      estimator_out, new_hidden = self.velocity_lstm(
        estimator_input.unsqueeze(0),
        hidden_state if hidden_state is not None else self.velocity_estimator_hidden,
      )
      estimator_out = estimator_out.squeeze(0)
      if update_internal:
        self.velocity_estimator_hidden = new_hidden
    return self.velocity_head(estimator_out), new_hidden

  def _attend_depth(self, proprio_token: torch.Tensor, depth_tokens: torch.Tensor) -> torch.Tensor:
    leading_shape = proprio_token.shape[:-1]
    query = proprio_token.reshape(-1, 1, self.token_dim)
    keys = depth_tokens.reshape(-1, depth_tokens.shape[-2], self.token_dim)
    attended, _ = self.cross_attention(query, keys, keys, need_weights=False)
    return attended.squeeze(1).reshape(*leading_shape, self.token_dim)

  def _gated_residual_fusion(self, fusion_input: torch.Tensor) -> torch.Tensor:
    projected = self.fusion_proj(self.fusion_norm(fusion_input))
    content, gate = torch.chunk(self.fusion_gate(projected), 2, dim=-1)
    return fusion_input + content * torch.sigmoid(gate)

  def _recurrent_fusion(
    self,
    fused: torch.Tensor,
    masks: torch.Tensor | None,
    hidden_state: torch.Tensor | None,
    update_internal: bool,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    if masks is not None:
      if hidden_state is None:
        raise ValueError("CReF recurrent fusion needs hidden state during recurrent updates.")
      recurrent_out, new_hidden = self.recurrent_gru(fused, hidden_state)
      recurrent_feature = self.recurrent_proj(recurrent_out)
      recurrent_feature = unpad_trajectories(recurrent_feature, masks)
      fused = unpad_trajectories(fused, masks)
    else:
      recurrent_out, new_hidden = self.recurrent_gru(
        fused.unsqueeze(0),
        hidden_state if hidden_state is not None else self.recurrent_hidden,
      )
      recurrent_feature = self.recurrent_proj(recurrent_out.squeeze(0))
      if update_internal:
        self.recurrent_hidden = new_hidden

    beta = torch.sigmoid(self.highway_gate(torch.cat([recurrent_feature, fused], dim=-1)))
    return beta * recurrent_feature + (1.0 - beta) * fused, new_hidden

  def _split_hidden_state(self, hidden_state):
    if hidden_state is None:
      return None, None
    if not isinstance(hidden_state, (tuple, list)) or len(hidden_state) != 3:
      raise ValueError("CReF hidden state must be (estimator_h, estimator_c, recurrent_h).")
    estimator_hidden = (hidden_state[0], hidden_state[1])
    recurrent_hidden = hidden_state[2]
    return estimator_hidden, recurrent_hidden

  def _resolve_actor_groups(
    self,
    obs: TensorDict,
    obs_groups: dict[str, list[str]],
    obs_set: str,
  ) -> tuple[list[str], str, str]:
    groups = list(obs_groups[obs_set])
    if self.configured_proprio_group is not None or self.configured_depth_group is not None:
      proprio_group = str(self.configured_proprio_group or "actor")
      depth_group = str(self.configured_depth_group or "camera")
      missing = [group for group in (proprio_group, depth_group) if group not in groups]
      if missing:
        raise ValueError(
          "CReFActorModel configured observation groups are not in the actor obs set: "
          f"missing={missing}, available={groups}."
        )
      return groups, proprio_group, depth_group

    proprio_groups = [group for group in groups if len(obs[group].shape) == 2]
    depth_groups = [group for group in groups if len(obs[group].shape) == 4]
    if len(proprio_groups) != 1 or len(depth_groups) != 1:
      raise ValueError(
        "CReFActorModel expects exactly one 1D proprio group and one 2D depth group; "
        f"got proprio={proprio_groups}, depth={depth_groups}."
      )
    return groups, proprio_groups[0], depth_groups[0]

  def _resolve_depth_shape(self, depth_obs: torch.Tensor) -> tuple[int, int, int]:
    if len(depth_obs.shape) >= 4:
      return tuple(int(v) for v in depth_obs.shape[-3:])
    if self.configured_depth_shape is None:
      raise ValueError(
        "CReFActorModel received flattened depth observation but cnn_cfg.depth_shape "
        "was not set."
      )
    flat_dim = int(depth_obs.shape[-1])
    expected_flat_dim = 1
    for dim in self.configured_depth_shape:
      expected_flat_dim *= int(dim)
    if flat_dim != expected_flat_dim:
      raise ValueError(
        "CReFActorModel flattened depth dimension does not match cnn_cfg.depth_shape: "
        f"got {flat_dim}, expected {expected_flat_dim} from {self.configured_depth_shape}."
      )
    return self.configured_depth_shape


class _ExportCReFActor(nn.Module):
  is_recurrent: bool = True

  def __init__(self, model: CReFActorModel) -> None:
    super().__init__()
    estimator_hidden = model.velocity_estimator_hidden
    recurrent_hidden = model.recurrent_hidden
    distribution = getattr(model, "distribution", None)
    torch_distribution = (
      getattr(distribution, "_distribution", None) if distribution is not None else None
    )
    model.velocity_estimator_hidden = None
    model.recurrent_hidden = None
    if distribution is not None and hasattr(distribution, "_distribution"):
      distribution._distribution = None
    try:
      self.model = copy.deepcopy(model)
    finally:
      model.velocity_estimator_hidden = estimator_hidden
      model.recurrent_hidden = recurrent_hidden
      if distribution is not None and hasattr(distribution, "_distribution"):
        distribution._distribution = torch_distribution
    self.model.eval()
    self.proprio_dim = model.proprio_dim
    self.depth_channels = model.depth_channels
    self.depth_hw = model.depth_hw
    self.estimator_num_layers = model.estimator_num_layers
    self.estimator_hidden_dim = model.estimator_hidden_dim
    self.recurrent_num_layers = model.recurrent_num_layers
    self.recurrent_hidden_dim = model.recurrent_hidden_dim

  def forward(
    self,
    obs: torch.Tensor,
    depth: torch.Tensor,
    estimator_h: torch.Tensor,
    estimator_c: torch.Tensor,
    recurrent_h: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    latent, _v_hat, (estimator_hidden, recurrent_hidden) = self.model._compute_latent(
      obs,
      depth,
      masks=None,
      hidden_state=(estimator_h, estimator_c, recurrent_h),
      update_internal=False,
    )
    mlp_output = self.model.mlp(latent)
    if self.model.distribution is not None:
      actions = self.model.distribution.deterministic_output(mlp_output)
    else:
      actions = mlp_output
    return actions, estimator_hidden[0], estimator_hidden[1], recurrent_hidden

  def get_dummy_inputs(self) -> tuple[torch.Tensor, ...]:
    height, width = self.depth_hw
    return (
      torch.zeros(1, self.proprio_dim),
      torch.zeros(1, self.depth_channels, height, width),
      torch.zeros(self.estimator_num_layers, 1, self.estimator_hidden_dim),
      torch.zeros(self.estimator_num_layers, 1, self.estimator_hidden_dim),
      torch.zeros(self.recurrent_num_layers, 1, self.recurrent_hidden_dim),
    )

  @property
  def input_names(self) -> list[str]:
    return ["obs", "depth", "estimator_h_in", "estimator_c_in", "recurrent_h_in"]

  @property
  def output_names(self) -> list[str]:
    return ["actions", "estimator_h_out", "estimator_c_out", "recurrent_h_out"]
