"""On-policy runner implementing the source task's Wasabi AMP training."""

from __future__ import annotations

import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from rsl_rl.env import VecEnv
from rsl_rl.utils import check_nan

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from src.rl.runner import ProjectOnPolicyRunner

from .discriminator import WasabiDiscriminator
from .motion_loader import InstinctMotionLoader


def select_strided_amp_history(
  states: torch.Tensor,
  *,
  history_length: int,
  history_stride: int,
  term_dims: tuple[int, ...],
) -> torch.Tensor:
  """Select equally spaced frames from a term-major raw AMP history."""
  raw_history_length = 1 + (history_length - 1) * history_stride
  expected_dim = raw_history_length * sum(term_dims)
  if states.shape[-1] != expected_dim:
    raise ValueError(
      f"Raw AMP observation dim mismatch: got {states.shape[-1]}, "
      f"expected {expected_dim} ({raw_history_length} frames)."
    )
  if history_stride == 1:
    return states

  frame_ids = torch.arange(
    0,
    raw_history_length,
    history_stride,
    device=states.device,
  )
  selected_terms: list[torch.Tensor] = []
  offset = 0
  for term_dim in term_dims:
    term_size = raw_history_length * term_dim
    term = states[..., offset : offset + term_size].reshape(
      *states.shape[:-1], raw_history_length, term_dim
    )
    selected_terms.append(
      term.index_select(-2, frame_ids).reshape(*states.shape[:-1], -1)
    )
    offset += term_size
  return torch.cat(selected_terms, dim=-1)


class CReFOnPolicyRunner(ProjectOnPolicyRunner):
  """PPO runner with the additive quadratic Wasabi discriminator reward."""

  env: RslRlVecEnvWrapper

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
  ) -> None:
    train_cfg.setdefault("algorithm", {}).setdefault("rnd_cfg", None)
    super().__init__(env, train_cfg, log_dir, device)
    self.amp_sync_distributed = bool(
      self.cfg.get("amp_sync_distributed", True) and self.is_distributed
    )

    observations = self.env.get_observations().to(self.device)
    # RSL-RL 5.0.1 allocates all rollout observations as float32. Preserve byte
    # camera storage so training does not mistake 0..255 for normalized floats.
    depth_group = self.alg.actor.depth_group
    self.alg.storage.observations[depth_group] = self.alg.storage.observations[
      depth_group
    ].to(dtype=observations[depth_group].dtype)
    if "amp" not in observations:
      raise ValueError("Instinct AMP runner requires an 'amp' observation group.")
    self.amp_history_length = int(self.cfg.get("amp_history_length", 10))
    self.amp_history_stride = int(self.cfg.get("amp_history_stride", 1))
    num_amp_joints = len(self.cfg["amp_motion_joint_names"])
    self.amp_term_dims = (3, num_amp_joints, num_amp_joints, 3, 3)
    initial_amp_states = self._prepare_amp_states(observations["amp"])
    self.amp_obs_dim = int(initial_amp_states.shape[-1])

    self.amp_motion_loader = InstinctMotionLoader(
      motion_files=self.cfg["amp_motion_files"],
      default_joint_pos=self.cfg["amp_default_joint_pos"],
      joint_names=self.cfg["amp_motion_joint_names"],
      device=self.device,
      history_length=self.amp_history_length,
      history_stride=self.amp_history_stride,
      velocity_scale=self.cfg.get("amp_velocity_scale", 0.05),
      symmetric_augmentation=self.cfg.get("amp_symmetric_augmentation", True),
      max_transition_speed=self.cfg.get(
        "amp_motion_max_transition_speed", 5.0
      ),
      sampling_group_weights=self.cfg.get("amp_sampling_group_weights"),
      sampling_group_manifest=self.cfg.get("amp_sampling_group_manifest"),
    )
    if self.amp_motion_loader.observation_dim != self.amp_obs_dim:
      raise ValueError(
        f"AMP observation dim mismatch: env={self.amp_obs_dim}, "
        f"motion={self.amp_motion_loader.observation_dim}."
      )

    self.amp_discriminator = WasabiDiscriminator(
      input_dim=self.amp_obs_dim,
      hidden_dims=tuple(self.cfg.get("amp_discr_hidden_dims", (1024, 512))),
      reward_coef=self.cfg.get("amp_reward_coef", 0.25),
    ).to(self.device)
    # InstinctRL uses AdamW with its default optimizer decay in addition to
    # the explicit discriminator regularizers below.
    self.amp_optimizer = optim.AdamW(
      self.amp_discriminator.parameters(),
      lr=self.cfg.get("amp_discr_learning_rate", 1.0e-4),
      betas=tuple(self.cfg.get("amp_discr_betas", (0.9, 0.999))),
    )
    self.amp_grad_penalty_coef = float(
      self.cfg.get("amp_grad_penalty_coef", 5.0)
    )
    self.amp_weight_decay_coef = float(
      self.cfg.get("amp_discr_weight_decay", 3.0e-4)
    )
    self.amp_logit_weight_decay_coef = float(
      self.cfg.get("amp_discr_head_weight_decay", 0.04)
    )
    self._amp_rollout_states: list[torch.Tensor] = []
    self._broadcast_amp_state()

  def _learn(
    self,
    num_learning_iterations: int,
    init_at_random_ep_len: bool = False,
  ) -> None:
    if init_at_random_ep_len:
      self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf,
        high=int(self.env.max_episode_length),
      )

    obs = self.env.get_observations().to(self.device)
    self.alg.train_mode()
    self.amp_discriminator.train()

    if self.is_distributed:
      print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
      self.alg.broadcast_parameters()
      self._broadcast_amp_state()

    self.logger.init_logging_writer()
    start_it = self.current_learning_iteration
    total_it = start_it + num_learning_iterations
    for iteration in range(start_it, total_it):
      start = time.time()
      with torch.inference_mode():
        for _ in range(self.cfg["num_steps_per_env"]):
          actions = self.alg.act(obs)
          next_obs, task_rewards, dones, extras = self.env.step(
            actions.to(self.env.device)
          )
          if self.cfg.get("check_for_nan", True):
            check_nan(next_obs, task_rewards, dones)
          next_obs, task_rewards, dones = (
            next_obs.to(self.device),
            task_rewards.to(self.device),
            dones.to(self.device),
          )

          amp_states = self._prepare_amp_states(next_obs["amp"])
          rewards, _ = self.amp_discriminator.reward(amp_states, task_rewards)
          self._amp_rollout_states.append(amp_states.detach().clone())
          obs = next_obs
          self.alg.process_env_step(obs, rewards, dones, extras)

          intrinsic_rewards = (
            self.alg.intrinsic_rewards
            if self.cfg["algorithm"].get("rnd_cfg")
            else None
          )
          self.logger.process_env_step(rewards, dones, extras, intrinsic_rewards)

        collect_time = time.time() - start
        start = time.time()
        self.alg.compute_returns(obs)

      loss_dict = self.alg.update()
      loss_dict.update(self._update_amp())
      learn_time = time.time() - start
      self.current_learning_iteration = iteration

      self.logger.log(
        it=iteration,
        start_it=start_it,
        total_it=total_it,
        collect_time=collect_time,
        learn_time=learn_time,
        loss_dict=loss_dict,
        learning_rate=self.alg.learning_rate,
        action_std=self.alg.get_policy().output_std,
        rnd_weight=(
          self.alg.rnd.weight if self.cfg["algorithm"].get("rnd_cfg") else None
        ),
      )
      if self.logger.writer is not None and iteration % self.cfg["save_interval"] == 0:
        self.save(os.path.join(self.logger.log_dir, f"model_{iteration}.pt"))  # type: ignore[arg-type]

    if self.logger.writer is not None:
      self.save(
        os.path.join(
          self.logger.log_dir,
          f"model_{self.current_learning_iteration}.pt",
        )  # type: ignore[arg-type]
      )

  def _update_amp(self) -> dict[str, float]:
    if not self._amp_rollout_states:
      raise RuntimeError("No AMP rollout states were collected.")
    policy_states = torch.cat(self._amp_rollout_states, dim=0)
    self._amp_rollout_states.clear()
    num_epochs = int(self.cfg["algorithm"]["num_learning_epochs"])
    num_mini_batches = int(self.cfg["algorithm"]["num_mini_batches"])
    num_updates = num_epochs * num_mini_batches

    totals = {
      "amp_discriminator": 0.0,
      "amp_grad_pen": 0.0,
      "amp_weight_decay": 0.0,
      "amp_logit_weight_decay": 0.0,
      "amp_policy_pred": 0.0,
      "amp_expert_pred": 0.0,
      "amp_reward": 0.0,
    }
    for _ in range(num_epochs):
      permutation = torch.randperm(policy_states.shape[0], device=self.device)
      for indices in torch.tensor_split(permutation, num_mini_batches):
        actor_states = policy_states[indices]
        reference_states = self.amp_motion_loader.sample(actor_states.shape[0])
        actor_pred = self.amp_discriminator(actor_states)
        reference_pred = self.amp_discriminator(reference_states)
        actor_loss = nn.functional.mse_loss(
          actor_pred,
          -torch.ones_like(actor_pred),
        )
        reference_loss = nn.functional.mse_loss(
          reference_pred,
          torch.ones_like(reference_pred),
        )
        discriminator_loss = 0.5 * (actor_loss + reference_loss)
        grad_penalty = self.amp_discriminator.gradient_penalty(
          actor_states,
          reference_states,
          self.amp_grad_penalty_coef,
        )
        weight_decay = self.amp_discriminator.weight_decay_loss()
        logit_weight_decay = self.amp_discriminator.logit_weight_decay_loss()
        loss = (
          discriminator_loss
          + grad_penalty
          + self.amp_weight_decay_coef * weight_decay
          + self.amp_logit_weight_decay_coef * logit_weight_decay
        )

        self.amp_optimizer.zero_grad()
        loss.backward()
        self._reduce_amp_gradients()
        self.amp_optimizer.step()

        with torch.no_grad():
          style_reward = torch.clamp(
            1.0 - 0.25 * torch.square(actor_pred - 1.0),
            min=0.0,
          )
        totals["amp_discriminator"] += discriminator_loss.item()
        totals["amp_grad_pen"] += grad_penalty.item()
        totals["amp_weight_decay"] += weight_decay.item()
        totals["amp_logit_weight_decay"] += logit_weight_decay.item()
        totals["amp_policy_pred"] += actor_pred.mean().item()
        totals["amp_expert_pred"] += reference_pred.mean().item()
        totals["amp_reward"] += (
          self.amp_discriminator.reward_coef * style_reward.mean().item()
        )

    return {name: value / num_updates for name, value in totals.items()}

  def _prepare_amp_states(self, states: torch.Tensor) -> torch.Tensor:
    return select_strided_amp_history(
      states,
      history_length=self.amp_history_length,
      history_stride=self.amp_history_stride,
      term_dims=self.amp_term_dims,
    )

  def save(self, path: str, infos=None) -> None:
    infos = {
      **(infos or {}),
      "env_state": {
        "common_step_counter": self.env.unwrapped.common_step_counter,
      },
    }
    saved_dict = self.alg.save()
    saved_dict["amp_discriminator_state_dict"] = self.amp_discriminator.state_dict()
    saved_dict["amp_optimizer_state_dict"] = self.amp_optimizer.state_dict()
    saved_dict["iter"] = self.current_learning_iteration
    saved_dict["infos"] = infos
    torch.save(saved_dict, path)
    if self.cfg["upload_model"]:
      self.logger.save_model(path, self.current_learning_iteration)
    self._export_policy_with_metadata(path)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    loaded_dict = torch.load(path, map_location=map_location, weights_only=False)
    if load_cfg is None or load_cfg.get("actor", False):
      key = "depth_encoder.0.weight"
      saved_weight = loaded_dict.get("actor_state_dict", {}).get(key)
      if saved_weight is not None and saved_weight.shape[1] != self.alg.actor.depth_channels:
        raise ValueError(
          f"Checkpoint uses {saved_weight.shape[1]} depth channels; this policy uses "
          f"{self.alg.actor.depth_channels}. The P-BFM depth alignment changes the "
          "camera input contract. Start a new training run instead of resuming "
          "a single-frame checkpoint."
        )
    infos = super().load(
      path,
      load_cfg=load_cfg,
      strict=strict,
      map_location=map_location,
    )
    load_amp = load_cfg is None or bool(load_cfg.get("amp", False))
    if load_amp and "amp_discriminator_state_dict" in loaded_dict:
      self.amp_discriminator.load_state_dict(
        loaded_dict["amp_discriminator_state_dict"],
        strict=strict,
      )
    if load_cfg is None or bool(load_cfg.get("amp_optimizer", False)):
      if "amp_optimizer_state_dict" in loaded_dict:
        self.amp_optimizer.load_state_dict(loaded_dict["amp_optimizer_state_dict"])
    self._broadcast_amp_state()
    return infos

  def _broadcast_amp_state(self) -> None:
    if not self.amp_sync_distributed:
      return
    for tensor in self.amp_discriminator.state_dict().values():
      if isinstance(tensor, torch.Tensor):
        torch.distributed.broadcast(tensor, src=0)

  def _reduce_amp_gradients(self) -> None:
    if not self.amp_sync_distributed:
      return
    for parameter in self.amp_discriminator.parameters():
      if parameter.grad is not None:
        torch.distributed.all_reduce(parameter.grad)
        parameter.grad.div_(self.gpu_world_size)

  def _export_policy_with_metadata(self, checkpoint_path: str) -> None:
    policy_path = os.path.dirname(checkpoint_path)
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    run_name = os.path.basename(os.path.normpath(self.logger.log_dir or policy_path))
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, run_name)
    metadata["depth_input_shape"] = list(self.alg.actor.depth_shape)
    metadata["depth_input_encoding"] = "float32 normalized [0,1]; uint8 history / 255"
    metadata["depth_processing_profile"] = "optical_z_maxcrop18_reset_v2"
    term = self.env.unwrapped.observation_manager.get_term_cfg("camera", "front_depth")
    count = term.params["frame_history_length"]
    stride = term.params["history_skip_frames"]
    metadata["depth_sampled_ages"] = list(range((count - 1) * stride, -1, -stride))
    attach_metadata_to_onnx(onnx_path, metadata)
    if self.cfg.get("upload_model", False):
      self.logger.save_model(onnx_path, self.current_learning_iteration)
