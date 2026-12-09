"""RL configuration for the Unitree G1 CReF task."""

from copy import deepcopy
from dataclasses import dataclass, field
from src import SRC_PATH
from src.rl.runner import SwanLabRunnerCfg
from ...constants import AMP_JOINT_NAMES, AMP_DEFAULT_JOINT_POS

from mjlab.rl import (
  RslRlModelCfg,
  RslRlPpoAlgorithmCfg,
)

_CREF_ACTOR_CFG = {
  "token_dim": 128,
  "attention_heads": 4,
  "estimator_hidden_dim": 128,
  "estimator_num_layers": 1,
  "recurrent_hidden_dim": 256,
  "recurrent_num_layers": 1,
  "depth_range": 2.5,
  "proprio_group": "actor",
  "depth_group": "camera",
  "depth_shape": (8, 18, 32),
  "estimator_target_group": "estimator_target",
  "output_channels": [32, 64, 128],
  "kernel_size": [5, 3, 3],
  "stride": [2, 2, 2],
  "padding": 1,
  "activation": "elu",
}
_CREF_ACTOR_CLS = "src.tasks.cref.rl.cref_model:CReFActorModel"
_CREF_PPO_CLS = "src.tasks.cref.rl.ppo:CReFPPO"


@dataclass
class CReFRunnerCfg(SwanLabRunnerCfg):
  """Recurrent CReF PPO with strided, balanced Wasabi AMP."""
  seed: int = 42
  num_steps_per_env: int = 24
  max_iterations: int = 20000
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {"actor": ("actor", "camera"), "critic": ("critic",)}
  )
  save_interval: int = 2000
  experiment_name: str = "g1_cref"
  run_name: str = ""
  """Label appended to the timestamped training directory and SwanLab run name."""
  swanlab_project: str = "g1_cref"
  upload_model: bool = False
  """Upload checkpoints and ONNX to SwanLab; local saving is always enabled."""
  resume: bool = False
  load_run: str = ".*"
  load_checkpoint: str = "model_.*.pt"
  clip_actions: float | None = None
  class_name: str = "OnPolicyRunner"
  actor: RslRlModelCfg = field(default_factory=lambda: RslRlModelCfg(
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                      "std_type": "scalar"}
  ))
  critic: RslRlModelCfg = field(default_factory=RslRlModelCfg)
  algorithm: RslRlPpoAlgorithmCfg = field(default_factory=RslRlPpoAlgorithmCfg)
  amp_motion_files: tuple[str, ...] = (
    str(SRC_PATH / "assets/motions/g1/parkour_motion_without_run_pelvis_no_high_step.npz"),
  )
  amp_motion_joint_names: tuple[str, ...] = AMP_JOINT_NAMES
  amp_default_joint_pos: tuple[float, ...] = AMP_DEFAULT_JOINT_POS
  amp_history_stride: int = 4
  amp_sampling_group_weights: dict[str, float] = field(
    default_factory=lambda: {"flat": 0.40, "stairs_up": 0.40, "stairs_down": 0.20}
  )
  amp_sampling_group_manifest: str = str(
    SRC_PATH / "assets/motions/g1/parkour_motion_without_run_pelvis_no_high_step.groups.json"
  )
  amp_history_length: int = 10
  amp_velocity_scale: float = 0.05
  amp_symmetric_augmentation: bool = True
  amp_motion_max_transition_speed: float | None = 5.0
  amp_reward_coef: float = 0.5
  amp_discr_hidden_dims: tuple[int, ...] = (1024, 512)
  amp_discr_learning_rate: float = 1.0e-4
  amp_discr_betas: tuple[float, float] = (0.9, 0.999)
  amp_discr_weight_decay: float = 3.0e-4
  amp_discr_head_weight_decay: float = 0.04
  amp_grad_penalty_coef: float = 5.0
  amp_sync_distributed: bool = True


def unitree_g1_cref_ppo_runner_cfg() -> CReFRunnerCfg:
  """Create the PPO configuration for G1 CReF traversal."""
  return CReFRunnerCfg(
    resume=False,
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      cnn_cfg=deepcopy(_CREF_ACTOR_CFG),
      class_name=_CREF_ACTOR_CLS,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      class_name=_CREF_PPO_CLS,
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.008,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    obs_groups={
      "actor": ("actor", "camera"),
      "critic": ("critic",),
    },
    experiment_name="g1_cref",
    save_interval=2000,
    num_steps_per_env=24,
    max_iterations=20000,
  )
