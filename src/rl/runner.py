"""Shared experiment logging for the project's MJLab tasks."""

import logging
from dataclasses import dataclass
from typing import Literal

from mjlab.rl import MjlabOnPolicyRunner, RslRlOnPolicyRunnerCfg

from .swanlab_logger import TrainingLogger


@dataclass
class SwanLabRunnerCfg(RslRlOnPolicyRunnerCfg):
    logger: Literal["swanlab", "tensorboard", "wandb"] = "swanlab"
    swanlab_project: str = "mjlab"
    swanlab_workspace: str | None = None
    swanlab_mode: Literal["online", "offline", "local", "disabled"] = "online"
    swanlab_tags: tuple[str, ...] = ()


class ProjectOnPolicyRunner(MjlabOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        self.logger = TrainingLogger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=env.cfg,
            num_envs=env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
        )

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        try:
            self._learn(num_learning_iterations, init_at_random_ep_len)
        except BaseException as error:
            try:
                self.logger.stop_logging_writer(error)
            except Exception:
                logging.exception("Failed to finish experiment logging after a training error")
            raise
        self.logger.stop_logging_writer()

    def _learn(self, num_learning_iterations, init_at_random_ep_len):
        super().learn(num_learning_iterations, init_at_random_ep_len)
