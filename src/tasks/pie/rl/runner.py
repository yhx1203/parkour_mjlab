"""Runner and ONNX export support for PIE."""

import os

import wandb

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata

from src.rl.runner import ProjectOnPolicyRunner
from src.sensors import cref_depth


class PIEOnPolicyRunner(ProjectOnPolicyRunner):
    env: RslRlVecEnvWrapper

    def export_policy_to_onnx(self, path, filename="policy.onnx", verbose=False):
        super().export_policy_to_onnx(path, filename, verbose)
        run = wandb.run if self.cfg.get("logger") == "wandb" else None
        run_name = run.name if run else os.path.basename(os.path.abspath(path))
        metadata = get_base_metadata(self.env.unwrapped, run_name)
        metadata["depth_processing_profile"] = cref_depth.PROFILE
        metadata["depth_input_encoding"] = (
            "float32 normalized [0,1]; uint8 history / 255"
        )
        metadata["depth_sampled_ages"] = list(cref_depth.FRAME_AGES)
        attach_metadata_to_onnx(os.path.join(path, filename), metadata)

    def save(self, path: str, infos=None):
        super().save(path, infos)
        policy_path = os.path.dirname(path)
        self.export_policy_to_onnx(policy_path)
        if self.cfg.get("logger") == "wandb" and wandb.run:
            wandb.save(os.path.join(policy_path, "policy.onnx"), base_path=policy_path)
        elif self.cfg.get("logger") == "swanlab" and self.cfg["upload_model"]:
            self.logger.save_model(
                os.path.join(policy_path, "policy.onnx"), self.current_learning_iteration
            )
