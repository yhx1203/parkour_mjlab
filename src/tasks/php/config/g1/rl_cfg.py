from dataclasses import fields

from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg

from src.rl.runner import SwanLabRunnerCfg


def php_teacher_runner_cfg(skill="High-Climb"):
    tracking = unitree_g1_tracking_ppo_runner_cfg()
    cfg = SwanLabRunnerCfg(
        **{f.name: getattr(tracking, f.name) for f in fields(tracking) if f.name != "logger"},
        swanlab_project="php-teachers",
    )
    cfg.actor.obs_normalization = cfg.critic.obs_normalization = False
    cfg.experiment_name = "g1_php_" + skill.lower().replace("-", "_") + "_teacher"
    cfg.max_iterations = 20_000
    cfg.upload_model = False
    return cfg
