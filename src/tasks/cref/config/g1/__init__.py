"""Register independent CReF training and play tasks."""

from mjlab.tasks.registry import register_mjlab_task

from src.tasks.cref.rl import CReFOnPolicyRunner
from src.tasks.cref.env_cfg import unitree_g1_cref_env_cfg
from .rl_cfg import unitree_g1_cref_ppo_runner_cfg

for task_id, play in (("Unitree-G1-CReF", False), ("Unitree-G1-CReF-Play", True)):
    register_mjlab_task(
        task_id=task_id,
        env_cfg=unitree_g1_cref_env_cfg(play=play),
        play_env_cfg=unitree_g1_cref_env_cfg(play=True),
        rl_cfg=unitree_g1_cref_ppo_runner_cfg(),
        runner_cls=CReFOnPolicyRunner,
    )
