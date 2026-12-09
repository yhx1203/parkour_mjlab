"""Register one PHP teacher per skill bundle."""

from src.rl.runner import ProjectOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task

from ...dataset import BUNDLES
from .env_cfg import php_teacher_env_cfg
from .rl_cfg import php_teacher_runner_cfg
from .student_env_cfg import php_student_env_cfg
from .student_rl_cfg import php_student_runner_cfg
from ...rl import PhpStudentRunner

for skill in BUNDLES:
    register_mjlab_task(
        task_id=f"Unitree-G1-PHP-{skill}-Teacher",
        env_cfg=php_teacher_env_cfg(skill),
        play_env_cfg=php_teacher_env_cfg(skill, play=True),
        rl_cfg=php_teacher_runner_cfg(skill),
        runner_cls=ProjectOnPolicyRunner,
    )

for legacy in (False, True):
    register_mjlab_task(
        task_id="Unitree-G1-PHP-Student" + ("-LegacyDepth" if legacy else ""),
        env_cfg=php_student_env_cfg(legacy_depth=legacy),
        play_env_cfg=php_student_env_cfg(play=True, legacy_depth=legacy),
        rl_cfg=php_student_runner_cfg(),
        runner_cls=PhpStudentRunner,
    )
