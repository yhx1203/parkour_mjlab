"""CReF task configuration.

This module provides a factory function to create a base depth-conditioned
parkour locomotion task config. Robot-specific configurations call the factory
and customize sensors, assets, and reward parameters as needed.
"""

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from src.tasks.cref import mdp
from src.tasks.cref.mdp import TerrainAwareVelocityCommandCfg
from src.tasks.cref.terrains import CREF_TERRAINS_CFG


def make_cref_env_cfg() -> ManagerBasedRlEnvCfg:
    """Create the base depth-conditioned CReF configuration."""

    # Control every actuated G1 joint, including the waist, shoulders, elbows,
    # and wrists.  The original CReF setup only exposed the leg joints here.
    controlled_joint_names = (".*",)

    ##
    # Sensors
    ##

    terrain_scan = RayCastSensorCfg(
        name="terrain_scan",
        frame=ObjRef(type="body", name="", entity="robot"),  # Set per-robot.
        ray_alignment="yaw",
        pattern=GridPatternCfg(size=(2.4, 1.4), resolution=0.05),
        max_distance=6.0,
        exclude_parent_body=True,
        include_geom_groups=(0, 1, 2),
        debug_vis=True,
        viz=RayCastSensorCfg.VizCfg(show_normals=True),
    )

    ##
    # Observations
    ##

    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
            noise=Unoise(n_min=-0.2, n_max=0.2),
        ),
        "projected_gravity": ObservationTermCfg(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        ),
        "command": ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=controlled_joint_names)
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=controlled_joint_names)
            },
            noise=Unoise(n_min=-1.5, n_max=1.5),
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    critic_terms = {
        **actor_terms,
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
            noise=Unoise(n_min=-0.5, n_max=0.5),
        ),
        "height_scan": ObservationTermCfg(
            func=envs_mdp.height_scan,
            params={"sensor_name": "terrain_scan"},
            scale=1 / terrain_scan.max_distance,
        ),
        "foot_height": ObservationTermCfg(
            func=mdp.foot_height,
            params={
                "asset_cfg": SceneEntityCfg("robot", site_names=())
            },  # Set per-robot.
        ),
        "foot_air_time": ObservationTermCfg(
            func=mdp.foot_air_time,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact": ObservationTermCfg(
            func=mdp.foot_contact,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=mdp.foot_contact_forces,
            params={"sensor_name": "feet_ground_contact"},
        ),
    }

    observations = {
        "actor": ObservationGroupCfg(
            terms=actor_terms,
            concatenate_terms=True,
            enable_corruption=True,
            history_length=1,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms,
            concatenate_terms=True,
            enable_corruption=False,
            history_length=1,
        ),
        "estimator_target": ObservationGroupCfg(
            terms={
                "base_lin_vel": ObservationTermCfg(
                    func=mdp.builtin_sensor,
                    params={"sensor_name": "robot/imu_lin_vel"},
                ),
            },
            concatenate_terms=True,
            enable_corruption=False,
            history_length=1,
        ),
    }

    ##
    # Metrics
    ##

    metrics = {
        "mean_action_acc": MetricsTermCfg(
            func=mdp.mean_action_acc,
        ),
    }

    ##
    # Actions
    ##

    actions: dict[str, ActionTermCfg] = {
        "joint_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=controlled_joint_names,
            scale=0.25,  # Override per-robot.
            use_default_offset=True,
        ),
    }

    ##
    # Commands
    ##

    commands: dict[str, CommandTermCfg] = {
        "twist": TerrainAwareVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(3.0, 8.0),
            rel_standing_envs=0.10,
            heading_command=True,
            heading_control_stiffness=1.2,
            debug_vis=True,
            flat_yaw_probabilities=(0.20, 0.40, 0.40),
            obstacle_yaw_probabilities=(1.00, 0.00, 0.00),
            gentle_ang_vel_z=(-0.30, 0.30),
            full_turning_ang_vel_z=(0.30, 0.80),
            ranges=TerrainAwareVelocityCommandCfg.Ranges(
                lin_vel_x=(0.10, 0.75),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-1.0, 1.0),
                heading=(0.0, 0.0),
            ),
        )
    }

    ##
    # Events
    ##

    events = {
        "reset_base": EventTermCfg(
            func=mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.15, 0.15),
                    "z": (0.0, 0.0),
                    # Keep the depth camera facing the terrain progression direction.
                    # Small yaw noise preserves robustness without turning the obstacle
                    # into a side/rear perception problem at reset.
                    "yaw": (-0.12, 0.12),
                },
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.0, 0.0),
                "velocity_range": (-0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "push_robot": EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(6.0, 8.0),
            params={
                "velocity_range": {
                    "x": (-0.25, 0.25),
                    "y": (-0.20, 0.20),
                    "z": (-0.20, 0.20),
                    "roll": (-0.25, 0.25),
                    "pitch": (-0.25, 0.25),
                    "yaw": (-0.25, 0.25),
                },
            },
        ),
        "foot_friction": EventTermCfg(
            mode="startup",
            func=dr.geom_friction,
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per-robot.
                "operation": "abs",
                "ranges": (0.3, 1.6),
                "shared_random": True,  # All foot geoms share the same friction.
            },
        ),
        "encoder_bias": EventTermCfg(
            mode="startup",
            func=dr.encoder_bias,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "bias_range": (-0.015, 0.015),
            },
        ),
        "base_com": EventTermCfg(
            mode="startup",
            func=dr.body_com_offset,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
                "operation": "add",
                "ranges": {
                    0: (-0.05, 0.05),
                    1: (-0.05, 0.05),
                    2: (-0.05, 0.05),
                },
            },
        ),
    }

    ##
    # Rewards
    ##

    rewards = {
        "lin_vel_tracking": RewardTermCfg(
            func=mdp.track_linear_velocity,
            weight=2.5,
            params={
                "command_name": "twist",
                "sigma": 0.25,
                "low_speed_threshold": 0.1,
            },
        ),
        "ang_vel_tracking": RewardTermCfg(
            func=mdp.track_angular_velocity,
            weight=1.5,
            params={
                "command_name": "twist",
                "sigma": 0.25,
                "turning_only": True,
            },
        ),
        "commanded_stillness": RewardTermCfg(
            func=mdp.commanded_stillness,
            weight=-2.0,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "min_linear_speed": 0.12,
                "min_linear_speed_fraction": 0.5,
            },
        ),
        "stand_still": RewardTermCfg(
            func=mdp.stand_still,
            weight=-1.5,
            params={
                "command_name": "twist",
                "command_threshold": 0.1,
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=controlled_joint_names
                ),
            },
        ),
        "heading_alignment": RewardTermCfg(
            func=mdp.heading_alignment_reward,
            weight=1.0,
            params={"command_name": "twist", "sigma": 0.25},
        ),
        "orientation": RewardTermCfg(
            func=mdp.orientation_reward,
            weight=1.0,
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=())
            },  # Set per-robot.
        ),
        "feet_contact": RewardTermCfg(
            func=mdp.feet_contact_reward,
            weight=1.5,
            params={
                "sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "standing_threshold": 0.1,
            },
        ),
        "feet_y_distance": RewardTermCfg(
            func=mdp.feet_y_distance_reward,
            weight=0.1,
            params={
                "target_distance": 0.27,
                "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
            },
        ),
        "foothold_placement": RewardTermCfg(
            func=mdp.sampled_foothold_placement,
            weight=3.0,
            params={
                "contact_sensor_name": "feet_ground_contact",
                "terrain_sensor_name": "terrain_scan",
                "sole_sensor_names": ("left_sole_rays", "right_sole_rays"),
                "command_name": "twist",
                "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
                "foot_body_cfg": SceneEntityCfg(
                    "robot", body_names=()
                ),  # Set per-robot.
                # Contact events identify the physical swing foot. The target
                # is anchored at its last grounded pose, alternates after real
                # touchdown, and stays locked throughout long downhill flight.
                "gait_period": 1.0,
                "step_length_min": 0.20,
                "step_length_max": 0.40,
                # Keep each nominal target on the forward line through the
                # current swing foot; do not sample lateral direction noise.
                "direction_deviation": 0.0,
                "height_offset_min": -0.15,
                "height_offset_max": 0.15,
                "min_feet_distance": 0.10,
                "max_step_distance": 0.55,
                "max_step_height": 0.25,
                "min_forward_progress": 0.10,
                "min_swing_advance": 0.02,
                # The paper moves a free pillar under the sampled target. V8
                # projects that nominal sample onto the existing terrain.
                "terrain_snap_radius": 0.18,
                # Prefer the narrow corridor through the swing foot. Only when
                # it has no full-sole-safe point may a corner/tread target snap
                # sideways inside the wider fallback corridor.
                "max_lateral_deviation": 0.03,
                "fallback_lateral_deviation": 0.12,
                # The normal walking reach stays conservative. A longer reach
                # is enabled only after the normal, straight-ahead candidate
                # tier is empty, allowing the widest 0.50 m gap plus both edge
                # insets without weakening sole or edge safety.
                "max_gap_step_distance": 0.80,
                "foot_length": 0.20,
                "foot_width": 0.08,
                "edge_margin": 0.02,
                "foothold_height_tolerance": 0.02,
                # When a safe stair-sized height transition is visible ahead,
                # prefer the first changed-height tread over the current level.
                # The 0.22 m ceiling covers the 0.20 m stairs without treating
                # the >=0.25 m recessed gap floor as the next stair tread.
                "step_transition_height_threshold": 0.02,
                "max_preferred_step_height": 0.22,
                # Choose the nearest safe XY cell. Height is only a very small
                # tie breaker inside the selected tread; target z still comes
                # directly from that terrain-scan cell.
                "terrain_height_cost_scale": 0.01,
                "distance_scale": 0.18,
                # Preserve the exponential shaping through 15 cm, taper it
                # smoothly over the next 5 cm, and reject landings >= 20 cm
                # from the selected foothold.
                "full_reward_distance": 0.15,
                "max_reward_distance": 0.20,
                "touchdown_tilt_sigma": 0.35,
                # Actual touchdown credit is smoothly gated by whole-sole
                # coverage and the least-supported sole edge.
                "ray_origin_height": 0.01,
                "support_tolerance": 0.01,
                "support_sigma": 0.02,
                "command_threshold": 0.08,
            },
        ),
        "swing_clearance": RewardTermCfg(
            func=mdp.swing_foot_clearance,
            weight=-0.5,
            params={
                "contact_sensor_name": "feet_ground_contact",
                "command_name": "twist",
                "flat_clearance": 0.04,
                "foothold_margin": 0.04,
                # With alternating stair ascent, the same foot moves from
                # tread n-1 to n+1 and may need to clear two 0.20 m risers,
                # plus the configured 0.04 m foothold margin.
                "max_clearance": 0.46,
                "sigma": 0.06,
                # Flat and descending swings need only a small natural arc:
                # start penalizing clearance above 8 cm. Genuine step-ups use
                # their terrain-relative target plus 6 cm of extra headroom.
                "flat_max_clearance": 0.08,
                "step_up_overshoot_margin": 0.06,
                "overshoot_sigma": 0.06,
                # Flat, descending, level-gap, and missing-target swings all
                # ramp to 4 cm. Only a valid upward target more than 2 cm above
                # liftoff receives the longer terrain-relative ramp.
                "flat_rise_time_s": 0.15,
                "step_up_height_threshold": 0.02,
                "step_up_rise_time_s": 0.5,
                "command_threshold": 0.08,
                "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
            },
        ),
        "landing_foot_quality": RewardTermCfg(
            func=mdp.landing_foot_quality,
            weight=-2.0,
            params={
                "contact_sensor_name": "feet_ground_contact",
                "sole_sensor_names": ("left_sole_rays", "right_sole_rays"),
                "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
                "ray_origin_height": 0.01,
                "landing_window_s": 0.20,
                "min_air_time_s": 0.08,
                "support_tolerance": 0.01,
                "support_sigma": 0.02,
                "flat_tolerance_deg": 5.0,
                "flat_scale_deg": 15.0,
                "flat_weight": 0.5,
                "edge_weight": 0.5,
                "minimum_support_coverage": 0.8,
                "bad_tilt_deg": 10.0,
                "force_threshold": 1.0,
            },
        ),
        "base_height": RewardTermCfg(
            func=mdp.base_height_reward,
            weight=0.8,
            params={
                "sensor_name": "feet_ground_contact",
                "target_height": 0.78,
                "support_force_threshold": 1.0,
                "base_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
                "foot_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
            },
        ),
        "lin_vel_z": RewardTermCfg(
            func=mdp.lin_vel_z_l2,
            weight=-0.3,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "ang_vel_xy": RewardTermCfg(
            func=mdp.ang_vel_xy_l2,
            weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot")},
        ),
        "joint_velocity": RewardTermCfg(
            func=mdp.joint_velocity_l2,
            weight=-1.0e-3,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01),
        "feet_air_time": RewardTermCfg(
            func=mdp.feet_air_time_table,
            weight=-2.5,
            params={"sensor_name": "feet_ground_contact", "min_air_time": 0.35},
        ),
        "foot_slip": RewardTermCfg(
            func=mdp.foot_slip_table,
            weight=-0.2,
            params={
                "sensor_name": "feet_ground_contact",
                "force_threshold": 5.0,
                "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
            },
        ),
        "foot_impact_vel": RewardTermCfg(
            func=mdp.foot_impact_vel,
            weight=-1.5,
            params={
                "sensor_name": "feet_ground_contact",
                "threshold": 0.5,
                "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
            },
        ),
        "dof_position_limits": RewardTermCfg(
            func=mdp.joint_pos_limits,
            weight=-10.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
        ),
        "dof_velocity_limits": RewardTermCfg(
            func=mdp.dof_velocity_limits,
            weight=-0.6,
            params={
                "max_velocity": 20.0,
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
            },
        ),
        "joint_coordination": RewardTermCfg(
            func=mdp.joint_coordination_rel,
            weight=-0.2,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "coord_joints": [
                    ["left_hip_pitch_joint", "right_shoulder_pitch_joint"],
                    ["right_hip_pitch_joint", "left_shoulder_pitch_joint"],
                ],
                "coord_signs": [[1.0, 1.0], [1.0, 1.0]],
            },
        ),
        "joint_deviation_arms": RewardTermCfg(
            func=mdp.joint_deviation_l1,
            weight=-0.3,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(
                        ".*_shoulder_.*_joint",
                        ".*_elbow_joint",
                        ".*_wrist_.*",
                    ),
                )
            },
        ),
        "joint_deviation_waists": RewardTermCfg(
            func=mdp.joint_deviation_l1,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist.*")},
        ),
        "hip_pos": RewardTermCfg(
            func=mdp.joint_deviation_l2,
            weight=-7.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    joint_names=(".*_hip_roll_joint", ".*_hip_yaw_joint"),
                )
            },
        ),
        "ankle_pos": RewardTermCfg(
            func=mdp.joint_deviation_l2,
            weight=-10.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=(".*_ankle_roll_joint",)
                )
            },
        ),
        "stumble": RewardTermCfg(
            func=mdp.stumble,
            weight=-10.0,
            params={"sensor_name": "feet_ground_contact", "ratio": 5.0},
        ),
    }

    ##
    # Terminations
    ##

    terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=mdp.bad_orientation,
            params={"limit_angle": math.radians(70.0)},
        ),
    }

    ##
    # Curriculum
    ##

    curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=mdp.terrain_levels_vel,
            params={
                "command_name": "twist",
                "move_up_terrain_fraction": 0.65,
                "move_up_command_fraction": 0.85,
                "move_down_command_fraction": 0.35,
                "move_down_terrain_fraction": 0.35,
            },
        ),
        "terrain_flat_level": CurriculumTermCfg(
            func=mdp.terrain_curriculum_stat,
            params={"stat_name": "flat_level"},
        ),
        "terrain_stairs_up_level": CurriculumTermCfg(
            func=mdp.terrain_curriculum_stat,
            params={"stat_name": "stairs_up_level"},
        ),
        "terrain_stairs_down_level": CurriculumTermCfg(
            func=mdp.terrain_curriculum_stat,
            params={"stat_name": "stairs_down_level"},
        ),
        "terrain_hf_gaps_level": CurriculumTermCfg(
            func=mdp.terrain_curriculum_stat,
            params={"stat_name": "hf_gaps_level"},
        ),
        "command_vel": CurriculumTermCfg(
            func=mdp.commands_vel,
            params={
                "command_name": "twist",
                "velocity_stages": [
                    {
                        "step": 0,
                        "lin_vel_x": (0.4, 0.8),
                        "lin_vel_y": (0.0, 0.0),
                        "ang_vel_z": (-0.8, 0.8),
                    },
                    {
                        "step": 10000 * 24,
                        "lin_vel_x": (0.4, 0.8),
                        "lin_vel_y": (0.0, 0.0),
                        "ang_vel_z": (-0.8, 0.8),
                    },
                ],
            },
        ),
    }

    ##
    # Assemble and return
    ##

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(
                terrain_type="generator",
                terrain_generator=replace(CREF_TERRAINS_CFG),
                max_init_terrain_level=3,
            ),
            sensors=(terrain_scan,),
            num_envs=1,
            extent=2.0,
        ),
        observations=observations,
        actions=actions,
        commands=commands,
        events=events,
        rewards=rewards,
        terminations=terminations,
        curriculum=curriculum,
        metrics=metrics,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="",  # Set per-robot.
            distance=3.0,
            elevation=-5.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(
            nconmax=35,
            njmax=1500,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=10,
                ls_iterations=20,
            ),
        ),
        decimation=4,
        episode_length_s=20.0,
    )
