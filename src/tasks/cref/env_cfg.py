"""Unitree G1 CReF environment configuration."""

from copy import deepcopy
from dataclasses import fields

from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from .constants import AMP_JOINT_NAMES, make_home_keyframe
from .mdp.camera import delayed_head_depth
from .mdp.foothold_reward import FootholdPositionRewardCfg, position_foothold_placement
from .mdp.shoulder_rewards import shoulder_roll_inward_penalty
from .mdp.velocity_command import CReFVelocityCommandCfg
from .sensors import HeadCameraCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.sensor import (
    CameraSensorCfg,
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RayCastSensorCfg,
)

from src.assets.robots.unitree_g1.g1 import get_g1_robot_cfg
from src.tasks.cref import mdp
from src.tasks.cref.mdp import UniformVelocityCommandCfg
from src.tasks.cref.env_defaults import make_cref_env_cfg
from src.tasks.cref.sensors import SoleGridPatternCfg


def unitree_g1_cref_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the G1 CReF environment configuration."""
    cfg = make_cref_env_cfg()

    cfg.scene.num_envs = 1 if play else 4096
    cfg.sim.mujoco.ccd_iterations = 500
    cfg.sim.contact_sensor_maxmatch = 500
    cfg.sim.nconmax = 48

    cfg.scene.entities = {"robot": get_g1_robot_cfg()}

    # Attach the privileged terrain scan to the pelvis for yaw-aligned local maps.
    for sensor in cfg.scene.sensors or ():
        if sensor.name == "terrain_scan":
            assert isinstance(sensor, RayCastSensorCfg)
            sensor.frame.name = "pelvis"
            # The terrain scan is a privileged signal. Keep it available to the
            # reward/critic, but do not draw the dense hit-normal arrows in play by
            # default; they obscure foothold debug markers.
            sensor.debug_vis = False
            sensor.viz.show_normals = False

    site_names = ("left_foot", "right_foot")
    feet_body_names = ("left_ankle_roll_link", "right_ankle_roll_link")
    geom_names = tuple(
        f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
    )

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
        history_length=4,
    )

    sole_ray_sensors = tuple(
        RayCastSensorCfg(
            name=f"{side}_sole_rays",
            frame=ObjRef(type="site", name=f"{side}_foot", entity="robot"),
            ray_alignment="base",
            pattern=SoleGridPatternCfg(
                # The collision sole spans about 0.206 x 0.073 m. Use a
                # lattice-aligned envelope so the toe, heel, and side edges are
                # all included by the 2 cm ray grid.
                size=(0.20, 0.08),
                resolution=0.02,
                direction=(0.0, 0.0, -1.0),
                origin_height=0.01,
            ),
            max_distance=0.10,
            exclude_parent_body=True,
            include_geom_groups=(0, 1),
            # Keep the foothold teacher markers readable in play mode.
            debug_vis=False,
            viz=RayCastSensorCfg.VizCfg(
                show_rays=True,
                show_normals=False,
                hit_sphere_radius=0.15,
            ),
        )
        for side in ("left", "right")
    )

    # D435-style forward depth camera mounted below the chest plate. MuJoCo
    # cameras look along local -Z; this quaternion points the optical axis
    # forward with roughly 50 deg downward pitch.
    depth_cam = CameraSensorCfg(
        name="front_depth",
        parent_body="robot/torso_link",
        pos=(0.10, 0.0, 0.10),
        quat=(0.9396926, 0.0, -0.3420201, 0.0),
        fovy=58.0,
        width=64,
        height=48,
        data_types=("depth",),
        enabled_geom_groups=(0, 1, 2),
        use_shadows=False,
        use_textures=False,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        feet_ground_cfg,
        *sole_ray_sensors,
        depth_cam,
    )

    if (
        cfg.scene.terrain is not None
        and cfg.scene.terrain.terrain_generator is not None
    ):
        cfg.scene.terrain.terrain_generator.curriculum = True

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = G1_ACTION_SCALE

    cfg.viewer.body_name = "torso_link"

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.viz.z_offset = 1.15

    # Actor gets proprioception plus raw forward depth. The critic keeps privileged
    # local height scan and foot state, matching the asymmetric CReF setup.
    cfg.observations["camera"] = ObservationGroupCfg(
        terms={
            "front_depth": ObservationTermCfg(
                func=mdp.camera_depth,
                params={"sensor_name": depth_cam.name, "cutoff_distance": 3.0},
            ),
        },
        concatenate_terms=True,
        concatenate_dim=0,
        enable_corruption=False,
        history_length=1,
    )
    cfg.observations["critic"].terms["foot_height"].params[
        "asset_cfg"
    ].site_names = site_names

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
    cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

    cfg.rewards["orientation"].params["asset_cfg"].body_names = ("torso_link",)
    cfg.rewards["feet_y_distance"].params["asset_cfg"].site_names = site_names
    for reward_name in (
        "foothold_placement",
        "swing_clearance",
    ):
        cfg.rewards[reward_name].params["asset_cfg"].site_names = site_names
    cfg.rewards["foothold_placement"].params[
        "foot_body_cfg"
    ].body_names = feet_body_names
    cfg.rewards["landing_foot_quality"].params[
        "asset_cfg"
    ].body_names = feet_body_names
    cfg.rewards["base_height"].params["base_cfg"].body_names = ("torso_link",)
    cfg.rewards["base_height"].params["foot_cfg"].site_names = site_names
    cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
    cfg.rewards["foot_impact_vel"].params["asset_cfg"].site_names = site_names

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}
        cfg.events["randomize_terrain"] = EventTermCfg(
            func=envs_mdp.randomize_terrain,
            mode="reset",
            params={},
        )

        if (
            cfg.scene.terrain is not None
            and cfg.scene.terrain.terrain_generator is not None
        ):
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5
            cfg.scene.terrain.terrain_generator.border_width = 10.0

        twist_cmd.ranges.lin_vel_x = (0.20, 0.95)
        twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
        twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

    cfg.scene.entities["robot"].init_state = make_home_keyframe()
    cfg.scene.sensors = tuple(
        HeadCameraCfg(
            name="front_depth",
            **({"position_error": 0.0, "angle_error_rpy": (0.0, 0.0, 0.0)} if play else {}),
        ) if sensor.name == "front_depth" else sensor
        for sensor in cfg.scene.sensors or ()
    )
    cfg.observations["camera"] = ObservationGroupCfg(
        terms={"front_depth": ObservationTermCfg(
            func=delayed_head_depth,
            params={"sensor_name": "front_depth", "delayed_frame_ranges": (0, 1),
                    "frame_history_length": 8, "history_skip_frames": 5},
        )},
        concatenate_terms=True, concatenate_dim=0,
        enable_corruption=False, history_length=1,
    )
    joint_cfg = SceneEntityCfg("robot", joint_names=AMP_JOINT_NAMES, preserve_order=True)
    cfg.observations["amp"] = ObservationGroupCfg(
        terms={
            "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity, history_length=37),
            "joint_pos_rel": ObservationTermCfg(func=envs_mdp.joint_pos_rel,
                params={"asset_cfg": joint_cfg}, history_length=37),
            "joint_vel": ObservationTermCfg(func=envs_mdp.joint_vel_rel,
                params={"asset_cfg": joint_cfg}, scale=0.05, history_length=37),
            "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel, history_length=37),
            "base_ang_vel": ObservationTermCfg(func=envs_mdp.base_ang_vel, history_length=37),
        }, concatenate_terms=True, enable_corruption=False,
    )
    cfg.rewards.pop("joint_coordination")
    foothold = cfg.rewards["foothold_placement"]
    foothold.func = position_foothold_placement
    foothold.params["position_cfg"] = FootholdPositionRewardCfg()
    foothold.weight = 10.0
    cfg.rewards["shoulder_roll_inward"] = RewardTermCfg(
        func=shoulder_roll_inward_penalty, weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot",
                joint_names=("left_shoulder_roll_joint", "right_shoulder_roll_joint"),
                preserve_order=True),
            "min_outward_angle": 0.10, "angle_scale": 0.20,
        },
    )
    if play:
        cfg.sim.nconmax = 128
    base = cfg.commands["twist"]
    command = CReFVelocityCommandCfg(
        **{field.name: getattr(base, field.name) for field in fields(base)}
    )
    command.ranges.lin_vel_x = (0.0, 0.8)
    cfg.commands["twist"] = command
    cfg.curriculum.pop("command_vel", None)
    return deepcopy(cfg)
