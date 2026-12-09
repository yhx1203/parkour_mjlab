"""MJLab robot configurations for the two local G1 models."""

from pathlib import Path

import mujoco
from mjlab.asset_zoo.robots import get_g1_robot_cfg as get_mjlab_g1_robot_cfg
from mjlab.entity import EntityCfg
from mjlab.utils.os import update_assets

_XML_DIR = Path(__file__).resolve().parent / "xmls"


def _load_spec(filename: str) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(_XML_DIR / filename))
    assets: dict[str, bytes] = {}
    update_assets(assets, _XML_DIR / "assets", spec.meshdir)
    spec.assets = assets
    return spec


def get_g1_spec() -> mujoco.MjSpec:
    return _load_spec("g1.xml")


def get_g1_sphere_spec() -> mujoco.MjSpec:
    return _load_spec("g1_sphere.xml")


def get_g1_robot_cfg() -> EntityCfg:
    """G1 with the capsule hand collisions used by CReF."""
    cfg = get_mjlab_g1_robot_cfg()
    cfg.spec_fn = get_g1_spec
    return cfg


def get_g1_sphere_robot_cfg() -> EntityCfg:
    """G1 with the hemisphere hand collisions used by PHP."""
    cfg = get_mjlab_g1_robot_cfg()
    cfg.spec_fn = get_g1_sphere_spec
    return cfg
