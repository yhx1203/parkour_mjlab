"""Terrain presets for depth-conditioned CReF locomotion."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains import (
    BoxFlatTerrainCfg,
    BoxInvertedPyramidStairsTerrainCfg,
    BoxPyramidStairsTerrainCfg,
)
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeneratorCfg,
    TerrainGeometry,
    TerrainOutput,
)
from mjlab.terrains.utils import make_border
from mjlab.utils.color import brand_ramp, darken_rgba


_GRAY = (0.45, 0.45, 0.45, 1.0)
_DARK = (0.18, 0.18, 0.18, 1.0)
_BLUE = (0.20, 0.42, 0.85, 1.0)
_GREEN = (0.20, 0.70, 0.42, 1.0)
_MUJOCO_BLUE = (0.20, 0.45, 0.95)


@dataclass(kw_only=True)
class BoxGapTerrainCfg(SubTerrainCfg):
    """Repeated short trenches along the forward axis.

    The terrain is a sequence of top platforms at z=0 separated by recessed
    trench floors. The center platform is always present so the robot spawns on
    support and then encounters gaps as it walks forward or backward.
    """

    gap_width_range: tuple[float, float] = (0.10, 0.45)
    platform_length_range: tuple[float, float] = (0.85, 0.55)
    gap_depth_range: tuple[float, float] = (0.25, 0.70)
    border_width: float = 0.25

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng

        body = spec.body("terrain")
        geometries: list[TerrainGeometry] = []

        gap_width = self.gap_width_range[0] + difficulty * (
            self.gap_width_range[1] - self.gap_width_range[0]
        )
        platform_length = self.platform_length_range[0] + difficulty * (
            self.platform_length_range[1] - self.platform_length_range[0]
        )
        gap_depth = self.gap_depth_range[0] + difficulty * (
            self.gap_depth_range[1] - self.gap_depth_range[0]
        )

        center_x = self.size[0] * 0.5
        center_y = self.size[1] * 0.5
        inner_x_min = self.border_width
        inner_x_max = self.size[0] - self.border_width
        inner_y = max(1.0e-6, self.size[1] - 2.0 * self.border_width)

        # Recessed trench floor. It keeps misses bounded while still making the
        # upper edge visible to the depth camera.
        floor_thickness = 0.05
        floor = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.size[0] * 0.5, self.size[1] * 0.5, floor_thickness * 0.5),
            pos=(center_x, center_y, -gap_depth - floor_thickness * 0.5),
        )
        geometries.append(TerrainGeometry(geom=floor, color=_DARK))

        period = platform_length + gap_width
        num_blocks = int(np.ceil((self.size[0] + period) / period))

        for k in range(-num_blocks, num_blocks + 1):
            block_center_x = center_x + k * period
            x_min = max(inner_x_min, block_center_x - platform_length * 0.5)
            x_max = min(inner_x_max, block_center_x + platform_length * 0.5)
            if x_max <= x_min:
                continue

            block_len = x_max - x_min
            block = body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=(block_len * 0.5, inner_y * 0.5, gap_depth * 0.5),
                pos=((x_min + x_max) * 0.5, center_y, -gap_depth * 0.5),
            )
            geometries.append(TerrainGeometry(geom=block, color=_BLUE))

        return TerrainOutput(
            origin=np.array([center_x, center_y, 0.0]),
            geometries=geometries,
        )


@dataclass(kw_only=True)
class BoxPlatformTerrainCfg(SubTerrainCfg):
    """Central step-up/step-down platform used for abrupt height transitions."""

    platform_height_range: tuple[float, float] = (0.05, 0.40)
    platform_size: tuple[float, float] = (3.0, 3.0)
    floor_depth: float = 0.05

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del rng

        body = spec.body("terrain")
        center = (self.size[0] * 0.5, self.size[1] * 0.5)
        height = self.platform_height_range[0] + difficulty * (
            self.platform_height_range[1] - self.platform_height_range[0]
        )

        floor = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.size[0] * 0.5, self.size[1] * 0.5, self.floor_depth * 0.5),
            pos=(center[0], center[1], -self.floor_depth * 0.5),
        )
        platform = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(
                self.platform_size[0] * 0.5,
                self.platform_size[1] * 0.5,
                height * 0.5,
            ),
            pos=(center[0], center[1], height * 0.5),
        )

        return TerrainOutput(
            origin=np.array([center[0], center[1], height]),
            geometries=[
                TerrainGeometry(geom=floor, color=_GRAY),
                TerrainGeometry(geom=platform, color=_GREEN),
            ],
        )


@dataclass(kw_only=True)
class LevelCenterNestedRingsTerrainCfg(SubTerrainCfg):
    """Nested gaps with the spawn platform level with the adjacent ground."""

    num_rings: int = 5
    ring_width_range: tuple[float, float] = (0.5, 0.5)
    gap_range: tuple[float, float] = (0.1, 0.5)
    height_range: tuple[float, float] = (0.0, 0.025)
    platform_width: float = 2.0
    border_width: float = 0.25
    floor_depth: float = 2.0

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        body = spec.body("terrain")
        geometries: list[TerrainGeometry] = []

        difficulty = float(np.clip(difficulty, 0.0, 1.0))
        h_scale = 1.0 + difficulty * 0.5
        w_min, w_max = self.ring_width_range
        ring_width = w_max - difficulty * (w_max - w_min)
        gap_min, gap_max = self.gap_range
        gap = gap_min + difficulty * (gap_max - gap_min)

        border_rgba = darken_rgba(brand_ramp(_MUJOCO_BLUE, 0.0), 0.85)
        if self.border_width > 0.0:
            border_h = 0.0
            border_center = (
                0.5 * self.size[0],
                0.5 * self.size[1],
                (border_h - self.floor_depth) / 2,
            )
            border_boxes = make_border(
                body,
                self.size,
                (
                    self.size[0] - 2 * self.border_width,
                    self.size[1] - 2 * self.border_width,
                ),
                border_h + self.floor_depth,
                border_center,
            )
            for border_geom in border_boxes:
                geometries.append(TerrainGeometry(geom=border_geom, color=border_rgba))

        floor_h = 0.1
        floor_geom = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(self.size[0] / 2, self.size[1] / 2, floor_h / 2),
            pos=(self.size[0] / 2, self.size[1] / 2, -self.floor_depth - floor_h / 2),
        )
        geometries.append(TerrainGeometry(geom=floor_geom, color=(0.1, 0.1, 0.1, 1.0)))

        terrain_center = [0.5 * self.size[0], 0.5 * self.size[1], 0.0]
        terrain_size = (
            self.size[0] - 2 * self.border_width,
            self.size[1] - 2 * self.border_width,
        )
        current_outer_size = list(terrain_size)
        adjacent_ground_h = 0.0

        for k in range(self.num_rings):
            height = rng.uniform(self.height_range[0], self.height_range[1]) * h_scale
            color_position = k / max(self.num_rings - 1, 1)
            rgba = brand_ramp(_MUJOCO_BLUE, color_position)
            ring_outer_size = (current_outer_size[0], current_outer_size[1])

            if (
                ring_outer_size[0] <= self.platform_width
                or ring_outer_size[1] <= self.platform_width
            ):
                break

            half_height = (height + self.floor_depth) / 2
            z_pos = (height - self.floor_depth) / 2

            for direction_y in (-1, 1):
                box = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(
                        np.maximum(1.0e-6, ring_outer_size[0] / 2.0),
                        np.maximum(1.0e-6, ring_width / 2.0),
                        half_height,
                    ),
                    pos=(
                        terrain_center[0],
                        terrain_center[1]
                        + direction_y * (ring_outer_size[1] - ring_width) / 2,
                        z_pos,
                    ),
                )
                geometries.append(TerrainGeometry(geom=box, color=rgba))

            for direction_x in (-1, 1):
                box = body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=(
                        np.maximum(1.0e-6, ring_width / 2.0),
                        np.maximum(1.0e-6, (ring_outer_size[1] - 2 * ring_width) / 2.0),
                        half_height,
                    ),
                    pos=(
                        terrain_center[0]
                        + direction_x * (ring_outer_size[0] - ring_width) / 2,
                        terrain_center[1],
                        z_pos,
                    ),
                )
                geometries.append(TerrainGeometry(geom=box, color=rgba))

            adjacent_ground_h = height
            current_outer_size[0] -= 2 * (ring_width + gap)
            current_outer_size[1] -= 2 * (ring_width + gap)

        platform_size = (
            np.maximum(1.0e-2, current_outer_size[0] + 2 * gap),
            np.maximum(1.0e-2, current_outer_size[1] + 2 * gap),
        )
        platform_half_height = (adjacent_ground_h + self.floor_depth) / 2
        platform_z = (adjacent_ground_h - self.floor_depth) / 2

        platform = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(platform_size[0] / 2.0, platform_size[1] / 2.0, platform_half_height),
            pos=(terrain_center[0], terrain_center[1], platform_z),
        )
        geometries.append(
            TerrainGeometry(geom=platform, color=brand_ramp(_MUJOCO_BLUE, 0.5))
        )

        return TerrainOutput(
            origin=np.array([terrain_center[0], terrain_center[1], adjacent_ground_h]),
            geometries=geometries,
        )


CREF_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    curriculum=True,
    sub_terrains={
        "flat": BoxFlatTerrainCfg(proportion=0.20),
        "stairs_up": BoxPyramidStairsTerrainCfg(
            proportion=0.27,
            step_height_range=(0.03, 0.20),
            step_width=0.30,
            platform_width=2.0,
            border_width=0.5,
        ),
        "stairs_down": BoxInvertedPyramidStairsTerrainCfg(
            proportion=0.27,
            step_height_range=(0.03, 0.20),
            step_width=0.30,
            platform_width=2.0,
            border_width=0.5,
        ),
        "hf_gaps": LevelCenterNestedRingsTerrainCfg(
            proportion=0.26,
            num_rings=5,
            ring_width_range=(0.5, 0.5),
            gap_range=(0.1, 0.5),
            height_range=(0.0, 0.025),
            platform_width=2.0,
            border_width=0.25,
            floor_depth=2.0,
        ),
    },
    add_lights=True,
)
