"""Sample a desk relative to the robot, with a desk-aligned world for the v3 expert."""

from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco as mj
import numpy as np
from cloth import Setup
from run_expert import sample_scene

BASE_FRONT_M = 0.342
GAP_M = (0.05, 0.20)
LATERAL_M = 0.05
YAW_DEG = 3.0
MARGIN_M = 0.005
PILOT = "desk_endpoints"
MAIN = "desk_generalize"


@dataclass(frozen=True)
class DeskScene(Setup):
    # Table geometry, towel positions and trace XYZ use the same desk-aligned
    # axes, with the origin at base_link. Joint coordinates stay unchanged.
    gap_m: float = 0.148
    lateral_m: float = 0.0
    table_yaw_deg: float = 0.0
    base_front_m: float = BASE_FRONT_M

    @property
    def base_yaw_deg(self) -> float:
        return -self.table_yaw_deg

    def to_base(self, xy: np.ndarray) -> np.ndarray:
        a = np.deg2rad(self.table_yaw_deg)
        return xy @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def place(cfg: Setup, gap: float, lateral: float, yaw_deg: float) -> DeskScene:
    """Gap is measured along base +X at Y=0, up to the rotated front edge."""
    if not (GAP_M[0] <= gap <= GAP_M[1] and abs(lateral) <= LATERAL_M and abs(yaw_deg) <= YAW_DEG):
        raise ValueError("Desk pose is outside the collection range")
    a = np.deg2rad(yaw_deg)
    # In desk axes the base's +X ray is (cos(a), -sin(a)).
    x = cfg.table_depth / 2 + (BASE_FRONT_M + gap) * np.cos(a)
    y = (lateral - x * np.sin(a)) / np.cos(a)
    # Preserve the full sampled towel pose relative to the work surface.
    shifted = replace(
        cfg, table_x=x, table_y=y, near=cfg.near + x - cfg.table_x, center_y=cfg.center_y + y - cfg.table_y
    )
    scene = DeskScene(**vars(shifted), gap_m=gap, lateral_m=lateral, table_yaw_deg=yaw_deg)
    half = np.asarray(scene.table_half_extents[:2])
    if np.max(np.abs(scene.initial_points()[:, :2] - scene.table[:2]) - half) > -MARGIN_M + 1e-6:
        raise ValueError("Initial towel lacks a 5 mm margin on the rotated tabletop")
    return scene


def desk_sample(suite: str, seed: int, trial: int) -> tuple[DeskScene, dict]:
    # Separate random streams. Endpoint trials are paired by towel geometry.
    if suite not in (MAIN, PILOT):
        raise ValueError(f"Unknown desk suite {suite}")
    cfg, look = sample_scene("generalize", seed, trial, True)
    if suite == PILOT:
        gap = GAP_M[trial % 2]
        lateral, yaw = [(0.0, 0.0), (-LATERAL_M, YAW_DEG), (LATERAL_M, -YAW_DEG)][trial // 2]
        if trial % 2:
            cfg, _ = sample_scene("generalize", seed, trial - 1, True)
    else:
        rng = np.random.default_rng([seed, trial, 0xDE5C])
        gap = rng.uniform(*GAP_M)
        lateral = rng.uniform(-LATERAL_M, LATERAL_M)
        yaw = rng.uniform(-YAW_DEG, YAW_DEG)
    return place(cfg, float(gap), float(lateral), float(yaw)), look


def orient_base(model: mj.MjModel, yaw_deg: float) -> None:
    """Apply the inverse table yaw at the fixed base before FK and device upload."""
    a = np.deg2rad(yaw_deg) / 2
    model.body("base_link").quat[:] = [np.cos(a), 0, 0, np.sin(a)]
