"""Offline placement, material correspondence and IK checks. No physics integration."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from dojo_appearance import DojoAppearance
from expert import LIFT, RECHECK, RETREAT, FirstFoldExpert
from fold_metrics import MaterialGrid, fold_surface
from robot import DEFAULT_DATA, DEFAULT_URDF, Robot, load_episode
from run_expert import LIMITS, sample_scene


@lru_cache(maxsize=1)
def robot_for_ik() -> Robot:
    return Robot(DEFAULT_URDF, load_episode(DEFAULT_DATA, 6, 1), kinematics_only=True)


def check(args: tuple[int, int, str, Path | None]) -> dict:
    seed, trial, suite, assets = args
    cfg, visual = sample_scene(suite, seed, trial, True)
    initial = cfg.initial_points().astype(np.float32)
    clearance = np.min(np.asarray(cfg.table_half_extents[:2]) - np.abs(initial[:, :2] - cfg.table[:2]))
    if clearance < -1e-6:
        raise ValueError(f"Trial {trial} starts off the table")
    rest = MaterialGrid.from_points(initial)
    np.testing.assert_allclose(rest.extent(initial), [cfg.width, cfg.length], atol=1e-6)
    np.testing.assert_allclose(
        np.rad2deg(np.arctan2(rest.axes[1, 0], rest.axes[0, 0])), cfg.yaw_deg, atol=1e-4
    )
    np.testing.assert_allclose(initial[rest.corners[:, 0], 0].mean(), cfg.near, atol=1e-6)
    # A geometrically reflected panel must align even after rotating the grid
    # and shuffling particle IDs. This is a metric fixture, not a rollout.
    mirrored = initial.copy()
    ids = rest.indices
    half = ids.shape[1] // 2
    mirrored[ids[:, :half]] = initial[ids[:, ::-1][:, :half]]
    mirrored[ids[:, :half], 2] += cfg.layer_gap
    perm = np.random.default_rng([trial, seed]).permutation(len(initial))
    metrics = fold_surface(initial[perm], mirrored[perm])
    if metrics["max_edge_xy_gap_mm"] != 0:
        raise ValueError("Rotation or particle order broke edge pairing")
    layout = visual["layout"]
    if assets is not None:
        appearance = DojoAppearance.sample(seed, trial, assets)
        if appearance.layout.cloth.material != "terry_cloth":
            raise ValueError("Unexpected towel material")
    policy = FirstFoldExpert(robot_for_ik(), initial, cfg.top)
    # Specify the nominal far-edge goal, since no simulated cloth feedback is
    # available. These are open-loop workspace checks only.
    markers = initial.copy()
    markers[policy.edges[:, 0], 0] = policy.place - 0.045
    markers[policy.edges[:, 1], 0] = policy.place + 0.004
    commands = []
    for i in range(RETREAT + 1):
        if i in (LIFT, RECHECK):
            markers[policy.ids[:, 1], :2] = policy.pair(policy.place + 0.004, 0, 0)[:, :2]
        commands.append(policy.act(i, markers))
    actions = np.array(commands)
    if not np.isfinite(actions).all() or np.max(abs(np.diff(actions[:, :14], axis=0))) > 0.09500001:
        raise ValueError("Invalid IK commands")
    error_mm = float(np.max(policy.ik_error) * 1000)
    return {
        "trial": trial,
        "seed": seed,
        "suite": suite,
        "width_m": cfg.width,
        "length_m": cfg.length,
        "yaw_deg": cfg.yaw_deg,
        "near_x_m": cfg.near,
        "center_y_m": cfg.center_y,
        "clearance_mm": 1000 * clearance,
        "cloth": layout["cloth"]["material"],
        "table": layout["table"]["material"],
        "ground": layout["ground"]["material"],
        "light_k": layout["lighting"]["temperature"],
        "max_nominal_ik_mm": error_mm,
        "ik_pass": error_mm <= LIMITS["max_ik_error_mm"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("random", "generalize", "position"), default="generalize")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.trials < 1 or args.workers < 1:
        parser.error("Expected positive trials and workers")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(check, [(args.seed, i, args.suite, args.assets) for i in range(args.trials)]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"Nominal IK only: {sum(row['ik_pass'] for row in rows)}/{len(rows)} within 5 mm. "
        f"Worst error {max(row['max_nominal_ik_mm'] for row in rows):.4f} mm."
    )


if __name__ == "__main__":
    main()
