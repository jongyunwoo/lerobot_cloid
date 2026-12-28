"""Geometry and grasp checks on the *same* towel across both folds and the final slide."""

from __future__ import annotations

import numpy as np
from cloth import Setup
from expert import END
from fold_metrics import MaterialGrid, patch_intervals
from robot import FPS
from sequence_expert import (
    ALIGN_CLOSE,
    ALIGN_OPEN,
    ALIGN_START,
    FINISH,
    RIGHT_EDGE_Y,
    SECOND_CLOSE,
    SECOND_OPEN,
)

SEQUENCE_LIMITS = {
    "hem_gap_mm": 50,
    "pair_radius_mm": 50,
    "min_layer_fraction": 0.80,
    "max_extent_error_mm": 60,
    "max_height_mm": 80,
    "target_y_mm": 1000 * RIGHT_EDGE_Y,
    "position_error_mm": 35,
    "abs_yaw_deg": 8,
    "min_lift_mm": 100,
    "min_slide_mm": 60,
    "drift_p95_mm": 3,
    "max_ik_mm": 5,
    "max_pad_overlap_mm": 1,
}


def folded_geometry(grid: np.ndarray, cfg: Setup) -> dict:
    """Compare opposite rows in material space. Do not sort a crumpled towel by world position."""
    n = len(grid)
    rows = np.flatnonzero(np.linspace(0, cfg.length, n) < cfg.length / 2 - 0.035)
    moving, base = grid[rows], grid[n - 1 - rows]
    gap = 1000 * np.linalg.norm(moving[:, :, :2] - base[:, :, :2], axis=2)
    above = moving[:, :, 2] > base[:, :, 2]
    xy = grid[:, :, :2].reshape(-1, 2)
    # From the second crease to the coincident free ends. Positive Y is left.
    crease = grid[abs(np.linspace(-0.5, 0.5, n)) <= 0.04, :, :2].mean(axis=(0, 1))
    ends = grid[[0, -1], :, :2].mean(axis=(0, 1))
    d = ends - crease
    yaw = np.arctan2(-d[0], d[1])
    c, s = np.cos(yaw), np.sin(yaw)
    extent = 1000 * np.ptp(xy @ np.array([[c, -s], [s, c]]), axis=0)
    right = float(np.quantile(xy[:, 1], 0.01))
    return {
        "mean_hem_gap_mm": round(float(gap[0].mean()), 2),
        "mean_panel_gap_mm": round(float(gap.mean()), 2),
        "layer_fraction": round(float(((gap <= SEQUENCE_LIMITS["pair_radius_mm"]) & above).mean()), 5),
        "extent_mm": extent.round(2).tolist(),
        "extent_error_mm": round(float(np.abs(extent - 500 * np.array([cfg.width, cfg.length])).max()), 2),
        "height_mm": round(float((grid[:, :, 2].max() - cfg.top) * 1000), 2),
        "yaw_deg": round(float(np.rad2deg(yaw)), 3),
        "right_y_mm": round(1000 * right, 2),
        "target_error_mm": round(1000 * abs(right - RIGHT_EDGE_Y), 2),
        "on_table": bool(
            (abs(xy - cfg.table[:2]) <= cfg.table_half_extents[:2]).all() and grid[:, :, 2].min() >= cfg.top
        ),
    }


def sequence_grade(trace: dict[str, np.ndarray], cfg: Setup, first: dict) -> dict:
    xyz, pins = trace["particles"], trace["pins"]
    grid = MaterialGrid.from_points(xyz[0]).indices
    lim = SEQUENCE_LIMITS
    if xyz.shape[0] != FINISH + 1:
        raise ValueError("Missing sequence states")
    second, final = [folded_geometry(xyz[i, grid].astype(float), cfg) for i in (ALIGN_START, FINISH)]

    def shape(stats: dict) -> bool:
        return (
            stats["on_table"]
            and stats["mean_hem_gap_mm"] <= lim["hem_gap_mm"]
            and stats["layer_fraction"] >= lim["min_layer_fraction"]
            and stats["extent_error_mm"] <= lim["max_extent_error_mm"]
            and stats["height_mm"] <= lim["max_height_mm"]
        )

    def held(a: int, b: int) -> bool:
        return bool((pins[a + 25 : b + 1, 1] >= 0).any(axis=1).all())

    def released(i: int) -> bool:
        return bool((pins[i] < 0).all() and (trace["drivers"][i, 14:] < -0.7).all())

    lift = 1000 * float((xyz[SECOND_CLOSE:SECOND_OPEN, grid[0], 2] - xyz[END, grid[0], 2]).mean(axis=1).max())
    drift = 1000 * float(np.percentile(np.linalg.norm(xyz[-1] - xyz[-1 - FPS // 2], axis=1), 95))
    slide = 1000 * float((xyz[ALIGN_START, :, 1] - xyz[-1, :, 1]).mean())
    second_checks = {
        "first": first["fold_success"],
        "second_hold": held(SECOND_CLOSE, SECOND_OPEN),
        "second_lift": lift >= lim["min_lift_mm"],
        "second_release": released(ALIGN_START),
        "second_shape": shape(second),
        "second_ik": 1000 * trace["ik_error"][END:ALIGN_START].max() <= lim["max_ik_mm"],
        "second_clearance": 1000 * trace["pad_table_overlap"][END : ALIGN_START + 1].max()
        <= lim["max_pad_overlap_mm"],
    }
    checks = {
        **second_checks,
        "left_idle": (pins[END:, 0] < 0).all(),
        "align_hold": held(ALIGN_CLOSE, ALIGN_OPEN),
        "align_slide": slide >= lim["min_slide_mm"],
        "final_release": released(FINISH),
        "final_shape": shape(final),
        "final_position": final["target_error_mm"] <= lim["position_error_mm"],
        "final_yaw": abs(final["yaw_deg"]) <= lim["abs_yaw_deg"],
        "final_settled": drift <= lim["drift_p95_mm"],
        "final_ik": 1000 * trace["ik_error"][ALIGN_START:].max() <= lim["max_ik_mm"],
        "final_clearance": 1000 * trace["pad_table_overlap"][ALIGN_START:].max() <= lim["max_pad_overlap_mm"],
    }
    return {
        "first_result": first,
        "first_success": first["fold_success"],
        "first_fold": first["first_fold"],
        "grasp_success": first["grasp_success"],
        "lift_mm_lr": first["lift_mm_lr"],
        "second_fold": second,
        "second_success": all(second_checks.values()),
        "second_lift_mm": round(lift, 2),
        "alignment": final,
        "slide_mm": round(slide, 2),
        "drift_p95_mm": round(drift, 3),
        "max_ik_error_mm": round(float(1000 * trace["ik_error"].max()), 4),
        "max_pad_table_overlap_mm": round(float(1000 * trace["pad_table_overlap"].max()), 4),
        "holds": patch_intervals(xyz, pins),
        "fold_success": all(checks.values()),
        "failed_checks": [k for k, v in checks.items() if not v],
    }
