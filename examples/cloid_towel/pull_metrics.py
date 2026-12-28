"""Track the two pulls in CLOiD Episode 6, including the ungrasped towel edges."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from fold_metrics import corner_pairs


def pull_series(particles: np.ndarray, capture: np.ndarray) -> dict[str, np.ndarray]:
    """Positive travel is toward the base (-X) or the robot's right (-Y). Units are cm."""
    if len(particles) <= 524 or len(capture) != len(particles):
        raise ValueError("Need aligned traces from frame zero through the second closure.")
    flat = particles[0, :, :2]
    left, right = corner_pairs(flat)
    far = np.isclose(flat[:, 0], flat[left[1], 0], rtol=0, atol=1e-5)
    y_min, y_max = flat[right[0], 1], flat[left[0], 1]
    center = np.abs(flat[:, 1] - (y_min + y_max) / 2) <= (y_max - y_min) / 8 + 1e-6
    left_edge = np.isclose(flat[:, 1], y_max, rtol=0, atol=1e-5)
    if not (far & center).any():
        raise ValueError("Mesh has no samples in the middle quarter of the far edge.")

    def travel(values: np.ndarray, start: int) -> np.ndarray:
        return (values[start] - values) * 100

    return {
        "hands_toward_cm": travel(capture[:, :, 0].mean(axis=1), 220),
        "far_center_toward_cm": travel(particles[:, far & center, 0].mean(axis=1), 220),
        "far_edge_toward_cm": travel(particles[:, far, 0].mean(axis=1), 220),
        "right_hand_right_cm": travel(capture[:, 1, 1], 524),
        "left_edge_right_cm": travel(particles[:, left_edge, 1].mean(axis=1), 524),
        "right_hand_up_cm": -travel(capture[:, 1, 2], 524),
    }


def pull_metrics(particles: np.ndarray, capture: np.ndarray, pins: np.ndarray) -> dict:
    """Measure fixed windows even if a grasp fails. Never infer a hold from hand motion."""
    series = pull_series(particles, capture)
    windows = {}
    for label, start, end, sides, keys in (
        ("toward_robot", 220, 265, (0, 1), ("hands_toward_cm", "far_center_toward_cm", "far_edge_toward_cm")),
        ("toward_right", 524, 563, (1,), ("right_hand_right_cm", "left_edge_right_cm", "right_hand_up_cm")),
    ):
        if end >= len(particles):
            continue
        hold = pins[start : end + 1, sides, :]
        attached = bool(np.all(np.any(hold >= 0, axis=2)) and np.all(hold == hold[0]))
        stats = {key: round(float(series[key][end]), 3) for key in keys}
        # Check whether the ungrasped side stays put as the hand reverses direction.
        edge_key, follow = ("far_center_toward_cm", 300) if start == 220 else ("left_edge_right_cm", 590)
        travel = series[edge_key][start : end + 1]
        if travel[-1] > 0.05:
            stats["edge_half_frame"] = start + int(np.argmax(travel >= travel[-1] / 2))
        if follow < len(particles):
            stats["follow_frame"] = follow
            stats["edge_follow_cm"] = round(float(series[edge_key][follow]), 3)
        if attached:
            offsets = []
            for patch in hold[0]:
                ids = patch[patch >= 0]
                offsets.append((particles[end, ids] - particles[start, ids]).mean(axis=0))
            delta = np.mean(offsets, axis=0) * 100
            stats["patch_pull_cm"] = round(-float(delta[0 if start == 220 else 1]), 3)
            stats["patch_rise_cm"] = round(float(delta[2]), 3)
        windows[label] = {"frames": [start, end], "same_patch_held": attached, **stats}
    return windows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    results = []
    for folder in args.folders:
        report = json.loads((folder / "summary.json").read_text())
        if report["episode"] != 6 or report["fps"] != 30:
            raise ValueError(f"Expected Episode 6 at 30 Hz in {folder}")
        with np.load(folder / "trace.npz") as trace:
            metrics = pull_metrics(trace["particles"], trace["capture"], trace["pins"])
        results.append({"run": str(folder), **metrics})
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
