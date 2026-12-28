"""Measure the first fold by following the original corner vertices of a flat rectangular towel."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MaterialGrid:
    """Rest coordinates and material correspondences of a flat, rectangular sheet."""

    axes: np.ndarray  # columns point from near to far and from right to left
    indices: np.ndarray
    depths: np.ndarray

    @classmethod
    def from_points(cls, initial: np.ndarray) -> MaterialGrid:
        xy = initial[:, :2].astype(float)
        centered = xy - xy.mean(axis=0)
        # Stable for the non-square regular grid, including odd cell counts. Use
        # the rest frame once, never refit axes to a deformed or failed fold.
        depth = np.linalg.eigh(centered.T @ centered)[1][:, 0]
        if depth[0] < 0:
            depth *= -1
        if abs(depth[1]) < 1e-9:
            depth = np.array([1.0, 0.0])
        axes = np.column_stack((depth, [-depth[1], depth[0]]))
        x, y = (centered @ axes).T
        nx = int(np.count_nonzero(y - y.min() < 1e-5))
        if nx < 2 or len(x) % nx or nx == len(x):
            raise ValueError("Expected a rectangular rest mesh with at least two rows and columns.")
        rows = np.argsort(y).reshape(-1, nx)
        grid = np.take_along_axis(rows, np.argsort(x[rows], axis=1), axis=1)
        if np.ptp(x[grid], axis=0).max() > 1e-5 or np.ptp(y[grid], axis=1).max() > 1e-5:
            raise ValueError("Initial points do not form a rectangular towel.")
        return cls(axes, grid, x[grid].mean(axis=0))

    @property
    def corners(self) -> np.ndarray:
        return self.indices[[-1, 0]][:, [0, -1]]

    def extent(self, points: np.ndarray) -> np.ndarray:
        return np.ptp(points[:, :2] @ self.axes, axis=0)


def corner_pairs(initial: np.ndarray) -> np.ndarray:
    """Near and far corner indices on the robot's left (+Y) and right (-Y)."""
    return MaterialGrid.from_points(initial).corners


def corner_gaps(particles: np.ndarray) -> np.ndarray:
    """Horizontal pairwise gaps in metres, one row per frame. Ignore layer thickness in Z."""
    ends = particles[:, corner_pairs(particles[0]), :2]
    return np.linalg.norm(ends[:, :, 0] - ends[:, :, 1], axis=-1)


def fold_surface(initial: np.ndarray, current: np.ndarray) -> dict:
    """Use material coordinates so folds, slack and drift do not change which vertices are evaluated."""
    corners = current[corner_pairs(initial)].astype(float)
    delta = (corners[:, 0] - corners[:, 1]) * 1000
    result = {
        "corner_3d_gap_mm_lr": np.linalg.norm(delta, axis=1).round(2).tolist(),
        "corner_dz_mm_lr": delta[:, 2].round(2).tolist(),
    }
    rest = MaterialGrid.from_points(initial)
    xs = rest.depths
    grid = current[rest.indices].astype(float) * 1000
    edge_delta = grid[:, 0, :2] - grid[:, -1, :2]
    edge_gaps = np.linalg.norm(edge_delta, axis=1)
    result["mean_edge_xy_gap_mm"] = round(float(edge_gaps.mean()), 2)
    result["max_edge_xy_gap_mm"] = round(float(edge_gaps.max()), 2)
    # Ignore the intended central crease. Measure the two material panels separately
    # so the separation between layers does not contribute to surface roughness.
    middle = (xs[0] + xs[-1]) / 2
    margin = 0.025 - 1e-6  # Include grid points exactly 25 mm away despite float32 rounding.
    panels = [grid[:, mask, 2] for mask in (xs <= middle - margin, xs >= middle + margin)]
    if min(z.shape[1] for z in panels) >= 2:
        result["panel_height_std_mm"] = [round(float(z.std()), 2) for z in panels]
        steps = np.concatenate([np.diff(z, axis=ax).ravel() for z in panels for ax in (0, 1)])
        result["neighbor_dz_rms_mm"] = round(float(np.sqrt(np.mean(steps**2))), 2)
    return result


def first_fold(particles: np.ndarray, frame: int, pins: np.ndarray | None = None) -> dict:
    if not 0 <= frame < len(particles):
        raise ValueError(f"Frame {frame} outside available frames 0–{len(particles) - 1}")
    gaps_mm = corner_gaps(particles).astype(float) * 1000
    span = np.ptp(particles[frame, :, :2], axis=0).astype(float)
    result = {
        "frame": frame,
        "corner_xy_gap_mm_lr": np.round(gaps_mm[frame], 2).tolist(),
        "mean_gap_mm": round(float(gaps_mm[frame].mean()), 2),
        "extent_xy_mm": np.round(1000 * span, 2).tolist(),
        **fold_surface(particles[0], particles[frame]),
    }
    if pins is not None:
        # Use the undeformed sheet to identify which part of the towel each hand picked up.
        both = np.any(pins[: frame + 1] >= 0, axis=2).all(axis=1)
        if both.any():
            start = int(np.argmax(both))
            offsets = []
            for hand, near in enumerate(corner_pairs(particles[0])[:, 0]):
                patch = pins[start, hand]
                delta = particles[0, patch[patch >= 0], :2] - particles[0, near, :2]
                offsets.append(round(1000 * float(np.linalg.norm(delta, axis=1).min()), 2))
            result["first_both_frame"] = start
            result["corner_to_patch_flat_mm_lr"] = offsets
            end = np.flatnonzero((pins[start : frame + 1] < 0).all(axis=(1, 2)))
            if end.size:
                release = start + int(end[0])
                result["both_released_frame"] = release
                result["release_gap_mm_lr"] = np.round(gaps_mm[release], 2).tolist()
    return result


def patch_intervals(particles: np.ndarray, pins: np.ndarray) -> list[dict]:
    """All assisted holds, including unfinished ones. Rise uses the same vertices at attachment."""
    holds = []
    for hand in range(2):
        active = np.any(pins[:, hand] >= 0, axis=1)
        transitions = np.flatnonzero(np.diff(np.r_[False, active, False]))
        for start, stop in transitions.reshape(-1, 2):
            patch = pins[start, hand]
            patch = patch[patch >= 0]
            z = particles[start:stop, patch, 2].mean(axis=1)
            holds.append(
                {
                    "hand": ("left", "right")[hand],
                    "attach": int(start),
                    "release": int(stop) if stop < len(active) else None,
                    "vertices": len(patch),
                    "rise_from_attach_mm": round(float(z.max() - z[0]) * 1000, 2),
                }
            )
    return sorted(holds, key=lambda item: item["attach"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--frame", type=int, default=508, help="Episode 6, just before the second closure")
    args = parser.parse_args()
    results = []
    for folder in args.folders:
        setup = json.loads((folder / "summary.json").read_text())["setup"]
        with np.load(folder / "trace.npz") as trace:
            xyz = trace["particles"]
            results.append(
                {
                    "run": str(folder),
                    "layer_gap_mm": setup.get("layer_gap", 0.004) * 1000,
                    "bend_scale": setup.get("bend_scale", 1.0),
                    "layer_friction": setup.get("layer_friction", 0.35),
                    "gsm": round(1000 * setup["mass"] / (setup["width"] * setup["length"]), 3),
                    "first_fold": first_fold(xyz, args.frame, trace["pins"]),
                    "holds": patch_intervals(xyz, trace["pins"]),
                }
            )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
