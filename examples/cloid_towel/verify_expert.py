"""Regrade first-fold or complete trials from their physical traces and optional RGB."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import av
import numpy as np
from expert import CLOSE, END, OPEN
from robot import FPS
from run_expert import grade, sample_scene
from sequence_expert import ALIGN_CLOSE, ALIGN_OPEN, ALIGN_START, FINISH, SECOND_CLOSE, SECOND_OPEN
from sequence_metrics import SEQUENCE_LIMITS


def shape_failures(stats: dict, limits: dict) -> list[str]:
    """Name each geometric criterion separately; a single trial can fail several."""
    checks = {
        "hem_gap": stats["mean_hem_gap_mm"] <= limits["hem_gap_mm"],
        "layers": stats["layer_fraction"] >= limits["min_layer_fraction"],
        "extent": stats["extent_error_mm"] <= limits["max_extent_error_mm"],
        "height": stats["height_mm"] <= limits["max_height_mm"],
        "on_table": stats["on_table"],
    }
    return [key for key, ok in checks.items() if not ok]


def save_stages(folder: Path, batch: dict, *, partial: bool = False) -> None:
    """Use every trial as the denominator. Include failures in the per-trial table."""
    runs = batch["runs"]
    stages = {
        "grasps": "grasp_success",
        "first_folds": "first_success",
        "second_folds": "second_success",
        "aligned": "fold_success",
    }
    rates = {}
    for name, field in stages.items():
        passed = sum(r[field] for r in runs)
        if passed != batch[name]:
            raise ValueError(f"{name} count differs from validated trajectories")
        rates[name] = {"passed": passed, "total": len(runs), "percent": round(100 * passed / len(runs), 2)}
        print(f"{name} {passed}/{len(runs)} ({rates[name]['percent']:.2f}%)")
    # The sequence flags are cumulative. Report each failed trial only at its
    # earliest failed stage, separately from the overlapping shape criteria.
    passed = len(runs)
    rates["first_failure_counts"] = {}
    for name in stages:
        rates["first_failure_counts"][name] = passed - rates[name]["passed"]
        passed = rates[name]["passed"]
    print("First failure by stage", rates["first_failure_counts"])
    rows = []
    for r in runs:
        cfg, mid, end = r["setup"], r["second_fold"], r["alignment"]
        for stage, stats in (("second", mid), ("final", end)):
            failed = shape_failures(stats, r["sequence_limits"])
            if bool(failed) != (f"{stage}_shape" in r["failed_checks"]):
                raise ValueError(f"Incorrect shape breakdown for trial {r['trial']}")
            counts = rates.setdefault(f"{stage}_shape_failures", {})
            for key in failed:
                counts[key] = counts.get(key, 0) + 1
        rows.append(
            {
                "seed": r["seed"],
                "trial": r["trial"],
                "length_m": cfg["length"],
                "width_m": cfg["width"],
                "near_x_m": cfg["near"],
                "center_y_m": cfg["center_y"],
                "yaw_deg": cfg["yaw_deg"],
                **{key: r[key] for key in stages.values()},
                "first_failed_stage": next((k for k, field in stages.items() if not r[field]), ""),
                "first_gap_mm": r["first_fold"]["mean_edge_xy_gap_mm"],
                "second_gap_mm": mid["mean_hem_gap_mm"],
                "second_overlap": mid["layer_fraction"],
                "second_shape_failures": " ".join(shape_failures(mid, r["sequence_limits"])),
                "final_gap_mm": end["mean_hem_gap_mm"],
                "final_overlap": end["layer_fraction"],
                "gap_change_mm": round(end["mean_hem_gap_mm"] - mid["mean_hem_gap_mm"], 2),
                "final_shape_failures": " ".join(shape_failures(end, r["sequence_limits"])),
                "final_yaw_deg": end["yaw_deg"],
                "final_error_mm": end["target_error_mm"],
                "slide_mm": r["slide_mm"],
                "failed_checks": " ".join(r["failed_checks"]),
                "first_failures": " ".join(r["first_result"]["failed_checks"]),
                "trace": f"trial_{r['trial']:03d}/trace.npz",
            }
        )
    prefix = "partial_" if partial else ""
    with (folder / f"{prefix}per_trial.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rates["successful_traces"] = [row["trace"] for row in rows if row["fold_success"]]
    (folder / f"{prefix}stage_rates.json").write_text(json.dumps(rates, indent=2) + "\n")


def verify(folder: Path, *, video: bool = False, manifest: bool = False, partial: bool = False) -> None:
    if partial:
        if manifest:
            raise ValueError("A training manifest requires the complete batch")
        progress = json.loads((folder / "progress.json").read_text())
        count = progress["completed"]
        summary = progress["counts"]
        batch = {
            "trials": count,
            "grasps": summary["grasp_success"],
            "first_folds": summary["first_success"],
            "second_folds": summary["second_success"],
            "aligned": summary["fold_success"],
            "folds": summary["fold_success"],
            "runs": [
                json.loads((folder / f"trial_{i:03d}" / "summary.json").read_text()) for i in range(count)
            ],
        }
    else:
        batch = json.loads((folder / "results.json").read_text())
    runs = batch["runs"]
    if len(runs) != batch["trials"] or not runs:
        raise ValueError(f"{folder} has incomplete trial summaries")
    accepted = []
    for index, report in enumerate(runs):
        path = folder / f"trial_{index:03d}"
        if report != json.loads((path / "summary.json").read_text()) or report["trial"] != index:
            raise ValueError(f"{path} summary differs from batch")
        legacy = "yaw_deg" not in report["setup"]
        desk_run = report["suite"] in ("desk_generalize", "desk_endpoints")
        if desk_run:
            from desk_randomization import desk_sample

            cfg, look = desk_sample(report["suite"], report["seed"], index)
            if report["coordinates"] != "desk_axes_at_base_origin" or (
                report["base_yaw_deg"] != cfg.base_yaw_deg
                or report["table_center_in_base_m"] != cfg.to_base(np.asarray(cfg.table[:2])).tolist()
            ):
                raise ValueError(f"{path} inconsistent desk and base poses")
        else:
            cfg, look = sample_scene(
                report["suite"], report["seed"], index, report["setup"]["assisted"], legacy=legacy
            )
        setup = {**asdict(cfg), "top": cfg.top}
        if legacy:
            setup.pop("yaw_deg")
        elif desk_run and report["device"] == "cpu":
            if (report["rigid_solver"], report["cloth_solver"], report["cuda_graph"]) != (
                "mujoco",
                "newton_style3d",
                False,
            ):
                raise ValueError(f"{path} inconsistent CPU solver metadata")
        elif (report["device"], report["rigid_solver"], report["cloth_solver"]) != (
            "cuda:0",
            "mujoco_warp",
            "newton_style3d",
        ):
            raise ValueError(f"{path} expected both solvers on CUDA")
        if report["setup"] != setup or report["appearance"] != json.loads(json.dumps(look)):
            raise ValueError(f"{path} seed or appearance mismatch")
        with np.load(path / "trace.npz") as src:
            trace = dict(src)
        if not all(np.isfinite(x).all() for x in trace.values()):
            raise ValueError(f"{path} non-finite trace")
        xyz, actions = trace["particles"], trace["actions"]
        sequence = report.get("trajectory", "").startswith("episode6_sequence")
        last = FINISH if sequence else END
        if xyz.shape[0] != last + 1 or actions.shape != (last, 16) or report["frames"] != last + 1:
            raise ValueError(f"{path} expected one more state than commands")
        np.testing.assert_allclose(xyz[0], cfg.initial_points(), atol=1e-6)
        if desk_run:
            from desk_physics import episode

            np.testing.assert_allclose(trace["fixed"], episode().fixed[0], atol=1e-6)
            np.testing.assert_allclose(trace["drivers"][0], episode().state[0], atol=1e-6)
        np.testing.assert_allclose(cfg.mass / (cfg.width * cfg.length), 0.46875)
        over = (np.abs(xyz[:, :, :2] - cfg.table[:2]) <= cfg.table_half_extents[:2]).all(axis=2)
        if not over[0].all() or xyz[:, :, 2][over].min() < cfg.top:
            raise ValueError(f"{path} invalid initial placement or tabletop penetration")
        closed = np.zeros((last, 2), dtype=bool)
        closed[CLOSE:OPEN] = True
        if sequence:
            if (
                report["stage_frames"] != [END, ALIGN_START, FINISH]
                or report["sequence_limits"] != SEQUENCE_LIMITS
            ):
                raise ValueError("Unexpected stage definitions or thresholds")
            closed[SECOND_CLOSE:SECOND_OPEN, 1] = True
            closed[ALIGN_CLOSE:ALIGN_OPEN, 1] = True
            if trace["arm_velocity"].shape != (last + 1, 14) or trace["ik_error"].shape != (last, 2):
                raise ValueError("Incomplete sequence observations")
        np.testing.assert_array_equal(actions[:, 14:] == 0, closed)
        if np.abs(np.diff(actions[:, :14], axis=0)).max() > 0.095 + 1e-8:
            raise ValueError(f"{path} discontinuous arm commands")
        if not cfg.assisted and np.any(trace["pins"] >= 0):
            raise ValueError(f"{path} attachment in contact-only run")
        for key, value in grade(trace, cfg).items():
            if value != report[key]:
                raise ValueError(f"{path} stored and recomputed {key} differ")
        if video or manifest:
            suffix = "" if legacy else f"_terry_{look['base_seed']}"
            rgb = path / f"replay_robot_display_6mm_clean{suffix}.mp4"
            if not legacy:
                layout_path = path / f"layout_robot_display_6mm_clean{suffix}.json"
                metadata = json.loads(layout_path.read_text())
                if metadata["layout"] != report["appearance"]["layout"] or metadata["preview_maps"]:
                    raise ValueError(f"{path} video uses different materials or lighting")
                if metadata["physics_device"] != report["device"] or metadata["camera"] != {
                    "lookat": [0.75, 0.0, 0.84],
                    "distance": 0.82,
                    "azimuth": 0,
                    "elevation": -34,
                    "fovy": 51,
                }:
                    raise ValueError(f"{path} unexpected physics device or Episode 6 camera")
            with av.open(str(rgb)) as src:
                timestamps = np.array([float(frame.pts * frame.time_base) for frame in src.decode(video=0)])
                if src.streams.video[0].average_rate != FPS or len(timestamps) != last + 1:
                    raise ValueError(f"{path} RGB and state timestamps differ")
                np.testing.assert_allclose(timestamps, np.arange(last + 1) / FPS, atol=1e-6)
            if report["fold_success"]:
                accepted.append(
                    {
                        "trial": index,
                        "trace": f"{path.name}/trace.npz",
                        "rgb": f"{path.name}/{rgb.name}",
                        "summary": f"{path.name}/summary.json",
                        "frames": len(timestamps),
                        "actions": len(actions),
                        "fps": FPS,
                    }
                )
    if batch["grasps"] != sum(r["grasp_success"] for r in runs) or batch["folds"] != sum(
        r["fold_success"] for r in runs
    ):
        raise ValueError("Batch counts disagree with rollouts")
    if "first_success" in runs[0]:
        save_stages(folder, batch, partial=partial)
    if manifest:
        (folder / "successful.json").write_text(json.dumps(accepted, indent=2) + "\n")
    print(f"{folder.name} checked {len(runs)} traces. Grasps {batch['grasps']}, folds {batch['folds']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument(
        "--partial", action="store_true", help="Regrade only committed sequence trials from progress.json."
    )
    parser.add_argument("--video", action="store_true", help="Also decode each clean 30 Hz robot-view video.")
    parser.add_argument(
        "--manifest", action="store_true", help="Verify videos and index only passing trials."
    )
    args = parser.parse_args()
    for folder in args.folders:
        verify(folder, video=args.video, manifest=args.manifest, partial=args.partial)
