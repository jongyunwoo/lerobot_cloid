"""Replay local CLOiD observations or commands in a ClothDojo CPU scene."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, fields
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("WARP_CACHE_PATH", str(Path(__file__).resolve().parents[2] / "outputs" / "cloid_warp"))

import numpy as np
import warp as wp
from alignment import align_first_fold
from cloth import HemPivot, Setup, Towel
from fold_metrics import first_fold, patch_intervals
from pull_metrics import pull_metrics
from robot import DEFAULT_DATA, DEFAULT_URDF, FPS, PAD_OFFSETS, SUBSTEPS, Robot, load_episode
from scipy.spatial.transform import Rotation


def evaluate(trace: dict[str, np.ndarray], cfg: Setup) -> dict:
    pins = trace["pins"]
    counts = (pins >= 0).sum(axis=2)
    xyz = trace["particles"]
    height = xyz[:, :, 2] - cfg.top - cfg.radius
    over_table = (np.abs(xyz[:, :, :2] - cfg.table[:2]) <= cfg.table_half_extents[:2]).all(axis=2)
    both = (counts > 0).all(axis=1)
    stats = []
    for side in range(2):
        indices = np.flatnonzero(counts[:, side])
        hand = {"attach": None, "release": None, "vertices": 0, "peak_lift_mm": None}
        if indices.size:
            i = int(indices[0])
            patch = pins[i, side, : counts[i, side]]
            released = np.flatnonzero(counts[i:, side] == 0)
            j = i + int(released[0]) if released.size else len(xyz)
            hand.update(
                attach=i,
                release=j if released.size else None,
                vertices=len(patch),
                peak_lift_mm=round(float(height[i:j, patch].mean(axis=1).max()) * 1000, 2),
            )
        stats.append(hand)
    error = np.linalg.norm(trace["wrist"] - trace["recorded_wrist"], axis=2) * 1000
    return {
        "frames": len(xyz),
        "gsm": round(1000 * cfg.mass / (cfg.width * cfg.length), 3),
        "holds": patch_intervals(xyz, pins),
        "max_pad_table_overlap_mm": round(1000 * float(trace["pad_table_overlap"].max()), 3),
        "fps": FPS,
        "physics_hz": FPS * SUBSTEPS,
        "setup": {**asdict(cfg), "top": cfg.top},
        "wrist_error_mm_p95_lr": np.percentile(error, 95, axis=0).round(4).tolist(),
        "wrist_error_mm_max_lr": error.max(axis=0).round(4).tolist(),
        "left": stats[0],
        "right": stats[1],
        "both_attached_frames": int(both.sum()),
        "max_any_vertex_lift_mm": round(float(height.max()) * 1000, 2),
        "min_vertex_to_table_mm": round(float(xyz[:, :, 2].min() - cfg.top) * 1000, 2),
        "min_height_within_table_mm": (
            round(float(xyz[:, :, 2][over_table].min() - cfg.top) * 1000, 2) if over_table.any() else None
        ),
        "end_max_height_above_table_mm": round(float(xyz[-1, :, 2].max() - cfg.top) * 1000, 2),
    }


def simulate(args: argparse.Namespace, mode: str, cfg: Setup) -> None:
    ep = load_episode(args.dataset, args.episode, args.last)
    robot = Robot(args.urdf, ep, cfg)
    actions = align_first_fold(ep.action, robot) if args.align_first_fold else ep.action
    cloth = Towel(cfg, robot.poses())
    pivot = HemPivot() if args.align_first_fold and cfg.assisted else None
    trace = {
        name: []
        for name in (
            "qpos",
            "drivers",
            "wrist",
            "particles",
            "pins",
            "capture",
            "pad_candidates",
            "pad_table_overlap",
        )
    }
    for i in range(args.last + 1):
        if i:
            for substep in range(SUBSTEPS):
                # At frame i the command issued at i-1 has acted for 1/30 s.
                target = actions[i - 1]
                if mode == "state":
                    target = ep.state[i - 1] + (ep.state[i] - ep.state[i - 1]) * ((substep + 1) / SUBSTEPS)
                robot.advance(target, mode)
                cloth.step(
                    robot.poses(), robot.data.qpos[robot.index[14:]], pivot=pivot if i <= 402 else None
                )
        xyz = cloth.current.particle_q.numpy().copy()
        if not np.isfinite(xyz).all() or not np.isfinite(robot.data.qpos).all():
            raise FloatingPointError(f"Non-finite state at frame {i}")
        counts = cloth.grasp.pin_count.numpy()[0]
        pins = cloth.grasp.pins.numpy()[0].copy()
        pins[np.arange(pins.shape[1])[None, :] >= counts[:, None]] = -1
        poses = robot.poses()[:2]
        trace["capture"].append(poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(PAD_OFFSETS))
        trace["particles"].append(xyz)
        trace["pins"].append(pins)
        trace["qpos"].append(robot.data.qpos.copy())
        trace["drivers"].append(robot.data.qpos[robot.index])
        trace["wrist"].append(robot.data.xpos[robot.ends])
        # Only pad/table contact pairs exist in this MuJoCo model.
        trace["pad_table_overlap"].append(max(0.0, -robot.data.contact.dist.min(initial=0.0)))
        trace["pad_candidates"].append(cloth.pad_contacts.copy())
        cloth.pad_contacts.fill(0)
        if i % 50 == 0 or i == args.last:
            print(
                f"{mode} frame {i}/{args.last}  pins {counts.tolist()}  max z {xyz[:, 2].max():.4f}",
                flush=True,
            )
    results = {key: np.stack(value) for key, value in trace.items()}
    results.update(
        recorded_wrist=ep.end, fixed=ep.fixed[0], recorded=ep.state, actions=actions, faces=cloth.faces
    )
    report = evaluate(results, cfg)
    if args.align_first_fold:
        results["source_actions"] = ep.action
        report.update(
            trajectory="episode_6_aligned_first_fold",
            first_grasp_pivot_axis="base_link Y" if pivot is not None else None,
            wrist_error_reference="original recorded wrist before retargeting",
            visual_thickness_mm=6.0,
        )
    if args.episode == 6 and args.last >= 508:
        report["first_fold"] = first_fold(results["particles"], 508, results["pins"])
    if args.episode == 6 and args.last >= 524:
        report["pulls"] = pull_metrics(results["particles"], results["capture"], results["pins"])
    report.update(
        mode=mode,
        pad_table_contact_response="dynamic" if mode == "action" else "measurement_only",
        episode=args.episode,
        robot_type=ep.robot,
        urdf=str(args.urdf.resolve()),
        particles=cloth.model.particle_count,
        mesh_mass_g=round(float(cloth.model.particle_mass.numpy().sum()) * 1000, 3),
    )
    destination = args.output / f"ep{args.episode:03d}_{mode}_{'assist' if cfg.assisted else 'contact'}"
    destination.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(destination / "trace.npz", **results)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (destination / "summary.json").write_text(summary + "\n")
    print(summary)
    if args.video:
        from render import video

        video(destination, stride=args.stride, robot_view=args.align_first_fold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--episode", type=int, default=6)
    parser.add_argument("--last", type=int, help="Inclusive frame index")
    parser.add_argument("--mode", choices=["state", "action", "both"])
    parser.add_argument(
        "--align-first-fold",
        action="store_true",
        help="Retarget episode 6 arm commands. Defaults to the full action replay, 7.5 mm contact and 6 mm display.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--stride", type=int, choices=[1, 2, 3, 5, 6], default=2)
    parser.add_argument("--no-assist", action="store_true", help="Disable ClothDojo patch capture")
    height = parser.add_mutually_exclusive_group()
    height.add_argument("--top", type=float, help="Legacy tabletop Z in base_link coordinates (m)")
    for field in fields(Setup):
        if field.name != "assisted":
            group = height if field.name == "table_height" else parser
            group.add_argument("--" + field.name.replace("_", "-"), type=float, default=argparse.SUPPRESS)
    args = parser.parse_args()
    aligned = args.align_first_fold
    if args.last is None:
        args.last = 887 if aligned else 420
    args.mode = args.mode or ("action" if aligned else "both")
    if args.output is None:
        name = "cloid_towel_alignment" if aligned else "cloid_towel_desk"
        args.output = Path(__file__).resolve().parents[2] / "outputs" / name
    defaults = Setup(layer_gap=0.0075, stretch_scale=6, table_friction=0.26) if aligned else Setup()
    params = {f.name: getattr(args, f.name, getattr(defaults, f.name)) for f in fields(Setup)}
    params["assisted"] = not args.no_assist
    if args.top is not None:
        params["table_height"] = args.top + params["base_height"]
    cfg = Setup(**params)
    if aligned:
        if args.episode != 6 or args.mode != "action" or args.last < 454:
            parser.error("--align-first-fold requires episode 6, action mode, and --last >= 454.")
        if not np.allclose(
            [cfg.top, cfg.near, cfg.center_y, cfg.width, cfg.length], [0.72, 0.53, 0.02, 0.40, 0.80]
        ):
            parser.error("--align-first-fold requires the original tabletop Z and initial towel geometry.")
    if (
        not np.isfinite(list(asdict(cfg).values())).all()
        or min(cfg.width, cfg.length, cfg.radius, cfg.mass, cfg.spacing, cfg.layer_gap, cfg.bend_scale) <= 0
        or cfg.stretch_scale <= 0
        or min(cfg.layer_friction, cfg.table_friction) < 0
        or min(cfg.table_width, cfg.table_depth) <= 0.1
        or cfg.table_height <= 0.05
        or cfg.base_height < 0
    ):
        parser.error("Use finite, positive towel parameters, including --layer-gap (m) and --bend-scale.")
    wp.init()
    with wp.ScopedDevice("cpu"):
        for mode in ["state", "action"] if args.mode == "both" else [args.mode]:
            simulate(args, mode, cfg)


if __name__ == "__main__":
    main()
