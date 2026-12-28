"""Simulate and grade the first fold or the entire Episode 6 sequence on CUDA."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("WARP_CACHE_PATH", str(Path(__file__).resolve().parents[2] / "outputs" / "cloid_warp"))

import numpy as np
import warp as wp
from cloth import Setup, Towel
from cuda_fold import CudaFold
from dojo_appearance import terry_layout
from expert import END, LIFT, OPEN, PULL, FirstFoldExpert
from fold_metrics import MaterialGrid, first_fold, patch_intervals
from robot import DEFAULT_DATA, DEFAULT_URDF, FPS, PAD_OFFSETS, SUBSTEPS, Robot, load_episode
from scipy.spatial.transform import Rotation
from sequence_batch import collect, save_json
from sequence_expert import ALIGN_START, FINISH, SequenceExpert
from sequence_metrics import SEQUENCE_LIMITS, sequence_grade

ROOT = Path(__file__).resolve().parents[2]

# Fixed before the position/size sweeps. Distances in mm. These are simulation
# quality gates, not a calibrated prediction of success on the physical robot.
LIMITS = {
    "min_lift_mm": 100,
    "max_corner_gap_mm": 20,
    "mean_edge_gap_mm": 30,
    "extent_error_mm": 20,
    "min_aligned_fraction": 0.90,
    "max_height_mm": 45,
    "max_drift_p95_mm": 3,
    "max_pad_overlap_mm": 1,
    "max_ik_error_mm": 5,
}


def sample_scene(
    suite: str, seed: int, trial: int, assisted: bool, *, legacy: bool = False
) -> tuple[Setup, dict]:
    """Sample physical placement independently of the ClothDojo visual streams."""
    rng = np.random.default_rng([seed, trial])
    near, y = (0.53, 0.02) if suite == "reference" else (rng.uniform(0.51, 0.61), rng.uniform(-0.10, 0.10))
    width, length = 0.4, 0.8
    yaw = 0.0
    if suite in ("random", "generalize"):
        width, length = rng.uniform(0.36, 0.44), rng.uniform(0.72, 0.88)
    if suite == "generalize":
        # Keep size and lateral position paired with 'random'. Only resample
        # yaw when the entire rotated footprint physically cannot fit.
        desk = Setup()
        for _ in range(100):
            yaw = rng.uniform(-15.0, 15.0)
            angle = np.deg2rad(yaw)
            extra = length / 2 * abs(np.sin(angle))
            low = desk.table_x - desk.table_depth / 2 + 0.005 + extra
            high = desk.table_x + desk.table_depth / 2 - 0.005 - extra - width * np.cos(angle)
            if high >= low:
                near = rng.uniform(low, high)
                break
        else:
            raise ValueError("No valid initial placement for this desk.")
    look = {}
    if not legacy:
        look = {"base_seed": seed, "layout": asdict(terry_layout(seed, trial))}
    elif suite == "random":
        visual = np.random.default_rng([seed, trial, 1])
        look = {
            "table": visual.uniform(0.23, 0.88, 3).round(3).tolist(),
            "towel": visual.uniform(0.10, 0.92, 3).round(3).tolist(),
            "floor": visual.uniform(0.12, 0.52, 3).round(3).tolist(),
            "wall": visual.uniform(0.40, 0.85, 3).round(3).tolist(),
            "light": round(visual.uniform(0.78, 1.18), 3),
            "light_xy": visual.uniform(-0.6, 0.6, 2).round(3).tolist(),
        }
        # Reject near-identical base colours without changing the physical trial.
        while np.linalg.norm(np.subtract(look["towel"], look["table"])) < 0.20:
            look["table"] = visual.uniform(0.23, 0.88, 3).round(3).tolist()
    cfg = Setup(
        near=near,
        center_y=y,
        yaw_deg=yaw,
        width=width,
        length=length,
        mass=0.15 * (width * length) / (0.4 * 0.8),
        layer_gap=0.0075,
        stretch_scale=6,
        table_friction=0.26,
        assisted=assisted,
    )
    return cfg, look


def grade(trace: dict[str, np.ndarray], cfg: Setup) -> dict:
    xyz, pins = trace["particles"], trace["pins"]
    if len(xyz) == FINISH + 1:
        prefix = {
            k: v[: END + 1]
            for k, v in trace.items()
            if k in ("particles", "pins", "drivers", "pad_table_overlap")
        }
        prefix["ik_error"] = trace["ik_error"][:END]
        return sequence_grade(trace, cfg, grade(prefix, cfg))
    if len(xyz) != END + 1:
        raise ValueError("Incomplete fold trajectory")
    rest = MaterialGrid.from_points(xyz[0])
    near = rest.corners[:, 0]
    fold = first_fold(xyz, END, pins)
    # Test simultaneous lift of the actual corner vertices, even in contact-only trials.
    lift = (xyz[LIFT, near, 2] - xyz[0, near, 2]) * 1000
    held = (pins[PULL : OPEN + 1] == near[None, :, None]).any(axis=-1).all()
    grasp = bool(lift.min() >= LIMITS["min_lift_mm"] and (held or not cfg.assisted))
    released = (pins[-1] < 0).all() and (trace["drivers"][-1, 14:] < -0.7).all()
    # Mirror the material grid about the fold. Exclude only a 25 mm band around
    # the crease. Upper material must actually be above its matching lower half.
    xs = rest.depths
    grid = xyz[-1, rest.indices]
    panel = np.where(xs <= xs[0] + cfg.width / 2 - 0.025 + 1e-6)[0]
    delta = (grid[:, panel] - grid[:, -1 - panel]) * 1000
    aligned = ((np.linalg.norm(delta[:, :, :2], axis=2) <= 20) & (delta[:, :, 2] > 0)).mean()
    # The controller squares the held edge with the desk during the pull.
    # Measure final size along the unheld material edge, independent of residual yaw.
    extent = np.ptp(xyz[-1, :, :2], axis=0)
    if cfg.yaw_deg:
        left, right = xyz[-1, rest.corners[:, 1], :2].astype(float)
        side = left - right
        side /= max(np.linalg.norm(side), 1e-9)
        axes = np.column_stack(([side[1], -side[0]], side))
        extent = np.ptp(xyz[-1, :, :2] @ axes, axis=0)
        fold["extent_local_mm"] = (extent * 1000).round(2).tolist()
        fold["final_yaw_deg"] = round(float(np.rad2deg(np.arctan2(-side[0], side[1]))), 3)
    on_table = (np.abs(xyz[-1, :, :2] - cfg.table[:2]) <= cfg.table_half_extents[:2]).all()
    height = (xyz[-1, :, 2] - cfg.top) * 1000
    drift = np.linalg.norm(xyz[-1] - xyz[-1 - FPS // 2], axis=1) * 1000
    drift95 = float(np.percentile(drift, 95))
    ik = float(trace["ik_error"].max() * 1000)
    overlap = float(trace["pad_table_overlap"].max() * 1000)
    checks = {
        "grasp": grasp,
        "released": released,
        "corners": max(fold["corner_xy_gap_mm_lr"]) <= LIMITS["max_corner_gap_mm"],
        "edge": fold["mean_edge_xy_gap_mm"] <= LIMITS["mean_edge_gap_mm"],
        "extent": np.abs(extent - [cfg.width / 2, cfg.length]).max() * 1000 <= LIMITS["extent_error_mm"],
        "layers": aligned >= LIMITS["min_aligned_fraction"],
        "on_table": on_table and height.min() >= 0 and height.max() <= LIMITS["max_height_mm"],
        "settled": drift95 <= LIMITS["max_drift_p95_mm"],
        "pad_clearance": overlap <= LIMITS["max_pad_overlap_mm"],
        "ik": ik <= LIMITS["max_ik_error_mm"],
    }
    return {
        "grasp_success": grasp,
        "fold_success": all(checks.values()),
        "failed_checks": [key for key, ok in checks.items() if not ok],
        "lift_mm_lr": lift.astype(float).round(2).tolist(),
        "aligned_fraction": round(float(aligned), 5),
        "drift_p95_mm": round(drift95, 3),
        "end_max_height_mm": round(float(height.max()), 2),
        "max_ik_error_mm": round(ik, 4),
        "max_pad_table_overlap_mm": round(overlap, 4),
        "first_fold": fold,
        "holds": patch_intervals(xyz, pins),
    }


def rollout(
    cfg: Setup,
    device: str,
    dataset: Path,
    urdf: Path,
    *,
    graph: bool = True,
    sequence: bool = False,
    adaptive: bool = False,
    compensate: bool = False,
) -> dict[str, np.ndarray]:
    # Only the initial arm, waist and head configuration is used from the log.
    ep = load_episode(dataset, 6, 1)
    if not wp.get_device(device).is_cuda:
        raise ValueError("This expert requires CUDA for both rigid and cloth dynamics.")
    robot = Robot(urdf, ep, cfg, kinematics_only=True)
    cloth = Towel(cfg, robot.poses(), device=device)
    initial = cloth.current.particle_q.numpy()
    policy = (
        SequenceExpert(robot, initial, cfg.top, adaptive=adaptive, compensate=compensate)
        if sequence
        else FirstFoldExpert(robot, initial, cfg.top)
    )
    physics = CudaFold(robot, cloth, graph=graph)
    frames = []
    commands = []
    last = FINISH if sequence else END
    for i in range(last + 1):
        robot.data.qpos[:] = physics.data.qpos.numpy()[0]
        overlap = float(physics.overlap.numpy()[0])
        points = cloth.current.particle_q.numpy().copy()
        if not np.isfinite(points).all() or not np.isfinite(robot.data.qpos).all():
            raise FloatingPointError(f"Non-finite state at frame {i}")
        pins = cloth.grasp.pins.numpy()[0].copy()
        counts = cloth.grasp.pin_count.numpy()[0]
        pins[np.arange(pins.shape[1])[None, :] >= counts[:, None]] = -1
        poses = cloth.current.body_q.numpy()[:2]
        frames.append(
            {
                "particles": points,
                "pins": pins,
                "qpos": robot.data.qpos.copy(),
                "drivers": robot.data.qpos[robot.index],
                "arm_velocity": physics.data.qvel.numpy()[0, robot.index[:14]].copy(),
                "capture": poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(PAD_OFFSETS),
                "pad_table_overlap": overlap,
            }
        )
        if i == last:
            break
        if i == END:
            physics.pivot.lateral.fill_(1)
        before = len(policy.ik_error)
        action = policy.act(i, points)
        if len(policy.ik_error) == before:
            policy.ik_error.append(np.zeros(2))
        commands.append(action)
        physics.advance(action)
    wp.synchronize_device(device)
    trace = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    trace.update(
        fixed=ep.fixed[0], faces=cloth.faces, actions=np.stack(commands), ik_error=np.stack(policy.ik_error)
    )
    if isinstance(policy, SequenceExpert):
        trace.update({name: np.array(xyz) for name, xyz in policy.plan.items()})
    return trace


def trial_run(args: argparse.Namespace, index: int) -> dict:
    cfg, look = sample_scene(args.suite, args.seed, index, not args.no_assist)
    folder = args.output / f"trial_{index:03d}"
    folder.mkdir(exist_ok=args.resume)
    with wp.ScopedDevice(args.device):
        trace = rollout(
            cfg,
            args.device,
            args.dataset,
            args.urdf,
            graph=not args.eager,
            sequence=args.sequence,
            adaptive=args.adaptive,
            compensate=args.compensate,
        )
    version = 3 if args.compensate else 2 if args.adaptive else 1
    report = {
        "trial": index,
        "seed": args.seed,
        "suite": args.suite,
        "device": args.device,
        "gpu": wp.get_device(args.device).name,
        "rigid_solver": "mujoco_warp",
        "cloth_solver": "newton_style3d",
        "cuda_graph": not args.eager,
        "trajectory": f"episode6_sequence_v{version}" if args.sequence else "keypoint_first_fold_v4",
        **(
            {"sequence_limits": SEQUENCE_LIMITS, "stage_frames": [END, ALIGN_START, FINISH]}
            if args.sequence
            else {}
        ),
        "mode": "action",
        "urdf": str(args.urdf.resolve()),
        "frames": len(trace["particles"]),
        "fps": FPS,
        "physics_hz": FPS * SUBSTEPS,
        "visual_thickness_mm": 6.0,
        "setup": {**asdict(cfg), "top": cfg.top},
        "appearance": look,
        "limits": LIMITS,
        **grade(trace, cfg),
    }
    tmp = folder / "trace.tmp.npz"
    np.savez_compressed(tmp, **trace)
    tmp.replace(folder / "trace.npz")
    save_json(folder / "summary.json", report)
    print(f"{folder.name}  lift {report['lift_mm_lr']} mm  failed {report['failed_checks']}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=["position", "random", "reference", "generalize"], default="generalize"
    )
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument(
        "--successes",
        type=int,
        default=0,
        help="Stop after this many complete successes, up to --trials attempts.",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume an interrupted sequence collection at --output."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument(
        "--eager", action="store_true", help="Disable CUDA graph capture. Dynamics still use CUDA."
    )
    parser.add_argument("--no-assist", action="store_true")
    parser.add_argument(
        "--adaptive",
        action="store_true",
        help="Use span-dependent pull and reobserve the unheld hem during descent.",
    )
    parser.add_argument(
        "--compensate",
        action="store_true",
        help="Use the adaptive path with a final hem correction and outward gripper retreat (v3).",
    )
    parser.add_argument(
        "--sequence",
        action="store_true",
        help="Continue the live first fold through the right-hand fold and alignment.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.adaptive = args.adaptive or args.compensate
    if (args.successes or args.resume or args.adaptive) and not args.sequence:
        parser.error("--successes, --resume, --adaptive and --compensate require --sequence")
    if not 0 <= args.successes <= args.trials:
        parser.error("Success target must not exceed the number of attempts")
    if args.sequence and args.no_assist:
        parser.error("The Episode 6 sequence uses assisted grasping.")
    if min(args.workers, args.trials) < 1 or args.seed < 0:
        parser.error("Use positive --workers, --trials and a nonnegative --seed.")
    if args.suite == "reference" and args.trials != 1:
        parser.error("The reference scene has no randomness. Use --trials 1.")
    wp.init()
    if not wp.is_cuda_available():
        parser.error("CUDA unavailable. Both physics solvers require GPU access. No CPU fallback.")
    args.device = "cuda:0"
    if args.workers != 1:
        parser.error("Use one worker for the single GPU.")
    print("GPU:", wp.get_device(args.device).name, flush=True)
    if args.output is None:
        tag = "contact" if args.no_assist else "assist"
        if args.sequence:
            tag += "_sequence"
        if args.adaptive:
            tag += "_v3" if args.compensate else "_v2"
        args.output = ROOT / "outputs" / "cloid_towel_expert" / f"{args.suite}_{args.seed}_{tag}_cuda"
    print(f"{args.device}  {args.trials} rollouts  {args.output}", flush=True)
    if args.sequence:
        reports = collect(args, trial_run)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        reports = [trial_run(args, i) for i in range(args.trials)]
    result = {
        "trials": len(reports),
        "grasps": sum(r["grasp_success"] for r in reports),
        "folds": sum(r["fold_success"] for r in reports),
        "mean_corner_gap_mm": round(float(np.mean([r["first_fold"]["mean_gap_mm"] for r in reports])), 2),
        "mean_edge_gap_mm": round(
            float(np.mean([r["first_fold"]["mean_edge_xy_gap_mm"] for r in reports])), 2
        ),
        "worst_edge_gap_mm": max(r["first_fold"]["max_edge_xy_gap_mm"] for r in reports),
    }
    if args.sequence:
        result.update(
            first_folds=sum(r["first_success"] for r in reports),
            second_folds=sum(r["second_success"] for r in reports),
            aligned=result["folds"],
            target_successes=args.successes,
            target_met=result["folds"] >= args.successes,
            mean_second_hem_gap_mm=round(
                float(np.mean([r["second_fold"]["mean_hem_gap_mm"] for r in reports])), 2
            ),
            mean_final_hem_gap_mm=round(
                float(np.mean([r["alignment"]["mean_hem_gap_mm"] for r in reports])), 2
            ),
            mean_final_position_error_mm=round(
                float(np.mean([r["alignment"]["target_error_mm"] for r in reports])), 2
            ),
        )
    save_json(args.output / "results.json", {**result, "runs": reports})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
