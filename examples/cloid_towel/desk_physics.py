"""Continuous Episode 6 v3 replay for variable desks. No changes to the fixed-desk controller."""

from __future__ import annotations

import os
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("WARP_CACHE_PATH", str(Path(__file__).resolve().parents[2] / "outputs/cloid_warp_desk"))

import mujoco as mj
import numpy as np
import warp as wp
from cloth import Towel
from cuda_fold import CudaFold, CudaPivot
from desk_randomization import DeskScene, desk_sample, orient_base
from expert import END
from robot import DEFAULT_DATA, DEFAULT_URDF, FPS, PAD_OFFSETS, SUBSTEPS, Episode, Robot, load_episode
from run_expert import LIMITS, grade
from scipy.spatial.transform import Rotation
from sequence_batch import save_json
from sequence_expert import ALIGN_START, FINISH, SequenceExpert
from sequence_metrics import SEQUENCE_LIMITS


@lru_cache(maxsize=1)
def episode() -> Episode:
    return load_episode(DEFAULT_DATA, 6, 1)


def make_robot(cfg: DeskScene) -> Robot:
    robot = Robot(DEFAULT_URDF, episode(), cfg, kinematics_only=True)
    orient_base(robot.model, cfg.base_yaw_deg)
    mj.mj_kinematics(robot.model, robot.data)
    return robot


class CpuFold:
    """MuJoCo on CPU, with the v3 Warp grasp pivot and Newton Style3D on CPU."""

    def __init__(self, robot: Robot, cloth: Towel) -> None:
        self.robot = robot
        self.cloth = cloth
        self.pivot = CudaPivot(cloth.grasp)  # Warp kernel dispatch follows grasp.device.
        self.overlap = 0.0
        self.frames = 0
        mj.mj_forward(robot.model, robot.data)

    def advance(self, action: np.ndarray) -> None:
        robot = self.robot
        self.overlap = 0.0
        for _ in range(SUBSTEPS):
            robot.advance(action, "action")
            self.overlap = max(self.overlap, -float(robot.data.contact.dist.min(initial=0.0)))
            self.cloth.step(robot.poses(), robot.data.qpos[robot.index[14:]], pivot=self.pivot)
        self.frames += 1
        if self.frames % 2 == 0:
            self.cloth.solver.rebuild_bvh(self.cloth.current)


def rollout(cfg: DeskScene, device: str) -> dict[str, np.ndarray]:
    robot = make_robot(cfg)
    towel = Towel(cfg, robot.poses(), device=device)
    policy = SequenceExpert(robot, towel.current.particle_q.numpy().copy(), cfg.top, compensate=True)
    engine = CpuFold(robot, towel) if device == "cpu" else CudaFold(robot, towel)
    frames, commands = [], []
    for i in range(FINISH + 1):
        if isinstance(engine, CpuFold):
            overlap = engine.overlap
            velocity = robot.data.qvel[robot.index[:14]]
        else:
            robot.data.qpos[:] = engine.data.qpos.numpy()[0]
            overlap = float(engine.overlap.numpy()[0])
            velocity = engine.data.qvel.numpy()[0, robot.index[:14]]
        points = towel.current.particle_q.numpy().copy()
        if not np.isfinite(points).all() or not np.isfinite(robot.data.qpos).all():
            raise FloatingPointError(f"Nonfinite simulation at frame {i}")
        pins = towel.grasp.pins.numpy()[0].copy()
        counts = towel.grasp.pin_count.numpy()[0]
        pins[np.arange(pins.shape[1])[None, :] >= counts[:, None]] = -1
        poses = towel.current.body_q.numpy()[:2]
        frames.append(
            {
                "particles": points,
                "pins": pins,
                "qpos": robot.data.qpos.copy(),
                "drivers": robot.data.qpos[robot.index],
                "arm_velocity": velocity.copy(),
                "capture": poses[:, :3] + Rotation.from_quat(poses[:, 3:]).apply(PAD_OFFSETS),
                "pad_table_overlap": overlap,
            }
        )
        if i == FINISH:
            break
        if i == END:
            engine.pivot.lateral.fill_(1)
        before = len(policy.ik_error)
        action = policy.act(i, points)
        if len(policy.ik_error) == before:
            policy.ik_error.append(np.zeros(2))
        commands.append(action)
        engine.advance(action)
    wp.synchronize_device(device)
    trace = {k: np.stack([f[k] for f in frames]) for k in frames[0]}
    trace.update(
        fixed=episode().fixed[0],
        faces=towel.faces,
        actions=np.stack(commands),
        ik_error=np.stack(policy.ik_error),
    )
    trace.update({k: np.asarray(v) for k, v in policy.plan.items()})
    return trace


def trial(folder: Path, suite: str, seed: int, index: int, device: str) -> dict:
    cfg, look = desk_sample(suite, seed, index)
    folder.mkdir(exist_ok=True)
    if (folder / "summary.json").exists():
        raise FileExistsError(folder)
    with wp.ScopedDevice(device):
        trace = rollout(cfg, device)
    report = {
        "trial": index,
        "seed": seed,
        "suite": suite,
        "device": device,
        "gpu": wp.get_device(device).name if device != "cpu" else None,
        "rigid_solver": "mujoco" if device == "cpu" else "mujoco_warp",
        "cloth_solver": "newton_style3d",
        "cuda_graph": device != "cpu",
        "trajectory": "episode6_sequence_v3",
        "sequence_limits": SEQUENCE_LIMITS,
        "stage_frames": [END, ALIGN_START, FINISH],
        "mode": "action",
        "urdf": str(DEFAULT_URDF.resolve()),
        "frames": FINISH + 1,
        "fps": FPS,
        "physics_hz": FPS * SUBSTEPS,
        "visual_thickness_mm": 6.0,
        "setup": {**asdict(cfg), "top": cfg.top},
        "appearance": look,
        "limits": LIMITS,
        "coordinates": "desk_axes_at_base_origin",
        "base_yaw_deg": cfg.base_yaw_deg,
        "table_center_in_base_m": cfg.to_base(np.asarray(cfg.table[:2])).tolist(),
        **grade(trace, cfg),
    }
    tmp = folder / "trace.tmp.npz"
    np.savez_compressed(tmp, **trace)
    tmp.replace(folder / "trace.npz")
    save_json(folder / "summary.json", report)
    print(
        f"{suite}/{folder.name} {device} gap={cfg.gap_m * 100:.1f}cm "
        f"yaw={cfg.table_yaw_deg:.2f} failed={report['failed_checks']}",
        flush=True,
    )
    return report
