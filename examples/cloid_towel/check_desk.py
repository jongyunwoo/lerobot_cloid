"""Check table frames, gripper reach, job sequencing and resume without advancing dynamics."""

from __future__ import annotations

import fcntl
import tempfile
import unittest
from pathlib import Path

import numpy as np
from desk_physics import make_robot
from desk_queue import predecessor
from desk_randomization import BASE_FRONT_M, MAIN, MARGIN_M, PILOT, desk_sample
from run_expert import LIMITS
from sequence_batch import save_json
from sequence_expert import SequenceExpert


class PoseChecks(unittest.TestCase):
    def test_desk_pose_and_initial_support(self) -> None:
        gaps = []
        for trial in range(1500):
            cfg, look = desk_sample(MAIN, 48, trial)
            self.assertEqual(look["layout"]["cloth"]["material"], "terry_cloth")
            a = np.deg2rad(cfg.table_yaw_deg)
            center = cfg.to_base(np.asarray(cfg.table[:2]))
            # Intersect the forward ray in base coordinates with the near edge.
            gap = center[0] + center[1] * np.tan(a) - cfg.table_depth / (2 * np.cos(a)) - BASE_FRONT_M
            self.assertAlmostEqual(gap, cfg.gap_m)
            self.assertAlmostEqual(center[1], cfg.lateral_m)
            self.assertLessEqual(abs(center[1]), 0.05)
            self.assertLessEqual(abs(cfg.table_yaw_deg), 3.0)
            clearance = cfg.table_half_extents[:2] - np.abs(cfg.initial_points()[:, :2] - cfg.table[:2])
            self.assertGreaterEqual(clearance.min(), MARGIN_M - 1e-6)
            gaps.append(gap)
        self.assertGreaterEqual(min(gaps), 0.05)
        self.assertLessEqual(max(gaps), 0.20)
        self.assertTrue(np.all(np.histogram(gaps, [0.05, 0.10, 0.15, 0.20])[0] > 0))

    def test_endpoint_pairs_and_first_grasp_ik(self) -> None:
        rest = make_robot(desk_sample(PILOT, 49, 0)[0]).poses()
        for i in range(6):
            cfg, _ = desk_sample(PILOT, 49, i)
            initial = cfg.initial_points().astype(np.float32)
            if i % 2 == 0:
                near = initial
            else:
                np.testing.assert_allclose(
                    initial,
                    near
                    + [
                        0.15 * np.cos(np.deg2rad(cfg.table_yaw_deg)),
                        -0.15 * np.sin(np.deg2rad(cfg.table_yaw_deg)),
                        0,
                    ],
                    atol=1e-6,
                )
            robot = make_robot(cfg)
            np.testing.assert_allclose(cfg.to_base(robot.poses()[:, :2]), rest[:, :2], atol=1e-7)
            policy = SequenceExpert(robot, initial, cfg.top, compensate=True)
            for frame in range(115):
                policy.act(frame, initial)
            self.assertLessEqual(float(np.max(policy.ik_error)) * 1000, LIMITS["max_ik_error_mm"])


class QueueChecks(unittest.TestCase):
    def test_wait_for_verified_unique_predecessor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "generalize"
            folder.mkdir()
            save_json(
                folder / "collection.json", {"seed": 47, "target_successes": 1000, "suite": "generalize"}
            )
            progress = {
                "completed": 1100,
                "finished": False,
                "target_met": False,
                "counts": {"fold_success": 999},
            }
            save_json(folder / "progress.json", progress)
            self.assertFalse(predecessor(root)[0])
            progress.update(finished=True, target_met=True, counts={"fold_success": 1000})
            save_json(folder / "progress.json", progress)
            with (root / ".collect.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.assertFalse(predecessor(root)[0])
            self.assertFalse(predecessor(root)[0])
            (root / "run.log").write_text("Verified all 1000 successes\n")
            rates = folder / "stage_rates.json"
            save_json(rates, {"successful_traces": ["trial_001/trace.npz"] * 1000})
            with self.assertRaises(ValueError):
                predecessor(root)
            paths = [f"trial_{i:03d}/trace.npz" for i in range(1000)]
            save_json(rates, {"successful_traces": paths})
            for path in paths:
                (folder / path).parent.mkdir()
                (folder / path).touch()
            self.assertTrue(predecessor(root)[0])
            (folder / paths[-1]).unlink()
            with self.assertRaises(ValueError):
                predecessor(root)


if __name__ == "__main__":
    unittest.main()
