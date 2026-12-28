"""Offline tests of material correspondences and batch bookkeeping. No dynamics are stepped."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from cloth import Setup
from fold_metrics import MaterialGrid
from sequence_batch import collect, save_json
from sequence_expert import RIGHT_EDGE_Y, compensated_landing, crease_pick, second_pick
from sequence_metrics import SEQUENCE_LIMITS, folded_geometry
from verify_expert import shape_failures


class GeometryChecks(unittest.TestCase):
    def test_hem_correction_uses_signed_offset_and_respects_reach(self) -> None:
        hems = np.zeros((2, 5, 3))
        hems[0, :, :2] = [0.015, -0.060]
        initial = hems.copy()
        goal = np.array([0.650, 0.190])
        np.testing.assert_allclose(compensated_landing(hems, goal), [0.636, 0.222])
        np.testing.assert_allclose(compensated_landing(hems[::-1], goal), goal)
        np.testing.assert_array_equal(hems, initial)
        np.testing.assert_array_equal(goal, [0.650, 0.190])
        # Same relative geometry at a different table location.
        shifted = hems + [0.610, 0.120, 0.740]
        np.testing.assert_allclose(compensated_landing(shifted, goal), [0.636, 0.222])
        np.testing.assert_allclose(compensated_landing(hems, np.array([0.674, 0.220])), [0.660, 0.2295])
        np.testing.assert_allclose(compensated_landing(hems, np.array([0.595, 0.222])), [0.595, 0.242])

    def test_shape_breakdown(self) -> None:
        stats = {
            "mean_hem_gap_mm": 50,
            "layer_fraction": 0.80,
            "extent_error_mm": 60,
            "height_mm": 80,
            "on_table": True,
        }
        self.assertFalse(shape_failures(stats, SEQUENCE_LIMITS))
        stats.update(mean_hem_gap_mm=50.01, layer_fraction=0.79)
        self.assertEqual(shape_failures(stats, SEQUENCE_LIMITS), ["hem_gap", "layers"])
        stats.update(extent_error_mm=61, height_mm=81, on_table=False)
        self.assertEqual(
            shape_failures(stats, SEQUENCE_LIMITS), ["hem_gap", "layers", "extent", "height", "on_table"]
        )

    def test_fold_and_orientation(self) -> None:
        for cfg in (Setup(), Setup(width=0.391, length=0.754, yaw_deg=-12)):
            initial = cfg.initial_points()
            ids = MaterialGrid.from_points(initial).indices
            flat = initial[ids]
            self.assertLess(folded_geometry(flat, cfg)["layer_fraction"], 0.01)
            x = np.linspace(-cfg.width / 2, cfg.width / 2, ids.shape[1])[None, :]
            y = np.linspace(-cfg.length / 2, cfg.length / 2, len(ids))[:, None]
            grid = flat.copy()
            grid[:, :, 0] = 0.55 + np.abs(x)
            grid[:, :, 1] = y
            grid[:, :, 2] = cfg.top + 0.004 + (x < 0) * 0.0075
            before = grid.copy()
            pick, j = second_pick(grid, cfg.top)
            np.testing.assert_array_equal(grid, before)
            for vertex in grid[0, [j, -1 - j]]:
                self.assertLess(np.linalg.norm(vertex - pick), 0.010)
            grid[:, :, 1] = RIGHT_EDGE_Y + np.abs(y)
            grid[:, :, 2] = cfg.top + 0.004 + np.where(y < 0, 2 + (x > 0), x < 0) * 0.0075
            stats = folded_geometry(grid, cfg)
            self.assertEqual(stats["mean_hem_gap_mm"], 0)
            self.assertEqual(stats["layer_fraction"], 1)
            self.assertLess(stats["target_error_mm"], 10)
            self.assertLess(abs(crease_pick(grid, cfg.top)[1] - RIGHT_EDGE_Y), 0.015)
            grid[:, :, 2] = 2 * cfg.top + 0.035 - grid[:, :, 2]
            self.assertEqual(folded_geometry(grid, cfg)["layer_fraction"], 0)


class CollectionChecks(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.args = argparse.Namespace(
            output=Path(work.name) / "batch",
            seed=44,
            suite="generalize",
            trials=1000,
            successes=0,
            resume=False,
            device="mock",
            eager=False,
            dataset=Path("."),
            urdf=Path("."),
        )
        self.calls: list[int] = []

    def trial(self, args: argparse.Namespace, i: int) -> dict:
        self.calls.append(i)
        # Dummy metadata for the queue only. No records leave the temporary directory.
        report = {
            "trial": i,
            "seed": args.seed,
            "grasp_success": True,
            "first_success": True,
            "second_success": True,
            "fold_success": bool(i % 2),
        }
        folder = args.output / f"trial_{i:03d}"
        folder.mkdir(exist_ok=True)
        (folder / "trace.npz").touch()
        save_json(folder / "summary.json", report)
        return report

    def test_thousand_attempts_and_resume(self) -> None:
        def interrupted(args: argparse.Namespace, i: int) -> dict:
            if i == 17:
                (args.output / "trial_017").mkdir()
                raise InterruptedError
            return self.trial(args, i)

        with self.assertRaises(InterruptedError):
            collect(self.args, interrupted)
        self.args.resume = True
        reports = collect(self.args, self.trial)
        self.assertEqual(self.calls, list(range(1000)))
        self.assertEqual(sum(r["fold_success"] for r in reports), 500)
        self.args.adaptive = True
        with self.assertRaises(ValueError):
            collect(self.args, self.trial)
        self.args.adaptive = False
        self.args.compensate = True
        with self.assertRaises(ValueError):
            collect(self.args, self.trial)
        self.args.compensate = False
        self.args.seed = 45
        with self.assertRaises(ValueError):
            collect(self.args, self.trial)

    def test_target_and_attempt_limit(self) -> None:
        self.args.successes = 10
        self.assertEqual(len(collect(self.args, self.trial)), 20)
        self.args.output = self.args.output.parent / "capped"
        self.args.trials = 15
        self.assertEqual(len(collect(self.args, self.trial)), 15)
        self.assertFalse(json.loads((self.args.output / "progress.json").read_text())["target_met"])


if __name__ == "__main__":
    unittest.main()
