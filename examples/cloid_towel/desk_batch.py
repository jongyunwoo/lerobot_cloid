"""Collect and verify paired endpoint trials followed by a separate random-desk batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from desk_physics import trial
from desk_randomization import MAIN, PILOT
from robot import DEFAULT_DATA, DEFAULT_URDF
from sequence_batch import STAGE_KEYS, configuration, save_json
from verify_expert import verify


def config(device: str, suite: str) -> dict:
    pilot = suite == PILOT
    cfg = configuration(
        argparse.Namespace(
            adaptive=True,
            compensate=True,
            suite=suite,
            seed=49 if pilot else 48,
            trials=6 if pilot else 1500,
            successes=0 if pilot else 1000,
            device=device,
            eager=device == "cpu",
            dataset=DEFAULT_DATA,
            urdf=DEFAULT_URDF,
        )
    )
    modules = ["desk_randomization.py", "desk_physics.py"]
    cfg["desk_implementation"] = hashlib.sha256(
        b"".join(Path(__file__).with_name(name).read_bytes() for name in modules)
    ).hexdigest()
    return cfg


def run_one(job: tuple[Path, str, int, int, str]) -> dict:
    folder, suite, seed, index, device = job
    done = folder / "summary.json"
    if not done.is_file():
        return trial(*job)
    report = json.loads(done.read_text())
    if (report["trial"], report["suite"], report["seed"], report["device"]) != (index, suite, seed, device):
        raise ValueError(f"Inconsistent saved trial {folder}")
    if not (folder / "trace.npz").is_file():
        raise ValueError(f"Missing trace {folder}")
    return report


def collect_desk(folder: Path, cfg: dict, workers: int) -> dict:
    """Cap the number of in-flight trials by the remaining successes, including on resume."""
    folder.mkdir(exist_ok=True, parents=True)
    meta = folder / "collection.json"
    if meta.exists():
        if json.loads(meta.read_text()) != cfg:
            raise ValueError(f"Collection configuration changed at {folder}")
    else:
        if list(folder.glob("trial_*")):
            raise ValueError(f"Missing collection configuration at {folder}")
        save_json(meta, cfg)
    target, attempts = cfg["target_successes"], cfg["max_trials"]
    counts = dict.fromkeys(STAGE_KEYS, 0)
    reports = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        while len(reports) < attempts and (not target or counts["fold_success"] < target):
            start = len(reports)
            size = min(workers, attempts - start)
            if target:
                size = min(size, target - counts["fold_success"])
            # Let the first pilot populate the shared Warp kernel cache before parallel CPU runs.
            if cfg["suite"] == PILOT and start == 0:
                size = 1
            jobs = [
                (folder / f"trial_{i:03d}", cfg["suite"], cfg["seed"], i, cfg["device"])
                for i in range(start, start + size)
            ]
            for report in pool.map(run_one, jobs):
                reports.append(report)
                for key in STAGE_KEYS:
                    counts[key] += int(report[key])
                met = counts["fold_success"] >= target if target else len(reports) == attempts
                save_json(
                    folder / "progress.json",
                    {
                        "completed": len(reports),
                        "max_trials": attempts,
                        "counts": counts,
                        "target_successes": target,
                        "finished": met or len(reports) == attempts,
                        "target_met": met,
                    },
                )
    batch = {
        "trials": len(reports),
        "grasps": counts["grasp_success"],
        "first_folds": counts["first_success"],
        "second_folds": counts["second_success"],
        "aligned": counts["fold_success"],
        "folds": counts["fold_success"],
        "target_successes": target,
        "target_met": counts["fold_success"] >= target,
        "runs": reports,
    }
    save_json(folder / "results.json", batch)
    verify(folder)
    passed = json.loads((folder / "stage_rates.json").read_text())["successful_traces"]
    if len(set(passed)) != batch["aligned"]:
        raise ValueError("Verified trace count mismatch")
    stats = {key: value for key, value in batch.items() if key != "runs"}
    stats["device"] = cfg["device"]
    stats["by_gap_cm"] = {}
    for lo, hi in [(5, 10), (10, 15), (15, 20)]:
        group = [
            r
            for r in reports
            if lo <= 100 * r["setup"]["gap_m"] < hi or (hi == 20 and r["setup"]["gap_m"] == 0.2)
        ]
        stats["by_gap_cm"][f"{lo}-{hi}"] = {
            "trials": len(group),
            "successes": sum(r["fold_success"] for r in group),
            "failures": dict(Counter(reason for r in group for reason in r["failed_checks"])),
        }
    save_json(folder / "verified.json", stats)
    return stats


def run(output: Path, cpu_workers: int = 6) -> None:
    import warp as wp

    wp.init()
    device = "cuda:0" if wp.is_cuda_available() else "cpu"
    # Keep solver choice fixed across restarts, even if hardware visibility changes.
    for name in ("pilot", "generalize"):
        path = output / name / "collection.json"
        if path.exists():
            device = json.loads(path.read_text())["device"]
            break
    if device != "cpu" and not wp.is_cuda_available():
        raise RuntimeError("Resume needs the original CUDA device")
    workers = 1 if device != "cpu" else cpu_workers
    print(f"Desk collection on {device}, {workers} worker(s)", flush=True)
    pilot = collect_desk(output / "pilot", config(device, PILOT), workers)
    print("Endpoint verification", pilot, flush=True)
    if not pilot["aligned"]:
        raise RuntimeError("No successful endpoint pilots. Inspect pilot results before collecting.")
    result = collect_desk(output / "generalize", config(device, MAIN), workers)
    if not result["target_met"]:
        raise RuntimeError("Collection exhausted its attempt budget without 1,000 successes")
    print("Desk batch verified", result, flush=True)
