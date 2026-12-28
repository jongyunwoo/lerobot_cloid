"""Sequential, restartable collection on one CUDA device. A summary commits a complete trace."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

STAGE_KEYS = ("grasp_success", "first_success", "second_success", "fold_success")


def save_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def configuration(args: argparse.Namespace) -> dict:
    # Prevent mixing controller/metric revisions within a resumed dataset.
    modules = (
        "run_expert",
        "expert",
        "alignment",
        "cuda_fold",
        "robot",
        "cloth",
        "desk",
        "fold_metrics",
        "sequence_expert",
        "sequence_metrics",
        "dojo_appearance",
    )
    digest = hashlib.sha256()
    for module in modules:
        digest.update(Path(__file__).with_name(module + ".py").read_bytes())
    return {
        "seed": args.seed,
        "adaptive": getattr(args, "adaptive", False),
        "compensate": getattr(args, "compensate", False),
        "suite": args.suite,
        "max_trials": args.trials,
        "target_successes": args.successes,
        "device": args.device,
        "eager": args.eager,
        "dataset": str(args.dataset.resolve()),
        "urdf": str(args.urdf.resolve()),
        "implementation": digest.hexdigest(),
    }


def collect(args: argparse.Namespace, trial: Callable[[argparse.Namespace, int], dict]) -> list[dict]:
    root = args.output
    config_path = root / "collection.json"
    config = configuration(args)
    if args.resume:
        if not config_path.is_file() or json.loads(config_path.read_text()) != config:
            raise ValueError(
                "Resume requires the original folder, seed, count, controller and solver settings."
            )
    else:
        root.mkdir(parents=True, exist_ok=False)
        save_json(config_path, config)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reports = []
        counts = dict.fromkeys(STAGE_KEYS, 0)
        for index in range(args.trials):
            folder = root / f"trial_{index:03d}"
            done = folder / "summary.json"
            if done.is_file():
                report = json.loads(done.read_text())
                if (
                    not (folder / "trace.npz").is_file()
                    or report["trial"] != index
                    or report["seed"] != args.seed
                ):
                    raise ValueError(f"Inconsistent saved trial {folder}")
            else:
                report = trial(args, index)
            reports.append(report)
            for key in counts:
                counts[key] += int(report[key])
            reached = bool(args.successes and counts["fold_success"] >= args.successes)
            progress = {
                "completed": index + 1,
                "max_trials": args.trials,
                "target_successes": args.successes,
                "counts": counts,
                "finished": reached or index + 1 == args.trials,
                "target_met": reached if args.successes else index + 1 == args.trials,
            }
            save_json(root / "progress.json", progress)
            if reached:
                break
        return reports
