"""Read-only gate on the seed 47 job. One local runner holds the follow-up lock."""

from __future__ import annotations

import argparse
import fcntl
import json
import time
from datetime import datetime
from pathlib import Path

from sequence_batch import save_json

ROOT = Path(__file__).resolve().parents[2] / "outputs/cloid_towel_expert"
PREVIOUS = ROOT / "sequence_v3_seed47_1000"
OUTPUT = ROOT / "desk_v3_seed48_1000"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def predecessor(source: Path) -> tuple[bool, str]:
    folder = source / "generalize"
    config = read(folder / "collection.json")
    if (config["seed"], config["target_successes"], config["suite"]) != (47, 1000, "generalize"):
        raise ValueError("Unexpected predecessor")
    progress = read(folder / "progress.json")
    successes = progress["counts"]["fold_success"]
    if not progress["finished"]:
        return False, f"seed47 {successes}/1000, {progress['completed']} trials"
    if not progress["target_met"] or successes != 1000:
        raise RuntimeError("Predecessor stopped below its target")
    # The original script holds this lock through verification and its final success-count check.
    with (source / ".collect.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False, "seed47 verifying"
        rates = folder / "stage_rates.json"
        if not rates.exists() or "Verified all 1000 successes" not in (source / "run.log").read_text():
            return False, "seed47 verification not confirmed"
        passed = read(rates)["successful_traces"]
        if len(passed) != 1000 or len(set(passed)) != 1000:
            raise ValueError("Seed 47 verification count mismatch")
        if not all((folder / name).is_file() for name in passed):
            raise ValueError("A verified predecessor trace is missing")
        return True, "seed47 verified 1000/1000"


def state(stage: str, message: str) -> None:
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    save_json(OUTPUT / "queue.json", {"time": now, "stage": stage, "message": message})
    print(now, stage, message, flush=True)


def completed() -> bool:
    result = OUTPUT / "generalize/verified.json"
    if not result.exists():
        return False
    report = read(result)
    return report["target_met"] and report["aligned"] == report["target_successes"] == 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["status", "wait", "run"])
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".queue.lock").open("a") as lock:
        active = False
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            active = True
        if args.mode == "status":
            print("lock_held", active)
            print("previous", predecessor(PREVIOUS)[1])
            for name in [
                "queue.json",
                "pilot/progress.json",
                "pilot/verified.json",
                "generalize/progress.json",
                "generalize/verified.json",
            ]:
                if (OUTPUT / name).exists():
                    print(name, read(OUTPUT / name))
            return
        if active or completed():
            print("Already active or complete", flush=True)
            return
        try:
            last = None
            while True:
                ready, detail = predecessor(PREVIOUS)
                if ready:
                    break
                if detail != last:
                    state("waiting", detail)
                    last = detail
                if args.mode == "run":
                    return
                time.sleep(45)
            state("running", detail)
            from desk_batch import run

            run(OUTPUT)
            if not completed():
                raise RuntimeError("Missing verified result")
            state("complete", "seed48 verified 1000/1000")
        except BaseException as exc:
            state("interrupted", f"{type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
