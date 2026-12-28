"""Regression checks for the default episode 6 replay. Optionally compare two encoded videos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import numpy as np
from desk import Desk
from fold_metrics import first_fold, patch_intervals


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(folder: Path) -> dict[str, np.ndarray]:
    report = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "trace.npz") as src:
        trace = dict(src)
    assisted = report["setup"]["assisted"]
    is_fk = report["mode"] == "state"
    check(report["episode"] == 6 and report["frames"] == 421, "Use episode 6 and frames 0–420")
    check(all(np.isfinite(v).all() for v in trace.values()), "Non-finite replay value")
    check(trace["particles"].shape == (421, 2145, 3), "Unexpected cloth resolution")
    check(abs(report["mesh_mass_g"] - 150) < 0.01, "Unexpected cloth mass")
    setup = report["setup"]
    desk = Desk.from_report(setup)
    np.testing.assert_allclose([desk.table_width, desk.table_depth, desk.table_height], [1.2, 0.6, 0.75])
    np.testing.assert_allclose(desk.top, setup["top"])
    initial = trace["particles"][0]
    np.testing.assert_allclose(np.ptp(initial[:, :2], axis=0), [0.4, 0.8], atol=1e-6)
    check(
        np.all(np.abs(initial[:, :2] - desk.table[:2]) <= desk.table_half_extents[:2]),
        "Initial towel is hanging over the edge",
    )
    gap = float(trace["particles"][:, :, 2].min()) - desk.top
    overlap = float(trace["pad_table_overlap"].max())
    print(f"{folder.name}  min cloth clearance {1000 * gap:.2f} mm, max pad overlap {1000 * overlap:.2f} mm")
    # A recorded kinematic pose cannot be pushed back by table reaction forces.
    # Report intersections in the source trajectory separately from dynamic checks.
    if is_fk:
        if gap < 0 or overlap > 0:
            print("WARNING: recorded poses intersect the tabletop. Use action mode to evaluate contact.")
    else:
        check(overlap < 0.001, "Dynamic pad overlap exceeds 1 mm")
        check(gap > 0, "Dynamic cloth vertex below tabletop")
    if is_fk:
        np.testing.assert_allclose(trace["drivers"], trace["recorded"], atol=1e-6)
    error = np.linalg.norm(trace["wrist"] - trace["recorded_wrist"], axis=-1)
    check(error.max() < (0.001 if is_fk else 0.010), "Wrist trajectory error")
    check(np.flatnonzero((trace["actions"][:, -2:] > -0.39).all(axis=1))[0] == 203, "Closure event shifted")
    pins = trace["pins"]
    active = (pins >= 0).any(axis=2)
    if assisted:
        check(not active[:203].any(), "Premature attachment")
        check(active[226:380].all(), "Missing simultaneous hold")
        check(not active[410:].any(), "Patch failed to release")
        patches = [row[row >= 0] for row in pins[320]]
        check(not np.intersect1d(*patches).size, "Patches overlap")
        for side, patch in enumerate(patches):
            lift = trace["particles"][320, patch, 2] - trace["particles"][180, patch, 2]
            check(float(lift.mean()) > 0.12, f"Insufficient lift on side {side}")
    else:
        check(not active.any(), "No-assist replay contains pins")
    return trace


def verify_alignment(folder: Path) -> None:
    """Regression check for the full, assisted --align-first-fold example."""
    report = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "trace.npz") as src:
        trace = dict(src)
    check(report["episode"] == 6 and report["frames"] == 888, "Use all 888 frames of episode 6")
    check(all(np.isfinite(value).all() for value in trace.values()), "Non-finite replay value")
    setup = report["setup"]
    np.testing.assert_allclose(
        [setup["layer_gap"], report["visual_thickness_mm"], report["mesh_mass_g"]], [0.0075, 6, 150]
    )
    source, command = trace["source_actions"], trace["actions"]
    np.testing.assert_array_equal(command[:, 14:], source[:, 14:])
    np.testing.assert_array_equal(command[455:], source[455:])
    points, pins = trace["particles"], trace["pins"]
    check(points.shape == (888, 2145, 3), "Unexpected cloth frame count or resolution")
    desk = Desk.from_report(setup)
    # During the initial pull the near edge can hang below the tabletop outside its footprint.
    over = (np.abs(points[:, :, :2] - desk.table[:2]) <= desk.table_half_extents[:2]).all(axis=2)
    check(points[:, :, 2][over].min() > desk.top, "Cloth passed through the tabletop")
    check(trace["pad_table_overlap"].max() < 0.001, "Pad overlap exceeds 1 mm")
    holds = patch_intervals(points, pins)
    events = [(h["hand"], h["attach"], h["release"]) for h in holds]
    check(
        events == [("left", 220, 401), ("right", 220, 402), ("right", 524, 688), ("right", 761, 840)],
        f"Unexpected assisted holds {events}",
    )
    metrics = first_fold(points, 508, pins)
    check(metrics == report["first_fold"], "Saved and recomputed measurements differ")
    np.testing.assert_allclose(metrics["extent_xy_mm"], [200, 800], atol=10)
    check(max(metrics["corner_xy_gap_mm_lr"]) < 5, "First fold misses a corner by 5 mm or more in XY")
    np.testing.assert_allclose(metrics["corner_dz_mm_lr"], 1000 * setup["layer_gap"], atol=1.0)
    check(metrics["neighbor_dz_rms_mm"] < 2, "First fold has excessive variation in surface height")
    print(json.dumps({"first_fold": metrics, "holds": holds}, indent=2))


def compare(root: Path) -> None:
    target = root / "ep006_comparison.mp4"
    with (
        av.open(str(root / "ep006_action_assist/replay.mp4")) as left,
        av.open(str(root / "ep006_action_contact/replay.mp4")) as right,
        av.open(str(target), mode="w", options={"movflags": "+faststart"}) as output,
    ):
        a, b = left.streams.video[0], right.streams.video[0]
        check(a.average_rate == b.average_rate and a.frames == b.frames, "Mismatched video timing")
        check(a.width == b.width and a.height == b.height, "Mismatched video dimensions")
        expected = a.frames
        stream = output.add_stream("libx264", rate=a.average_rate)
        stream.width, stream.height, stream.pix_fmt = 2 * a.width, a.height, "yuv420p"
        stream.options = {"crf": "16", "preset": "fast"}
        for x, y in zip(left.decode(video=0), right.decode(video=0), strict=True):
            check(x.pts * x.time_base == y.pts * y.time_base, "Misaligned video frames")
            pair = np.concatenate([frame.to_ndarray(format="rgb24") for frame in (x, y)], axis=1)
            output.mux(stream.encode(av.VideoFrame.from_ndarray(pair, format="rgb24")))
        output.mux(stream.encode())
    with av.open(str(target)) as saved:
        check(sum(1 for _ in saved.decode(video=0)) == expected, "Short comparison video")
    print(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2] / "outputs/cloid_towel_desk"
    )
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--alignment", type=Path, help="Check the full ep006_action_assist retargeted run")
    args = parser.parse_args()
    if args.alignment is not None:
        verify_alignment(args.alignment)
        return
    root = args.root
    verify(root / "ep006_state_assist")
    action = verify(root / "ep006_action_assist")
    contact = verify(root / "ep006_action_contact")
    for key in ("actions", "qpos", "wrist", "capture"):
        np.testing.assert_allclose(action[key], contact[key], atol=1e-7)
    np.testing.assert_allclose(action["particles"][0], contact["particles"][0])
    for name, trace in (("assisted", action), ("contact only", contact)):
        offsets = trace["capture"][320, :, None] - trace["particles"][320]
        gap = np.linalg.norm(offsets, axis=-1).min(axis=1)
        print(f"{name}  frame 320 nearest particle distance L/R (mm) {(gap * 1000).round(2)}")
    print("Episode 6 state, action, release and no-assist checks passed.")
    if args.video:
        compare(root)


if __name__ == "__main__":
    main()
