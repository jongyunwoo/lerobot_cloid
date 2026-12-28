"""Episode 6 only. Track the visible white towel boundary in the 640x400 head video."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

WINDOWS = ((220, 265), (524, 563))


def boundary_pixel(rgb: np.ndarray, window: int) -> float:
    """Track the far edge downwards, then the left edge rightwards in fixed, unobstructed strips."""
    if rgb.shape != (400, 640, 3):
        raise ValueError("Only the original 640x400 Episode 6 video is supported.")
    if window == 0:
        # Search down each column near the centre of the far edge.
        crop, offset = rgb[248:295, 280:361], 248
    elif window == 1:
        # Search across rows just above the stationary left gripper.
        crop, offset = rgb[267:274, 129:310], 129
    else:
        raise ValueError("Unknown pull window")
    mask = (crop.min(axis=2) > 128) & (crop[:, :, 2] > 0.92 * crop[:, :, 0])
    valid = mask.any(axis=window)
    if valid.mean() < 0.5:
        raise ValueError("Towel boundary obscured or out of the calibrated image strip.")
    return float(np.median(mask.argmax(axis=window)[valid]) + offset)


def track(root: Path) -> list[tuple[int, int, str, float, float]]:
    key = "videos/observation.images.top_head/"
    rows = pq.read_table(root / "meta/episodes", filters=[("episode_index", "=", 6)]).to_pylist()
    (episode,) = rows
    path = (
        root
        / key
        / f"chunk-{episode[key + 'chunk_index']:03d}"
        / f"file-{episode[key + 'file_index']:03d}.mp4"
    )
    first = round(episode[key + "from_timestamp"] * 30)
    samples = []
    origins: dict[int, float] = {}
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if stream.average_rate != 30 or episode["length"] != 888:
            raise ValueError("Expected the 888-frame recording at 30 Hz.")
        stream.thread_count = 2
        video.seek(int((first + WINDOWS[0][0] - 1) / (30 * stream.time_base)), stream=stream)
        for frame in video.decode(video=0):
            i = round(frame.time * 30) - first
            if i > WINDOWS[-1][1]:
                break
            for window, (start, end) in enumerate(WINDOWS):
                if start <= i <= end:
                    pixel = boundary_pixel(frame.to_ndarray(format="rgb24"), window)
                    origin = origins.setdefault(window, pixel)
                    samples.append((window + 1, i, ("v", "u")[window], pixel, pixel - origin))
    if [r[1] for r in samples] != [i for a, b in WINDOWS for i in range(a, b + 1)]:
        raise ValueError("Missing or duplicated head camera frames.")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path.home() / "datasets/cloid_towel_folding")
    rows = track(parser.parse_args().dataset)
    writer = csv.writer(sys.stdout)
    writer.writerow(["pull", "frame", "axis", "pixel", "travel_px"])
    writer.writerows(rows)


if __name__ == "__main__":
    main()
