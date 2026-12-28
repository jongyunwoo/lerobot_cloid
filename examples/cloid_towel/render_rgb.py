"""Replay committed trials from three optical cameras, without running physics."""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import av
import cv2
import mujoco as mj
import numpy as np
from desk import Desk
from dojo_appearance import DojoAppearance
from OpenGL import GL
from render import boundary, scene, update_sheet, update_visual_poses
from robot import FPS

CAMERAS = ("top_head", "hand_left", "hand_right")
DEFAULT_RUN = Path("outputs/cloid_towel_expert/sequence_v3_seed47_1000/generalize")
RIG = Path(__file__).with_name("episode6_cameras.json")


def rays(spec: dict) -> np.ndarray:
    """Backproject distorted pixels into the optical frame (+X right, +Y down, +Z forward)."""
    w, h = spec["size"]
    fx, fy, cx, cy = spec["fx_fy_cx_cy"]
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]], dtype=float)
    d = np.asarray(spec["D"], dtype=float)
    pixels = np.indices((h, w), dtype=np.float64)[::-1].transpose(1, 2, 0).copy().reshape(-1, 1, 2)
    if spec["model"] == "opencv_fisheye":
        uv = cv2.fisheye.undistortPoints(pixels, k, d)
    elif spec["model"] == "opencv_brown":
        uv = cv2.undistortPointsIter(pixels, k, d, None, None, (3, 60, 1e-6))
    else:
        raise ValueError(f"Unsupported lens model {spec['model']}")
    if not np.isfinite(uv).all() or np.max(np.abs(uv)) > 100:
        raise ValueError("Lens model does not invert over the full image")
    return np.dstack((uv.reshape(h, w, 2), np.ones((h, w))))


@dataclass
class Tile:
    region: tuple[slice, slice]
    axes: np.ndarray
    focal: float
    mapping: np.ndarray
    pixels: np.ndarray

    @classmethod
    def create(cls, field: np.ndarray, region: tuple[slice, slice], focal: float) -> Tile:
        # Split only the very wide fisheye to avoid a huge rectilinear buffer at the corners.
        rows, cols = region
        forward = field[(rows.start + rows.stop) // 2, (cols.start + cols.stop) // 2].copy()
        if rows.stop == field.shape[0] and rows.start == 0:
            forward[:] = [0, 0, 1]
        forward /= np.linalg.norm(forward)
        right = np.cross([0, 1, 0], forward)
        right /= np.linalg.norm(right)
        axes = np.column_stack((right, np.cross(forward, right), forward))
        vectors = field[region] @ axes
        if vectors[..., 2].min() <= 0:
            raise ValueError("Camera tile contains rays behind the image plane")
        xy = focal * vectors[..., :2] / vectors[..., 2:]
        half = np.ceil(np.abs(xy).max(axis=(0, 1))).astype(int) + 2
        w, h = 2 * half
        mapping = (xy + half - 0.5).astype(np.float32)
        return cls(region, axes, focal, mapping, np.empty((h, w, 3), np.uint8))

    def draw(self, renderer: mj.Renderer, center: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        h, w = self.pixels.shape[:2]
        orientation = rotation @ self.axes
        for eye in renderer.scene.camera:
            eye.pos[:] = center
            eye.forward[:] = orientation[:, 2]
            eye.up[:] = -orientation[:, 1]
            eye.frustum_center = eye.frustum_width = 0
            eye.frustum_top = eye.frustum_near * h / (2 * self.focal)
            eye.frustum_bottom = -eye.frustum_top
        rect = mj.MjrRect(0, 0, w, h)
        context = renderer._mjr_context
        mj.mjr_render(rect, renderer.scene, context)
        mj.mjr_readPixels(self.pixels, None, rect, context)
        return cv2.remap(self.pixels[::-1], self.mapping, None, cv2.INTER_LINEAR)


def projections(rig: dict) -> dict[str, list[Tile]]:
    result = {}
    for key in CAMERAS:
        spec = rig[key]
        field = rays(spec)
        w, h = spec["size"]
        n = 2 if spec["model"] == "opencv_fisheye" else 1
        f = max(spec["fx_fy_cx_cy"][:2])
        result[key] = [
            Tile.create(field, (slice(j * h // n, (j + 1) * h // n), slice(i * w // n, (i + 1) * w // n)), f)
            for j in range(n)
            for i in range(n)
        ]
    return result


def view(
    model: mj.MjModel, data: mj.MjData, renderer: mj.Renderer, spec: dict, tiles: list[Tile]
) -> np.ndarray:
    body = data.body(spec["link"])
    mount = np.asarray(spec["link_T_optical"])
    rotation = body.xmat.reshape(3, 3)
    center = body.xpos + rotation @ mount[:3, 3]
    # Hide the local camera housing that surrounds the lens, but keep the opposing one.
    hide = model.geom_bodyid == body.id
    alpha = model.geom_rgba[hide, 3].copy()
    model.geom_rgba[hide, 3] = 0
    renderer.update_scene(data)
    model.geom_rgba[hide, 3] = alpha
    w, h = spec["size"]
    rgb = np.empty((h, w, 3), np.uint8)
    for tile in tiles:
        rgb[tile.region] = tile.draw(renderer, center, rotation @ mount[:3, :3])
    return rgb


def replay(
    source: Path,
    dest: Path,
    rig: dict,
    tiles: dict[str, list[Tile]],
    frames: list[int] | None,
    compare: bool = False,
) -> None:
    report = json.loads((source / "summary.json").read_text())
    cpu_desk = report["device"] == "cpu" and report["suite"] in ("desk_generalize", "desk_endpoints")
    if (
        not report["fold_success"]
        or report["fps"] != FPS
        or not (report["device"].startswith("cuda") or cpu_desk)
    ):
        raise ValueError(f"Expected a successful {FPS} Hz trace at {source}")
    with np.load(source / "trace.npz") as src:
        fixed, points, faces, qpos = (src[k] for k in ("fixed", "particles", "faces", "qpos"))
    if not len(points) == len(qpos) == report["frames"]:
        raise ValueError("Trace length mismatch")
    appearance = report["appearance"]
    dojo = DojoAppearance.sample(
        appearance["base_seed"], report["trial"], Path.home() / "clothdojo.github.io/data/visual-assets"
    )
    if json.loads(json.dumps(dojo.metadata()["layout"])) != appearance["layout"]:
        raise ValueError("Installed ClothDojo layout does not match the trace")
    urdf = Path(report["urdf"])
    model = scene(
        urdf,
        fixed,
        points[0],
        faces,
        Desk.from_report(report["setup"]),
        dojo=dojo,
        enclose=True,
        base_yaw_deg=report.get("base_yaw_deg", 0.0),
    )
    for geom, body in enumerate(model.geom_bodyid):
        if body and not model.body(body).name.startswith(("arm_", "gripper_")):
            model.geom_rgba[geom, 3] = 0
    if compare:
        from robot import DEFAULT_DATA, Robot, load_episode

        episode = load_episode(DEFAULT_DATA, 6, 887)
        robot = Robot(urdf, episode, kinematics_only=True)
        if not np.allclose(episode.fixed[0], fixed):
            raise ValueError("Episode 6 head/waist pose differs from this trace")
        qpos = episode.state @ robot.map.T + robot.zero
        for name in ["front", "back", "rim"]:
            model.geom(name).rgba[3] = 0
    model.vis.map.znear = 0.003
    shapes = [t.pixels.shape for group in tiles.values() for t in group]
    height = model.vis.global_.offheight = max(s[0] for s in shapes)
    width = model.vis.global_.offwidth = max(s[1] for s in shapes)
    data, edges = mj.MjData(model), boundary(faces)
    indices = frames if frames is not None else range(len(qpos))
    if not indices or min(indices) < 0 or max(indices) >= len(qpos):
        raise ValueError(f"Invalid frame, expected 0..{len(qpos) - 1}")
    with mj.Renderer(model, height=height, width=width) as renderer, ExitStack() as stack:
        gpu = GL.glGetString(GL.GL_RENDERER).decode()
        print(f"{source.name} | {gpu} | {len(indices)} frames", flush=True)
        if os.environ["MUJOCO_GL"] == "egl" and "nvidia" not in gpu.lower():
            raise RuntimeError(f"Expected NVIDIA EGL, got {gpu}")
        outputs = {}
        if frames is None:
            for key in CAMERAS:
                video = stack.enter_context(av.open(str(dest / f"{key}.mp4"), mode="w"))
                stream = video.add_stream("libx264", rate=FPS)
                stream.width, stream.height = rig[key]["size"]
                stream.pix_fmt = "yuv420p"
                stream.thread_count = 2
                stream.options = {"preset": "fast", "crf": "17"}
                outputs[key] = video, stream
        for i in indices:
            data.qpos[:] = qpos[i]
            update_visual_poses(model, data)
            if not compare:
                update_sheet(
                    model,
                    renderer._mjr_context,
                    points[i],
                    faces,
                    report["visual_thickness_mm"] / 1000,
                    edges,
                )
            for key in CAMERAS:
                rgb = view(model, data, renderer, rig[key], tiles[key])
                if frames is not None:
                    if not cv2.imwrite(str(dest / f"{key}_{i:03d}.png"), rgb[:, :, ::-1]):
                        raise OSError("Cannot save preview")
                else:
                    video, stream = outputs[key]
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                    frame.pts = i
                    video.mux(stream.encode(frame))
            if frames is None and (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(qpos)}", flush=True)
        for video, stream in outputs.values():
            video.mux(stream.encode())
    meta = {
        "source": str(source.resolve()),
        "rig": rig,
        "renderer": gpu,
        "fps": FPS,
        "frames": len(indices),
        "indices": frames,
        "episode6_fk_only": compare,
        "appearance": dojo.metadata(),
    }
    (dest / "render.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", type=Path, default=DEFAULT_RUN, help="Collection containing trial_NNN folders"
    )
    parser.add_argument("--rig", type=Path, default=RIG)
    parser.add_argument("--output", type=Path, default=Path("outputs/cloid_rgb/sequence_v3_seed47"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trial", type=int, help="Single successful trial number")
    group.add_argument("--limit", type=int, help="Render the first N successes, including existing videos")
    parser.add_argument("--follow", action="store_true", help="Wait for the next trial up to --limit")
    parser.add_argument("--frames", type=int, nargs="+", help="Preview only these indices as raw PNGs")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Render real Episode 6 joint states without cloth (preview only)",
    )
    args = parser.parse_args()
    if args.follow and args.limit is None:
        parser.error("--follow requires --limit")
    if args.frames and args.trial is None:
        parser.error("Select a single --trial for previews")
    if args.compare and not args.frames:
        parser.error("--compare requires --frames")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.output.resolve().is_relative_to(args.run.resolve()):
        parser.error("Keep RGB outside the source collection")
    if not args.frames and os.environ["MUJOCO_GL"] != "egl":
        parser.error("Video collection requires NVIDIA EGL")
    if not (args.run / "collection.json").is_file():
        parser.error(f"No collection.json in {args.run}")
    rig = json.loads(args.rig.read_text())
    cv2.setNumThreads(1)
    tiles = projections(rig)
    args.output.mkdir(parents=True, exist_ok=True)
    count = 0
    index = args.trial if args.trial is not None else 0
    while True:
        source = args.run / f"trial_{index:03d}"
        summary = source / "summary.json"
        if not summary.is_file():
            if args.trial is not None:
                raise SystemExit(f"Trial has not committed yet: {source}")
            progress = args.run / "progress.json"
            finished = progress.is_file() and json.loads(progress.read_text())["finished"]
            if not args.follow or finished:
                if summary.is_file():
                    continue
                print(f"Stopped at {count}/{args.limit} successes. No more committed trials.")
                break
            time.sleep(20)
            continue
        report = json.loads(summary.read_text())
        if not report["fold_success"]:
            if args.trial is not None:
                raise SystemExit(f"{source.name} failed the final success check")
            index += 1
            continue
        name = source.name
        if args.frames:
            name += "_fk" if args.compare else "_preview"
            name += "_" + "_".join(map(str, args.frames))
        dest = args.output / name
        if dest.exists():
            meta = json.loads((dest / "render.json").read_text())
            paths = (
                [f"{k}_{i:03d}.png" for k in CAMERAS for i in args.frames]
                if args.frames
                else [f"{k}.mp4" for k in CAMERAS]
            )
            if (
                meta["source"] != str(source.resolve())
                or meta["rig"] != rig
                or meta["indices"] != args.frames
                or meta["episode6_fk_only"] != args.compare
                or any(not (dest / p).is_file() or not (dest / p).stat().st_size for p in paths)
            ):
                raise SystemExit(f"Existing output incompatible or incomplete. Select a new --output: {dest}")
            print(f"Already rendered {dest}", flush=True)
        else:
            with TemporaryDirectory(dir=args.output, prefix=".render-") as temp:
                replay(source, Path(temp), rig, tiles, args.frames, args.compare)
                Path(temp).rename(dest)
            print(f"Saved {dest}", flush=True)
        count += 1
        if args.trial is not None or count == args.limit:
            break
        index += 1


if __name__ == "__main__":
    main()
