"""Headless MuJoCo rendering of the saved robot articulation and actual Style3D vertices."""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

os.environ.setdefault("MUJOCO_GL", "osmesa")

import av
import mujoco as mj
import numpy as np
from desk import Desk
from PIL import Image, ImageDraw, ImageFont
from robot import FPS, build_xml, nums, pose

if TYPE_CHECKING:
    from dojo_appearance import DojoAppearance

WIDTH, HEIGHT = 960, 600


def collada(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the single-node metre Z-up COLLADA files in the Omnipicker description."""
    root = ET.parse(path)
    xyz = np.fromstring(root.find(".//{*}float_array").text, sep=" ").reshape(-1, 3)
    mat = np.fromstring(root.find(".//{*}matrix").text, sep=" ").reshape(4, 4)
    faces = []
    for group in root.findall(".//{*}triangles") + root.findall(".//{*}polylist"):
        count = group.find("{*}vcount")
        if count is not None and set(count.text.split()) != {"3"}:
            raise ValueError(f"Non-triangle geometry in {path}")
        stride = 1 + max(int(node.get("offset")) for node in group.findall("{*}input"))
        flat = np.fromstring(group.find("{*}p").text, sep=" ", dtype=int)
        faces.append(flat[::stride].reshape(-1, 3))
    return xyz @ mat[:3, :3].T + mat[:3, 3], np.vstack(faces)


def boundary(faces: np.ndarray) -> np.ndarray:
    """Oriented triangle edges with exactly one incidence on the cloth."""
    edges = np.concatenate([faces[:, [j, (j + 1) % 3]] for j in range(3)])
    _, ix, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    return edges[ix[counts == 1]]


def sidewall(points: np.ndarray, offsets: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Join the front and back along the free rim, including the folded contours."""
    a, b = edges.T
    upper, lower = points + offsets, points - offsets
    vertices = np.stack((upper[a], lower[a], lower[b], upper[b]), axis=1)
    normal = np.cross(points[b] - points[a], offsets[a] + offsets[b])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
    return vertices.reshape(-1, 3), np.repeat(normal, 4, axis=0)


def scene(
    urdf: Path,
    fixed: np.ndarray,
    points: np.ndarray,
    faces: np.ndarray,
    desk: Desk,
    appearance: dict | None = None,
    dojo: DojoAppearance | None = None,
    *,
    enclose: bool = False,
    base_yaw_deg: float = 0.0,
) -> mj.MjModel:
    if dojo is not None:
        appearance = None  # Suppress the legacy random RGB tints.
    xml, _, _ = build_xml(urdf, fixed)
    asset = ET.SubElement(xml, "asset")
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "global", offwidth=str(WIDTH), offheight=str(HEIGHT), fovy="36")
    ET.SubElement(visual, "quality", shadowsize="1536", offsamples="4")
    ET.SubElement(visual, "headlight", ambient=".34 .37 .40", diffuse=".4 .4 .4", specular=".15 .15 .15")
    world = xml.find("worldbody")
    if base_yaw_deg:
        a = np.deg2rad(base_yaw_deg) / 2
        world.find("body[@name='base_link']").set("quat", nums([np.cos(a), 0, 0, np.sin(a)]))
    ET.SubElement(
        world,
        "light",
        pos="1 -0.6 2.6",
        dir="-.2 .25 -1",
        type="directional",
        diffuse=".55 .53 .50",
        specular=".2 .2 .2",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 .1",
        pos=nums([0, 0, -desk.base_height]),
        rgba=".165 .213 .27 1",
    )
    hx, hy, hz = desk.table_half_extents
    ET.SubElement(
        world,
        "geom",
        name="tabletop",
        type="box",
        size=nums(desk.table_half_extents),
        pos=nums(desk.table),
        rgba=".81 .75 .65 1",
    )
    half_leg = (desk.table_height - 2 * hz) / 2
    for x in (desk.table_x - hx + 0.05, desk.table_x + hx - 0.05):
        for y in (desk.table_y - hy + 0.05, desk.table_y + hy - 0.05):
            ET.SubElement(
                world,
                "geom",
                type="box",
                size=nums([0.025, 0.025, half_leg]),
                pos=nums([x, y, half_leg - desk.base_height]),
                rgba=".22 .26 .30 1",
            )
    paths = {}
    for link in ET.parse(urdf).findall("link"):
        name = link.get("name")
        body = world.find(f".//body[@name='{name}']")
        mesh = link.find("visual/geometry/mesh")
        if mesh is None or body is None:
            continue
        path = urdf.parents[2] / mesh.get("filename").split("/", 3)[-1]
        if path not in paths:
            key = f"part{len(paths)}"
            paths[path] = key
            if path.suffix == ".dae":
                vertices, indices = collada(path)
                ET.SubElement(
                    asset, "mesh", name=key, vertex=nums(vertices), face=nums(indices), inertia="shell"
                )
            else:
                ET.SubElement(asset, "mesh", name=key, file=str(path), inertia="shell")
        color = ".81 .85 .88 1"
        if "gripper" in name or "chassis" in name:
            color = ".15 .18 .22 1"
        if name.endswith(("link2", "link4", "link6")) and name.startswith("arm_"):
            color = ".40 .46 .52 1"
        if "gripper" in name and "base_link" in name:
            color = ".54 .59 .64 1"
        ET.SubElement(
            body,
            "geom",
            type="mesh",
            mesh=paths[path],
            rgba=color,
            contype="0",
            conaffinity="0",
            **pose(link.find("visual/origin")),
        )
    if appearance:
        ET.SubElement(
            world,
            "geom",
            type="box",
            size=".025 4 2",
            pos="2.2 0 1.9",
            rgba=nums([*appearance["wall"], 1]),
            contype="0",
            conaffinity="0",
        )
        light = world.find("light")
        light.set("dir", nums([*appearance["light_xy"], -1]))
        light.set("diffuse", nums(np.array([0.55, 0.53, 0.50]) * appearance["light"]))
    # MuJoCo computes canonical mesh frames at compile time. The render pass below
    # replaces those coordinates and normals in place, with a separate back face.
    seed = points.copy()
    seed[len(seed) // 2, 2] += 0.005
    for tag, order, color in (("front", faces, ".04 .51 .58 1"), ("back", faces[:, ::-1], ".08 .61 .65 1")):
        ET.SubElement(
            asset,
            "mesh",
            name=tag,
            vertex=nums(seed),
            face=nums(order),
            normal=nums(np.tile([0, 0, 1], (len(seed), 1))),
            inertia="shell",
        )
        ET.SubElement(
            world, "geom", name=tag, type="mesh", mesh=tag, rgba=color, contype="0", conaffinity="0"
        )
    edges = boundary(faces)
    offsets = np.zeros_like(seed)
    offsets[:, 2] = 0.002
    rim, rim_normals = sidewall(seed, offsets, edges)
    quads = 4 * np.arange(len(edges))[:, None] + np.array([0, 1, 2, 0, 2, 3])
    ET.SubElement(
        asset,
        "mesh",
        name="rim",
        vertex=nums(rim),
        face=nums(quads),
        normal=nums(rim_normals),
        inertia="shell",
    )
    ET.SubElement(
        world, "geom", name="rim", type="mesh", mesh="rim", rgba=".09 .43 .49 1", contype="0", conaffinity="0"
    )
    if dojo is not None:
        textures = dojo.bind(xml, points, edges, desk)
    if enclose:
        # The wide robot lenses can see past the single backdrop of the overview camera.
        for pos, size in (
            ((0, -3.75, 1.5), (3.5, 0.02, 1.65)),
            ((0, 3.75, 1.5), (3.5, 0.02, 1.65)),
            ((-3.4, 0, 1.5), (0.02, 4, 1.65)),
            ((0, 0, 2.94), (3.5, 4, 0.02)),
        ):
            ET.SubElement(
                world,
                "geom",
                type="box",
                pos=nums(pos),
                size=nums(size),
                rgba=".73 .75 .78 1",
                contype="0",
                conaffinity="0",
            )
    model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if dojo is not None:
        dojo.upload(model, textures)
    if appearance:
        model.geom("floor").rgba[:3] = appearance["floor"]
        model.geom("tabletop").rgba[:3] = appearance["table"]
        for face, gain in (("front", 1), ("back", 1.06), ("rim", 0.83)):
            model.geom(face).rgba[:3] = np.clip(np.array(appearance["towel"]) * gain, 0, 1)
    for name in ("front", "back", "rim"):
        geom = model.geom(name)
        geom.pos[:] = 0
        geom.quat[:] = [1, 0, 0, 0]
    return model


def update_sheet(
    model: mj.MjModel,
    context: mj.MjrContext,
    points: np.ndarray,
    faces: np.ndarray,
    thickness: float = 0.0016,
    edges: np.ndarray | None = None,
) -> None:
    a, b, c = points[faces].transpose(1, 0, 2)
    normals = np.zeros_like(points)
    tri = np.cross(b - a, c - a)
    for i in range(3):
        np.add.at(normals, faces[:, i], tri)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
    offsets = (thickness / 2) * normals
    rim, rim_normals = sidewall(points, offsets, boundary(faces) if edges is None else edges)
    for name, xyz, direction in (
        ("front", points + offsets, normals),
        ("back", points - offsets, -normals),
        ("rim", rim, rim_normals),
    ):
        mid = model.mesh(name).id
        v, n = model.mesh_vertadr[mid], model.mesh_normaladr[mid]
        model.mesh_vert[v : v + len(xyz)] = xyz
        model.mesh_normal[n : n + len(direction)] = direction
        mj.mjr_uploadMesh(model, context, mid)


def overlay(
    frame: np.ndarray,
    report: dict,
    i: int,
    pins: np.ndarray,
    z: float,
    visual_thickness_mm: float | None = None,
) -> Image.Image:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    light, accent = "#eef5fa", "#71e3cf"
    draw.rectangle((0, 0, WIDTH, 48), "#132634")
    label = f"Trial {report['trial']:02d}" if "trial" in report else f"EP {report['episode']:02d}"
    draw.text((20, 12), f"CLOiD    /    {label}", fill=light, font=bold)
    mode = "Joint commands" if report["mode"] == "action" else "Recorded joint states"
    assist = "ClothDojo assist" if report["setup"]["assisted"] else "Contact only"
    info = f"{mode}    •    {assist}"
    if visual_thickness_mm is not None:
        gap_mm = report["setup"].get("layer_gap", 0.004) * 1000
        info = f"{assist}  •  Contact {gap_mm:g} mm  •  Display {visual_thickness_mm:g} mm"
    if "trial" in report:
        cfg = report["setup"]
        info = f"First fold   •   {assist}   •   {100 * cfg['length']:.1f} × {100 * cfg['width']:.1f} cm"
        if "stage_frames" in report:
            stage = (
                "First fold"
                if i < report["stage_frames"][0]
                else ("Second fold" if i < report["stage_frames"][1] else "Alignment")
            )
            info = f"{stage}    {assist}"
    draw.text((230, 13), info, fill=light, font=font)
    draw.text(
        (WIDTH - 18, 13), f"Frame {i:03d}    /    {i / FPS:05.2f} s", fill=light, font=font, anchor="ra"
    )
    draw.rectangle((0, HEIGHT - 45, WIDTH, HEIGHT), "#132634")
    for k, label in enumerate(("Left", "Right")):
        count = int(np.count_nonzero(pins[k] >= 0))
        draw.text(
            (20 + 215 * k, HEIGHT - 35),
            f"{label}    {count} pinned vertices",
            fill=accent if count else light,
            font=font,
        )
    detail = f"Cloth peak above table    {z * 100:.1f} cm"
    if "trial" in report and i >= report["frames"] - FPS:
        outcome = "Pass" if report["fold_success"] else "Fail"
        gap = report["first_fold"]["mean_edge_xy_gap_mm"]
        detail = f"Final result    {outcome}    /    Mean edge gap    {gap:.1f} mm"
        if "alignment" in report:
            detail = f"Final result    {outcome}    /    Target error    {report['alignment']['target_error_mm']:.1f} mm"
    draw.text(
        (WIDTH - 18, HEIGHT - 35),
        detail,
        anchor="ra",
        fill=light,
        font=font,
    )
    draw.rectangle((0, HEIGHT - 4, int((WIDTH - 1) * i / (report["frames"] - 1)), HEIGHT), accent)
    return image


def robot_camera(model: mj.MjModel) -> mj.MjvCamera:
    """Virtual view toward +X. Hide the robot's own head and torso from this render pass."""
    model.vis.global_.fovy = 51
    for geom, body in enumerate(model.geom_bodyid):
        if body and not model.body(body).name.startswith(("arm_", "gripper_")):
            model.geom_rgba[geom, 3] = 0
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.75, 0, 0.84]
    cam.azimuth, cam.elevation, cam.distance = 0, -34, 0.82
    return cam


def update_visual_poses(model: mj.MjModel, data: mj.MjData) -> None:
    """Replay joint positions without contact solving or any dynamics calls."""
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    for i, body in enumerate(model.geom_bodyid):
        mj.mj_local2Global(
            data, data.geom_xpos[i], data.geom_xmat[i], model.geom_pos[i], model.geom_quat[i], body, 0
        )
    mj.mj_camlight(model, data)


def video(
    folder: Path,
    stride: int = 2,
    still: int | None = None,
    *,
    visual_thickness_mm: float | None = None,
    robot_view: bool = False,
    clean: bool = False,
    clothdojo_assets: Path | None = None,
    preview_maps: Path | None = None,
    appearance_seed: int | None = None,
    output_dir: Path | None = None,
) -> None:
    report = json.loads((folder / "summary.json").read_text())
    if visual_thickness_mm is None:
        visual_thickness_mm = report.get("visual_thickness_mm")
    if visual_thickness_mm is not None and (not np.isfinite(visual_thickness_mm) or visual_thickness_mm <= 0):
        raise ValueError("Visual thickness must be positive and finite (mm).")
    with np.load(folder / "trace.npz") as src:
        fixed, points, faces, qpos, pins = (
            src[key] for key in ("fixed", "particles", "faces", "qpos", "pins")
        )
    desk = Desk.from_report(report["setup"])
    top = desk.top
    # Legacy recordings used an independent 1.6 mm visual shell.
    thickness = report["setup"].get("layer_gap", 0.0016)
    suffix = "_robot" if robot_view else ""
    if visual_thickness_mm is not None:
        thickness = visual_thickness_mm / 1000
        suffix += f"_display_{visual_thickness_mm:g}mm"
    if clean:
        suffix += "_clean"
    dojo = None
    recorded = report.get("appearance") or {}
    if "layout" in recorded and clothdojo_assets is None and preview_maps is None:
        clothdojo_assets = Path.home() / "clothdojo.github.io/data/visual-assets"
    if appearance_seed is None:
        appearance_seed = recorded.get("base_seed", 42)
    if clothdojo_assets is not None or preview_maps is not None:
        from dojo_appearance import DojoAppearance

        trial = report["trial"] if "trial" in report else report["episode"]
        dojo = DojoAppearance.sample(
            appearance_seed, trial, preview_maps or clothdojo_assets, preview=preview_maps is not None
        )
        if (
            recorded.get("base_seed") == appearance_seed
            and json.loads(json.dumps(dojo.metadata()["layout"])) != recorded["layout"]
        ):
            raise ValueError("ClothDojo layout differs from the sampled trial. Check the installed catalog.")
        suffix += f"_terry_{appearance_seed}"
    destination = output_dir or folder
    destination.mkdir(exist_ok=True, parents=True)
    edges = boundary(faces)
    model = scene(
        Path(report["urdf"]),
        fixed,
        points[0],
        faces,
        desk,
        report.get("appearance"),
        dojo,
        base_yaw_deg=report.get("base_yaw_deg", 0.0),
    )
    data = mj.MjData(model)
    if robot_view:
        cam = robot_camera(model)
    else:
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.lookat[:] = [0.49, 0, 0.91]
        cam.azimuth, cam.elevation, cam.distance = 148, -30, 2.38
    indices = [still] if still is not None else range(0, len(points), stride)
    if dojo is not None:
        meta = {
            **dojo.metadata(),
            "trace": str((folder / "trace.npz").resolve()),
            "physics_device": report.get("device"),
            "gl_backend": os.environ["MUJOCO_GL"],
            "camera": {
                "lookat": cam.lookat.tolist(),
                "distance": cam.distance,
                "azimuth": cam.azimuth,
                "elevation": cam.elevation,
                "fovy": model.vis.global_.fovy,
            },
        }
        (destination / f"layout{suffix}.json").write_text(json.dumps(meta, indent=2) + "\n")
    with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
        if still is None:
            output = av.open(
                str(destination / f"replay{suffix}.mp4"), mode="w", options={"movflags": "+faststart"}
            )
            stream = output.add_stream("libx264", rate=FPS // stride)
            stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
            if "trial" in report:
                stream.thread_count = 2
            stream.options = {"crf": "17", "preset": "fast"}
        for i in indices:
            data.qpos[:] = qpos[i]
            update_visual_poses(model, data)
            update_sheet(model, renderer._mjr_context, points[i], faces, thickness, edges)
            renderer.update_scene(data, camera=cam)
            if robot_view and dojo is None:
                renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
            rgb = renderer.render()
            image = (
                Image.fromarray(rgb)
                if clean
                else overlay(rgb, report, i, pins[i], points[i, :, 2].max() - top, visual_thickness_mm)
            )
            snapshots = (0, 105, 204, len(points) - 1) if "trial" in report else (0, 220, 320, 420)
            if "stage_frames" in report:
                snapshots += (360, 438, 480, 528, 583, 647, 720, 794)
            if still is not None or i in snapshots:
                image.save(destination / f"frame_{i:03d}{suffix}.png")
            if still is None:
                output.mux(stream.encode(av.VideoFrame.from_image(image)))
        if still is None:
            output.mux(stream.encode())
            output.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--stride", type=int, choices=[1, 2, 3, 5, 6], default=2)
    parser.add_argument("--still", type=int)
    parser.add_argument(
        "--visual-thickness-mm", type=float, help="Override only the displayed shell thickness."
    )
    parser.add_argument(
        "--robot-view", action="store_true", help="Use the original Episode 6 virtual camera."
    )
    parser.add_argument("--clean", action="store_true", help="Omit labels and metrics from the RGB frames.")
    assets = parser.add_mutually_exclusive_group()
    assets.add_argument(
        "--clothdojo-assets", type=Path, help="ClothDojo data/visual-assets directory for terry_cloth."
    )
    assets.add_argument(
        "--preview-maps", type=Path, help="Use explicit <material>.png previews for the same layout."
    )
    parser.add_argument("--appearance-seed", type=int, help="Override the recorded ClothDojo seed.")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    video(
        args.folder,
        args.stride,
        args.still,
        visual_thickness_mm=args.visual_thickness_mm,
        robot_view=args.robot_view,
        clean=args.clean,
        clothdojo_assets=args.clothdojo_assets,
        preview_maps=args.preview_maps,
        appearance_seed=args.appearance_seed,
        output_dir=args.output_dir,
    )
