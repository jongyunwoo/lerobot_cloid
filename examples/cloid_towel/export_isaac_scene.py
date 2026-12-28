"""Export a saved CLOiD first fold as a time-sampled USD scene with native ClothDojo materials."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from clothdojo.data.isaac_render import _apply_layout
from clothdojo.teleop import isaac_stage
from desk import Desk
from dojo_appearance import terry_layout
from fold_metrics import MaterialGrid
from pxr import Gf, Usd, UsdGeom, UsdShade, Vt
from render import HEIGHT, WIDTH, robot_camera, scene


def author_camera(stage: Usd.Stage, model: mj.MjModel, data: mj.MjData) -> None:
    """Resolve MuJoCo's centre eye in world space, including its elevation convention."""
    view = robot_camera(model)
    scn = mj.MjvScene(model, maxgeom=1)
    mj.mjv_updateCamera(model, data, view, scn)
    eye = mj.mjv_averageCamera(*scn.camera)
    position, forward, up = (Gf.Vec3d(*v.tolist()) for v in (eye.pos, eye.forward, eye.up))
    camera = UsdGeom.Camera.Define(stage, "/World/Episode6")
    camera.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(position, position + forward, up).GetInverse())
    camera.CreateClippingRangeAttr((0.025, 40.0))
    camera.CreateHorizontalApertureAttr(36.0)
    aperture = 36 * HEIGHT / WIDTH
    camera.CreateVerticalApertureAttr(aperture)
    camera.CreateFocalLengthAttr(aperture / (2 * np.tan(np.deg2rad(model.vis.global_.fovy) / 2)))


def author_robot(stage: Usd.Stage, model: mj.MjModel) -> dict[int, UsdGeom.XformOp]:
    """Animate link transforms and retain the exact local pose of each visual mesh."""
    ops = {}
    for geom, body in enumerate(model.geom_bodyid):
        if not body or model.geom_type[geom] != mj.mjtGeom.mjGEOM_MESH or not model.geom_rgba[geom, 3]:
            continue
        name = f"/World/CLOiD/link_{body}"
        if body not in ops:
            ops[body] = UsdGeom.Xform.Define(stage, name).AddTransformOp()
        color = isaac_stage._display_to_linear(tuple(model.geom_rgba[geom, :3].tolist()))
        material = isaac_stage._preview_material(stage, f"/World/Looks/part_{geom}", color, 0.45)
        isaac_stage._author_mujoco_mesh(stage, model, geom, f"{name}/visual_{geom}", material)
    return ops


def author_desk(stage: Usd.Stage, model: mj.MjModel, desk: Desk, *, room: bool) -> None:
    for name, xyz, size in (
        ("Table", desk.table, desk.table_half_extents),
        ("Ground", (0, 0, -desk.base_height - 0.05), (5.0, 5.0, 0.05)),
    ):
        box = isaac_stage._define_textured_cube(stage, f"/World/{name}", size, physical_uvs=True)
        isaac_stage._set_cube(box, xyz, size)
    for i in range(model.ngeom):
        if model.geom_bodyid[i] or model.geom_type[i] != mj.mjtGeom.mjGEOM_BOX or model.geom(i).name:
            continue
        leg = UsdGeom.Cube.Define(stage, f"/World/Leg_{i}")
        isaac_stage._set_cube(leg, model.geom_pos[i], model.geom_size[i])
        leg.CreateDisplayColorAttr([(0.04, 0.06, 0.08)])
    if not room:
        wall = UsdGeom.Cube.Define(stage, "/World/Wall")
        isaac_stage._set_cube(wall, (3.4, 0, 1.45), (0.025, 4, 1.5))
        wall.CreateDisplayColorAttr([(0.52, 0.55, 0.58)])


def export(folder: Path, output: Path, assets: Path, seed: int | None, *, include_room: bool) -> None:
    report = json.loads((folder / "summary.json").read_text())
    if seed is None:
        seed = (report.get("appearance") or {}).get("base_seed", 42)
    with np.load(folder / "trace.npz") as src:
        fixed, points, faces, qpos = (src[k] for k in ("fixed", "particles", "faces", "qpos"))
    desk = Desk.from_report(report["setup"])
    model = scene(
        Path(report["urdf"]), fixed, points[0], faces, desk, base_yaw_deg=report.get("base_yaw_deg", 0.0)
    )
    data = mj.MjData(model)
    layout = terry_layout(seed, report["trial"], include_room=include_room)
    if layout.room and not (assets / "robodojo/Assets/Room" / layout.room / "base0.usd").is_file():
        raise FileNotFoundError("Run clothdojo data prepare-isaac-assets --include-room before adding rooms.")
    stage = Usd.Stage.CreateInMemory()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(points) - 1)
    stage.SetTimeCodesPerSecond(report["fps"])
    stage.SetFramesPerSecond(report["fps"])
    stage.GetRootLayer().customLayerData = {"layout": json.dumps(asdict(layout)), "base_seed": seed}
    data.qpos[:] = qpos[0]
    mj.mj_kinematics(model, data)
    author_camera(stage, model, data)
    ops = author_robot(stage, model)
    author_desk(stage, model, desk, room=include_room)

    # Use the two-sided panel and centimetre-space UVs of ClothDojo's Isaac stage.
    cloth = UsdGeom.Mesh.Define(stage, "/World/Cloth")
    cloth.CreateDoubleSidedAttr(True)
    cloth.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    cloth.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    cloth.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.astype(np.int32).ravel()))
    xy = points[0, :, :2] @ MaterialGrid.from_points(points[0]).axes
    uv = (xy - xy.min(axis=0)) * 100
    isaac_stage._write_st_primvar(cloth, np.ascontiguousarray(uv[faces.ravel()], dtype=np.float32))
    positions = cloth.CreatePointsAttr()
    for i, (joints, vertices) in enumerate(zip(qpos, points, strict=True)):
        data.qpos[:] = joints
        mj.mj_kinematics(model, data)
        positions.Set(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32, copy=False)), i)
        for body, op in ops.items():
            matrix = Gf.Matrix4d(1.0)
            matrix.SetRotateOnly(Gf.Matrix3d(data.xmat[body].reshape(3, 3).T.tolist()))
            matrix.SetTranslateOnly(Gf.Vec3d(*data.xpos[body].tolist()))
            op.Set(matrix, i)

    # Author real PBR references even if the local asset download is still pending.
    _apply_layout(stage, layout, assets.resolve())
    maps = [
        Path(UsdShade.Shader(prim).GetInput("file").Get().path)
        for prim in stage.Traverse()
        if prim.IsA(UsdShade.Shader) and UsdShade.Shader(prim).GetIdAttr().Get() == "UsdUVTexture"
    ]
    missing = [path for path in maps if not path.is_file()]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(output))
    print(
        f"{output} | {len(points)} frames, {len(ops)} links | {len(missing)}/{len(maps)} texture files pending"
    )
    if missing:
        print(f"Download Poly Haven into {assets.resolve()} before rendering with Isaac Sim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--assets", type=Path, default=Path.home() / "clothdojo.github.io/data/visual-assets")
    parser.add_argument("--seed", type=int, help="Override the recorded ClothDojo seed.")
    parser.add_argument("--include-room", action="store_true")
    args = parser.parse_args()
    export(args.folder, args.output, args.assets, args.seed, include_room=args.include_room)
