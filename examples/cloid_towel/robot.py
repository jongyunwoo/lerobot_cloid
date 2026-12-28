"""Local G2L URDF -> fixed-base MuJoCo model and 30 Hz LeRobot replay."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from desk import Desk
from scipy.spatial.transform import Rotation

DEFAULT_URDF = Path.home() / "KIAT_LG_CLOID/asset/robots/LG G2L/urdf/G2L_lg_crs/G2L_lg_crs_omnipicker.urdf"
DEFAULT_DATA = Path.home() / "datasets/cloid_towel_folding"
FPS = 30
SUBSTEPS = 10
DT = 1 / (FPS * SUBSTEPS)
SIDES = ("l", "r")
# Descent towards the lower rim of the wide outer pad in each center-link frame.
PAD_OFFSETS = np.array([[0, 0.028, 0], [0, -0.028, 0]])
PROXIES = [f"gripper_{side}_center_link" for side in SIDES] + [
    f"gripper_{side}_{jaw}_link4" for side in SIDES for jaw in ("inner", "outer")
]
ARM_IDS = [*range(21, 28), *range(61, 68)]
DRIVERS = [*ARM_IDS, 31, 71]


@dataclass
class Episode:
    state: np.ndarray
    action: np.ndarray
    end: np.ndarray
    fixed: np.ndarray
    robot: str


def load_episode(root: Path, episode: int, last: int) -> Episode:
    info = json.loads((root / "meta/info.json").read_text())
    if info["fps"] != FPS:
        raise ValueError(f"Requires {FPS} Hz data")
    table = pq.read_table(
        root / "data",
        filters=[("episode_index", "=", episode), ("frame_index", "<=", last)],
        columns=["frame_index", "observation.state", "action"],
    ).sort_by("frame_index")
    if last < 1 or not np.array_equal(table["frame_index"].to_numpy(), np.arange(last + 1)):
        raise ValueError("Missing, duplicate or out-of-range replay frames")

    def select(column: str, fields: list[tuple[str, int]]) -> np.ndarray:
        desc = info["features"][column]["field_descriptions"]
        idx = []
        for key, size in fields:
            indices = desc[key]["indices"]
            if len(indices) != size:
                raise ValueError(f"Incompatible {key}")
            idx.extend(indices)
        data = np.stack(table[column].to_numpy())[:, idx].astype(float)
        if not np.isfinite(data).all():
            raise ValueError(f"Invalid {column}")
        return data

    def commands(prefix: str) -> list[tuple[str, int]]:
        return [
            (prefix + "/" + name + "/position", n)
            for name, n in (("joint", 14), ("left_effector", 1), ("right_effector", 1))
        ]

    state = select("observation.state", commands("state"))
    action = select("action", commands("action"))
    end = select("observation.state", [("state/end/position", 6)]).reshape(-1, 2, 3)
    fixed = select("observation.state", [("state/waist/position", 4), ("state/head/position", 2)])
    return Episode(state, action, end, fixed, info["robot_type"])


def nums(values: np.ndarray) -> str:
    return " ".join(map(str, np.ravel(values)))


def pose(origin: ET.Element | None) -> dict[str, str]:
    if origin is None:
        return {}
    rot = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" "))
    return {"pos": origin.get("xyz", "0 0 0"), "quat": nums(np.roll(rot.as_quat(), 1))}


def build_xml(urdf: Path, fixed: np.ndarray) -> tuple[ET.Element, dict, dict]:
    """Keep link frames (including both unactuated wrist frames) and URDF inertias."""
    tree = ET.parse(urdf)
    root = ET.Element("mujoco", model="CLOiD")
    ET.SubElement(root, "compiler", angle="radian", balanceinertia="true", inertiafromgeom="false")
    ET.SubElement(root, "option", timestep=str(DT), integrator="implicitfast")
    world = ET.SubElement(root, "worldbody")
    links = {n.get("name"): n for n in tree.findall("link")}
    joints = {j.find("child").get("link"): j for j in tree.findall("joint")}
    locked = dict(zip([1, 2, 3, 4, 11, 12], fixed, strict=True))
    mimic, effort = {}, {}

    def visit(parent: ET.Element, name: str) -> None:
        j = joints.get(name)
        props = {} if j is None else pose(j.find("origin"))
        movable = j is not None and j.get("type") != "fixed"
        if movable:
            idx = int(j.get("name")[3:5])
            axis = j.find("axis").get("xyz")
            if idx in locked or "chassis" in name:
                r = Rotation.from_quat(np.roll(np.fromstring(props["quat"], sep=" "), -1))
                r = r * Rotation.from_rotvec(np.fromstring(axis, sep=" ") * locked.get(idx, 0))
                props["quat"] = nums(np.roll(r.as_quat(), 1))
                movable = False
        body = ET.SubElement(parent, "body", name=name, **props)
        if movable:
            limits = j.find("limit")
            effort[idx] = float(limits.get("effort"))
            ET.SubElement(
                body,
                "joint",
                name=str(idx),
                axis=axis,
                type="hinge",
                armature="0.015" if idx in ARM_IDS else "0.0001",
                range=limits.get("lower") + " " + limits.get("upper"),
            )
            mm = j.find("mimic")
            if mm is not None:
                mimic[idx] = (
                    int(mm.get("joint")[3:5]),
                    float(mm.get("multiplier", 1)),
                    float(mm.get("offset", 0)),
                )
        inertial = links[name].find("inertial")
        if inertial is not None:
            xyz = pose(inertial.find("origin"))
            m = inertial.find("inertia")
            inertia = np.array([[float(m.get("i" + "".join(sorted((a, b))))) for b in "xyz"] for a in "xyz"])
            if xyz:
                rot = Rotation.from_quat(np.roll(np.fromstring(xyz["quat"], sep=" "), -1)).as_matrix()
                inertia = rot @ inertia @ rot.T
            ET.SubElement(
                body,
                "inertial",
                pos=xyz.get("pos", "0 0 0"),
                mass=inertial.find("mass").get("value"),
                fullinertia=nums(inertia[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]),
            )
        for child, joint in joints.items():
            if joint.find("parent").get("link") == name:
                visit(body, child)

    visit(world, "base_link")
    if set(effort) != set(DRIVERS).union(mimic):
        raise ValueError("Expected G2L CRS with two Omnipickers")
    return root, mimic, effort


def pad_geometry(name: str) -> tuple[tuple[float, float, float], float, float]:
    """Link-local position, radius and half-length shared with Newton."""
    outer = "outer" in name
    return (0.034, 0.016 if outer else -0.016, 0.0), 0.005, 0.024 if outer else 0.007


def add_pad_table_contacts(xml: ET.Element, desk: Desk) -> None:
    """Resolve only pad/table rigid contacts. Newton handles the towel separately."""
    world = xml.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="tabletop",
        type="box",
        pos=nums(desk.table),
        size=nums(desk.table_half_extents),
        contype="1",
        conaffinity="2",
        friction="0.55 0.005 0.0001",
    )
    for name in PROXIES[2:]:
        pos, radius, half = pad_geometry(name)
        ET.SubElement(
            world.find(f".//body[@name='{name}']"),
            "geom",
            name=name,
            type="capsule",
            pos=nums(pos),
            size=nums([radius, half]),
            contype="2",
            conaffinity="1",
            friction="0.55 0.005 0.0001",
            solref="0.007 1",
            solimp="0.96 0.99 0.001",
            priority="1",
        )


class Robot:
    def __init__(
        self, urdf: Path, ep: Episode, desk: Desk = Desk(), *, kinematics_only: bool = False
    ) -> None:
        xml, mimic, effort = build_xml(urdf, ep.fixed[0])
        add_pad_table_contacts(xml, desk)
        self.model = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mj.MjData(self.model)
        self.index = np.array([self.model.joint(str(i)).id for i in DRIVERS])
        self.limit = np.array([effort[int(self.model.joint(i).name)] for i in range(self.model.njnt)])
        self.map = np.zeros((self.model.nq, 16))
        self.map[self.index, np.arange(16)] = 1
        self.zero = np.zeros(self.model.nq)
        for joint, (source, scale, offset) in mimic.items():
            row = self.model.joint(str(joint)).id
            self.map[row, DRIVERS.index(source)] = scale
            self.zero[row] = offset
        self.tips = [self.model.body(k).id for k in PROXIES]
        self.ends = [self.model.body(f"arm_{side}_end_link").id for side in SIDES]
        self.data.qpos[:] = self.map @ ep.state[0] + self.zero
        self.goal = ep.state[0, 14:].copy()
        self.speed = np.zeros(2)
        if kinematics_only:
            mj.mj_kinematics(self.model, self.data)
        else:
            mj.mj_forward(self.model, self.data)

    def advance(self, target: np.ndarray, mode: str) -> None:
        """State uses FK. Action uses torque-limited, bias-compensated computed torque control."""
        m, d = self.model, self.data
        if mode == "state":
            d.qpos[:] = self.map @ target + self.zero
        else:
            # A slew limit models the gripper drive. Only command and simulated state enter here.
            delta = target[14:] - self.goal
            self.speed += np.clip(np.clip(delta / DT, -2.2, 2.2) - self.speed, -5.3 * DT, 5.3 * DT)
            self.goal += np.clip(self.speed * DT, np.minimum(0, delta), np.maximum(0, delta))
            self.speed[np.abs(self.goal - target[14:]) < 1e-8] = 0
            error = np.r_[target[:14], self.goal] - d.qpos[self.index]
            acceleration = 85**2 * error - 2 * 85 * d.qvel[self.index]
            mj.mj_mulM(m, d, d.qfrc_applied, self.map @ acceleration)
            d.qfrc_applied[:] = np.clip(d.qfrc_applied + d.qfrc_bias, -self.limit, self.limit)
            mj.mj_step(m, d)
            # Exact mimic projection for both articulated finger linkages.
            d.qpos[:] = self.map @ d.qpos[self.index] + self.zero
            d.qvel[:] = self.map @ d.qvel[self.index]
        mj.mj_forward(m, d)

    def poses(self) -> np.ndarray:
        return np.c_[self.data.xpos[self.tips], np.roll(self.data.xquat[self.tips], -1, axis=1)]
