"""Estimate a provisional optical rig from Episode 6 and G2L Omnipicker FK. No dynamics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
from robot import DEFAULT_DATA, DEFAULT_URDF, Robot, load_episode
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Manual centres of left and right camera housings in the 640 x 400 top_head video.
HEAD = {
    0: [58, 259, 604, 260],
    60: [58, 259, 557, 246],
    140: [66, 253, 547, 264],
    200: [82, 265, 547, 264],
    252: [64, 261, 572, 262],
    300: [45, 198, 575, 192],
    350: [92, 186, 498, 159],
    410: [98, 208, 508, 183],
    480: [75, 243, 519, 220],
    520: [75, 243, 516, 229],
    553: [75, 243, 575, 216],
    610: [75, 243, 407, 131],
    655: [75, 243, 237, 167],
    755: [75, 243, 438, 259],
    795: [75, 243, 574, 242],
}
HELD_OUT = [60, 140, 410, 553, 755, 795]
# Screw centres in half-size wrist frames. Open (base, proximal and distal),
# then closed (proximal and distal). Each pair is ordered from image left to right.
WRIST = {
    "left": [
        [229, 510],
        [408, 510],
        [130, 450],
        [511, 450],
        [182, 337],
        [450, 345],
        [204, 383],
        [435, 383],
        [286, 317],
        [349, 326],
    ],
    "right": [
        [233, 510],
        [409, 510],
        [131, 451],
        [514, 451],
        [186, 344],
        [459, 330],
        [205, 382],
        [437, 382],
        [288, 324],
        [350, 313],
    ],
}


def transform(rot: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rot.reshape(3, 3)
    pose[:3, 3] = xyz
    return pose


def estimate(dataset: Path, urdf: Path) -> dict:
    info = json.loads((dataset / "meta/info.json").read_text())
    episode = load_episode(dataset, 6, 887)
    robot = Robot(urdf, episode, kinematics_only=True)

    def fk(frame: int) -> None:
        robot.data.qpos[:] = robot.map @ episode.state[frame] + robot.zero
        mj.mj_kinematics(robot.model, robot.data)

    def link(name: str) -> np.ndarray:
        body = robot.data.body(name)
        return transform(body.xmat, body.xpos)

    row = pq.read_table(
        dataset / "data",
        columns=["observation.state"],
        filters=[("episode_index", "=", 6), ("frame_index", "=", 0)],
    )
    state = np.asarray(row["observation.state"][0].as_py())
    fields = info["features"]["observation.state"]["field_descriptions"]

    def recorded(field: str) -> np.ndarray:
        return state[fields["extrinsic_end_T_head_front_rgbd_aligned/" + field]["indices"]]

    # Hypothesis tested against both moving wrists. Keep the recorded pose fixed.
    head = transform(recorded("rotation_matrix"), recorded("translation_vector"))
    head[:3, :3] = Rotation.from_matrix(head[:3, :3]).as_matrix()
    fk(0)
    mount = np.linalg.inv(link("head_link2")) @ head
    xyz = []
    for frame in HEAD:
        fk(frame)
        for side in "lr":
            housing = link(f"gripper_{side}_camera_link") @ [-0.098, 0.014, 0.057, 1]
            xyz.append((np.linalg.inv(head) @ housing)[:3])
    xyz = np.array(xyz)
    target = np.array(list(HEAD.values())).reshape(-1, 2)
    test = np.repeat(np.isin(list(HEAD), HELD_OUT), 2)

    def head_errors(p: np.ndarray) -> np.ndarray:
        fx, fy, k1, k2, cx, cy = p
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        pixels, _ = cv2.fisheye.projectPoints(
            xyz[:, None, :], np.zeros(3), np.zeros(3), k, np.array([k1, k2, 0, 0])
        )
        return pixels[:, 0] - target

    initial = np.array([303, 303, -0.05, 0, 320, 200])

    def loss(p: np.ndarray) -> np.ndarray:
        return np.r_[head_errors(p)[~test].ravel(), 3 * (p - initial) / [90, 90, 0.15, 0.025, 10, 10]]

    x = least_squares(loss, initial).x
    errors = np.linalg.norm(head_errors(x)[test], axis=1)
    cameras = {
        "top_head": {
            "size": [640, 400],
            "link": "head_link2",
            "link_T_optical": mount.tolist(),
            "model": "opencv_fisheye",
            "fx_fy_cx_cy": x[[0, 1, 4, 5]].tolist(),
            "D": [x[2], x[3], 0, 0],
            "source": "Episode 6 head_front pose hypothesis, fitted effective intrinsics on top_head",
            "housing_check": {
                "held_out_frames": HELD_OUT,
                "mean_px": float(errors.mean()),
                "max_px": float(errors.max()),
            },
        }
    }

    def fit_wrist(side: str, labels: list[list[int]]) -> None:
        key = f"hand_{side}"
        s = side[0]
        name = f"gripper_{s}_camera_link"
        params = info["camera_parameters"]["6"][f"intrinsic_{key}_rgb"]
        fx, fy, cx, cy = (params[t] for t in ("Fx", "Fy", "Cx", "Cy"))
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        d = np.array([params[t] for t in ("k1", "k2", "p1", "p2", "k3")])
        marks = []
        for frame in [0, 252]:
            fk(frame)
            for joint in [1, 3, 2] if frame == 0 else [3, 2]:
                for jaw in ["outer", "inner"] if s == "l" else ["inner", "outer"]:
                    pose = np.linalg.inv(link(name)) @ link(f"gripper_{s}_{jaw}_link{joint}")
                    # Visible end of the screw, approximate offsets in mm from CAD.
                    point = pose[:3, 3] * 1000
                    point[0] -= {1: 18.0, 3: 11.8, 2: 24.8 if jaw == "outer" else 18.8}[joint]
                    marks.append(point)

        def wrist_errors(p: np.ndarray) -> np.ndarray:
            local = (np.array(marks) - p[:3]) @ Rotation.from_rotvec(p[3:]).as_matrix()
            pixels, _ = cv2.projectPoints(local, np.zeros(3), np.zeros(3), k, d)
            return pixels[:, 0] - (2 * np.array(labels) + 0.5)

        a, b = np.cos(0.76), np.sin(0.76)
        rot = Rotation.from_matrix([[0, a, b], [-1, 0, 0], [0, -b, a]])
        init = np.r_[-96.0, -0.7, 58.0, rot.as_rotvec()]

        def residual(p: np.ndarray) -> np.ndarray:
            return np.r_[wrist_errors(p).ravel(), 2 * (p - init) / [4, 2, 4, 0.06, 0.06, 0.06]]

        fit = least_squares(residual, init, loss="soft_l1", f_scale=6).x
        local_pose = transform(Rotation.from_rotvec(fit[3:]).as_matrix(), fit[:3] / 1000)
        cameras[key] = {
            "size": [1280, 1056],
            "link": name,
            "link_T_optical": local_pose.tolist(),
            "model": "opencv_brown",
            "fx_fy_cx_cy": [fx, fy, cx, cy],
            "D": d.tolist(),
            "source": "Episode 6 meta/info.json RGB intrinsics, mount estimated from screw centres",
            "screw_fit": {
                "frames": [0, 252],
                "mean_px": float(np.linalg.norm(wrist_errors(fit), axis=1).mean()),
            },
        }

    for side, labels in WRIST.items():
        fit_wrist(side, labels)
    return cameras


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    args = parser.parse_args()
    print(json.dumps(estimate(args.dataset, args.urdf), indent=2, allow_nan=False))
