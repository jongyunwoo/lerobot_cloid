"""Simulation-only retargeting of the first two-handed fold in CLOiD episode 6."""

from __future__ import annotations

import mujoco as mj
import numpy as np
from robot import PAD_OFFSETS, Robot
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation


def ramp(t: float) -> float:
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class ArmIK:
    """Solve for both pad reference points without advancing the replay state."""

    def __init__(self, robot: Robot) -> None:
        self.robot = robot
        self.data = mj.MjData(robot.model)
        self.arms = robot.index[:14]
        self.lower, self.upper = robot.model.jnt_range[self.arms].T

    def pose(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        robot, data = self.robot, self.data
        data.qpos[:] = robot.map @ action + robot.zero
        mj.mj_kinematics(robot.model, data)
        mj.mj_comPos(robot.model, data)
        tips = robot.tips[:2]
        rot = data.xmat[tips].reshape(2, 3, 3)
        return data.xpos[tips] + np.einsum("bij,bj->bi", rot, PAD_OFFSETS), rot

    def solve_bounded(self, seed: np.ndarray, goal: np.ndarray, orientation: np.ndarray) -> np.ndarray:
        """Track pad XYZ first, relaxing wrist rotation near a joint or rate limit."""
        action = seed.copy()
        lo = np.maximum(self.lower + 0.002, seed[:14] - 0.095)
        hi = np.minimum(self.upper - 0.002, seed[:14] + 0.095)
        jac = np.zeros((12, self.robot.model.nv))
        for iteration in range(12):
            xyz, rot = self.pose(action)
            delta = goal - xyz
            angular = Rotation.from_matrix(orientation @ rot.transpose(0, 2, 1)).as_rotvec()
            if np.max(np.abs(delta)) < 1e-5 and (iteration >= 7 or np.max(np.abs(angular)) < 0.0001):
                break
            weight = 0.08 if iteration < 7 else 0.0
            error = np.c_[delta, angular * weight].ravel()
            for hand, body in enumerate(self.robot.tips[:2]):
                block = jac[6 * hand : 6 * hand + 6]
                mj.mj_jac(self.robot.model, self.data, block[:3], block[3:], xyz[hand], body)
                block[3:] *= weight
            j = jac[:, self.arms]
            # Freeze only saturated joints that push farther out of bounds.
            for _ in range(4):
                step = j.T @ np.linalg.solve(j @ j.T + np.eye(12) * 0.018**2, error)
                stuck = ((action[:14] <= lo) & (step < 0)) | ((action[:14] >= hi) & (step > 0))
                if not stuck.any():
                    break
                j[:, stuck] = 0
            action[:14] = np.clip(action[:14] + step, lo, hi)
        return action

    def solve(self, seed: np.ndarray, goal: np.ndarray, orientation: np.ndarray) -> np.ndarray:
        # Weight angular errors by an 8 cm lever arm. Limit each damped step to 0.12 rad.
        action = seed.copy()
        model = self.robot.model
        jacobian = np.zeros((12, model.nv))
        for _ in range(20):
            xyz, rot = self.pose(action)
            angle = Rotation.from_matrix(orientation @ rot.transpose(0, 2, 1)).as_rotvec()
            error = np.c_[goal - xyz, angle * 0.08].ravel()
            for hand, body in enumerate(self.robot.tips[:2]):
                block = jacobian[6 * hand : 6 * hand + 6]
                mj.mj_jac(model, self.data, block[:3], block[3:], xyz[hand], body)
                block[3:] *= 0.08
            jac = jacobian[:, self.arms]
            step = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(12) * 0.005**2, error)
            largest = np.max(abs(step))
            action[:14] = np.clip(
                action[:14] + step / max(1.0, largest / 0.12), self.lower + 0.002, self.upper - 0.002
            )
            if largest < 1e-6:
                break
        return action


def align_first_fold(source: np.ndarray, robot: Robot) -> np.ndarray:
    """Retarget the arms in base_link (m) and preserve both recorded gripper channels."""
    if len(source) < 455:
        raise ValueError("First-fold retargeting requires frames 0–454")
    ik = ArmIK(robot)
    top = 0.72

    def pair(x: float, half_span: float, z: float) -> np.ndarray:
        return np.array([[x, 0.02 + half_span, z], [x, 0.02 - half_span, z]])

    # Frame numbers refer to the 30 Hz commands. Pull the towel toward the base,
    # then cross the crease with the two corners spread before lowering the hem.
    grab = pair(0.535, 0.397, top + 0.006)
    pull, lift, place, span, drop = 0.407, 0.24, 0.781, 0.398, 0.013
    nodes = [
        (180, grab + [0, 0, 0.022]),
        (198, grab),
        (228, grab),
        (238, grab + [0, 0, 0.020]),
        (269, pair(pull, span, top + 0.089)),
        (289, pair(pull + 0.042, span, top + lift * 0.77)),
        (319, pair((pull + place) * 0.5, span, top + lift)),
        (350, pair(place - 0.05, span, top + lift * 0.69)),
        (378, pair(place, span, top + drop + 0.016)),
        (389, pair(place, span, top + drop)),
        (403, pair(place, span, top + drop)),
        (418, pair(place - 0.01, span, top + 0.106)),
    ]
    path = PchipInterpolator([i for i, _ in nodes], np.stack([point for _, point in nodes]))
    initial = ik.pose(source[229])[1]
    final = ik.pose(source[380])[1]
    turn = Rotation.from_matrix(final @ initial.transpose(0, 2, 1)).as_rotvec()
    actions = source.copy()
    for i in range(10, 455):
        xyz, rot = ik.pose(source[i])
        if i <= 180:
            target = xyz.copy()
            # The recorded right arm approaches first.
            for hand, start in enumerate((100, 10)):
                weight = ramp((i - start) / 58)
                target[hand, :2] += weight * (grab[hand, :2] - xyz[hand, :2])
                target[hand, 2] += weight * (max(xyz[hand, 2], top + 0.006 + 0.022) - xyz[hand, 2])
        elif i < 418:
            target = path(i)
        else:
            weight = ramp((i - 418) / 36)
            target = (1 - weight) * nodes[-1][1] + weight * xyz
        desired = Rotation.from_rotvec(ramp((i - 229) / 120) * turn).as_matrix() @ initial
        offset = Rotation.from_matrix(rot @ desired.transpose(0, 2, 1)).as_rotvec()
        blend = 1 - ramp((i - 155) / 40) + ramp((i - 402) / 52)
        orientation = Rotation.from_rotvec(blend * offset).as_matrix() @ desired
        actions[i] = ik.solve(source[i], target, orientation)
    # Add a forward sweep about the reachable poses. Tension peaks during
    # descent, with only 3 mm of extra spread per side at release.
    for i in range(321, 422):
        sweep = np.clip(min((i - 320) / 33, (390 - i) / 37), 0, 1)
        spread = min(1, (i - 320) / 56, (422 - i) / 19)
        shift = np.array([20, 11, -10]) * sweep * sweep * (3 - 2 * sweep)
        shift += np.array([0, 3, 0]) * spread * spread * (3 - 2 * spread)
        offset_mm = np.array([shift, shift * [1, -1, 1]])
        xyz, rot = ik.pose(actions[i])
        actions[i] = ik.solve(actions[i], xyz + offset_mm / 1000, rot)
    return actions
