"""Two-hand first fold for a flat CLOiD towel. All distances are in base_link metres."""

from __future__ import annotations

import numpy as np
from alignment import ArmIK, ramp
from fold_metrics import MaterialGrid
from robot import Robot
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

# Omnipicker approach and placement orientations (xyzw), calibrated from episode 6.
GRASP = Rotation.from_quat([[0.61512, -0.55369, 0.43807, -0.35092], [0.59166, 0.60555, 0.37685, 0.37581]])
PLACE = Rotation.from_quat([[0.58546, -0.50847, 0.45818, -0.43447], [0.55282, 0.52494, 0.43698, 0.47737]])
CLOSE, PULL, LIFT, OPEN, PLACE_START, RETREAT, END = 88, 154, 204, 271, 274, 303, 360
RECHECK = 247


class FirstFoldExpert:
    """Use four labelled vertices, then reobserve the far hem after dragging."""

    def __init__(self, robot: Robot, initial: np.ndarray, top: float) -> None:
        self.ik = ArmIK(robot)
        self.command = robot.data.qpos[robot.index].copy()
        rest = MaterialGrid.from_points(initial)
        self.ids = rest.corners
        self.edges = rest.indices[:, [0, -1]]
        axes = rest.axes
        self.angle = np.arctan2(axes[1, 0], axes[0, 0])
        near, far = initial[self.ids].transpose(1, 0, 2).astype(float)
        self.top = top
        self.center = np.clip(far[:, 1].mean(), -0.10, 0.10)
        self.half = np.linalg.norm(near[0] - near[1]) / 2
        self.width = np.linalg.norm((far - near).mean(axis=0))
        self.start, rot = self.ik.pose(self.command)
        self.start_rot = Rotation.from_matrix(rot)
        outer = abs(self.center) + self.half
        # Move the landing edge closer for wide or off-centre poses. The
        # calibrated 0.935 factor accounts for sliding and bending on pull.
        self.pull = 0.403 + (0.4 - self.width) * 0.935 - 0.47 * max(outer - 0.42, 0.0)
        self.place = self.pull + self.width * 0.935
        self.grab = near.copy()
        self.grab[:, :2] += np.array([[0.005, -0.003], [0.005, 0.003]]) @ axes.T
        self.grab[:, 2] = self.top + 0.006
        self.adjust = np.zeros((2, 2))
        self.correction = np.zeros((2, 2))
        self.hem_lead = 0.0
        self.arc = self.path()
        self.ik_error: list[np.ndarray] = []

    def pair(self, x: float, spread: float, height: float) -> np.ndarray:
        span = self.half + spread
        xy = np.array([[x, self.center + span], [x, self.center - span]])
        return np.column_stack([xy, np.full(2, self.top + height)])

    def path(self) -> PchipInterpolator:
        scale = self.width / 0.4
        # Leave elbow clearance when the arc begins close to the base.
        lower = max(0.0, 0.355 - self.pull) * 0.75
        nodes = [
            (0, self.start),
            (43, self.grab + [0, 0, 0.085]),
            (65, self.grab + [0, 0, 0.022]),
            (83, self.grab),
            (113, self.grab),
            (123, self.grab + [0, 0, 0.020]),
            (PULL, self.pair(self.pull, -0.002, 0.089 * scale)),
            (174, self.pair(self.pull + 0.042 * scale, -0.002, 0.185 * scale - lower / 2)),
            (LIFT, self.pair((self.pull + self.place) / 2, -0.002, 0.24 * scale - lower)),
            (235, self.pair(self.place - 0.05 * scale, -0.002, 0.166 * scale)),
            (263, self.pair(self.place, -0.002, 0.029)),
            (PLACE_START, self.pair(self.place, -0.002, 0.013)),
            (288, self.pair(self.place, -0.002, 0.013)),
            (RETREAT, self.pair(self.place - 0.01, -0.002, 0.106)),
        ]
        # Straighten the held edge while pulling, so the far hand stays within reach.
        values = np.stack([point for _, point in nodes])
        return PchipInterpolator([i for i, _ in nodes], values)

    def act(self, frame: int, particles: np.ndarray) -> np.ndarray:
        if frame > RETREAT:
            return self.command.copy()
        if frame == LIFT:
            # The unheld edge slides on the desk during pull. Only change the pad
            # goals, never the particles. Allow for the inboard capture offset.
            far = particles[self.ids[:, 1], :2]
            delta = far - self.pair(self.place + 0.004, 0, 0)[:, :2]
            self.adjust = np.clip(delta, [-0.028, -0.025], [0.025, 0.025])
        if frame == RECHECK:
            # The far edge can still slide several cm after lift. Account for the
            # patch turning past the pad on release, especially on short towels.
            inset = np.clip(0.008 + 0.12 * (self.width - 0.40) - 0.075 * (2 * self.half - 0.80), 0.003, 0.017)
            delta = particles[self.ids[:, 1], :2] - self.pair(self.place + inset, 0, 0)[:, :2]
            # Ends can line up while the centre of a long edge still trails.
            # Use signed material-point gaps, then bound the extra forward reach.
            held, free = particles[self.edges, 0].T
            delay = float(np.mean(free - held))
            # Only part of an endpoint move reaches the centre before contact.
            # Lead during descent and release half of the lead as the ends land.
            self.hem_lead = float(np.clip(2.4 * (delay - 0.051), 0.0, 0.020))
            self.correction = np.clip(delta - self.adjust, -0.025, 0.025)
        target = self.arc(frame)
        if 123 < frame < PULL:
            # Interpolate angle instead of linearly shrinking the grasp span.
            alpha = ramp((frame - 123) / (PULL - 123))
            yaw = self.angle * (1 - alpha)
            span = self.half - 0.003 + 0.001 * alpha
            target[:, :2] = target[:, :2].mean(axis=0) + np.outer([span, -span], [-np.sin(yaw), np.cos(yaw)])
        if frame >= LIFT:
            target[:, :2] += ramp((frame - LIFT) / 56) * self.adjust
            target[:, :2] += ramp((frame - RECHECK) / (OPEN - RECHECK)) * self.correction
            target[:, 0] += (
                self.hem_lead * ramp((frame - RECHECK) / 14) * (1 - 0.5 * ramp((frame - 268) / 16))
            )
            sweep = ramp(min((frame - LIFT) / 34, (275 - frame) / 37))
            spread = ramp(min((frame - LIFT) / 57, (307 - frame) / 19))
            # Tension the long edge as it clears the fold, relax before release.
            stretch = self.half / 0.40
            target += (
                sweep
                * np.array([[0.019, 0.020, -0.010], [0.019, -0.020, -0.010]])
                * [stretch, stretch, self.width / 0.40]
            )
            target[:, 1] += spread * np.array([0.005, -0.005])
        if frame < 65:
            start, end, t = self.start_rot, GRASP, ramp(frame / 65)
        else:
            start, end, t = GRASP, PLACE, ramp((frame - 114) / 120)
        rot = Rotation.from_rotvec(t * (end * start.inv()).as_rotvec()) * start
        # Turn the inner wrist inward on pull, the outer one outward on placement.
        lateral = np.abs(self.pair(self.pull, 0, 0)[:, 1])
        pull_x = self.pair(self.pull, 0, 0)[:, 0]
        inward = np.clip((0.39 - lateral) * 4 + (0.41 - pull_x) * 3.8, 0, 0.7)
        outward = np.clip((np.abs(self.pair(self.place, 0, 0)[:, 1]) - 0.32) * 2.2, 0, 0.35)
        yaw = -inward * ramp((frame - 113) / 40) * ramp((215 - frame) / 37)
        yaw += outward * ramp((frame - 190) / 50)
        # Keep wrist approach orientations calibrated to the robot. Only the grasp points follow towel yaw.
        wrist_yaw = yaw * [1, -1]
        rot = Rotation.from_euler("z", wrist_yaw[:, None]) * rot
        solution = self.ik.solve_bounded(self.command, target, rot.as_matrix())
        # Bound 30 Hz arm target increments even at a near-singular IK solution.
        self.command[:14] += np.clip(solution[:14] - self.command[:14], -0.095, 0.095)
        self.command[14:] = 0.0 if CLOSE <= frame < OPEN else -np.pi / 4
        self.ik_error.append(np.linalg.norm(self.ik.pose(self.command)[0] - target, axis=1))
        return self.command.copy()
