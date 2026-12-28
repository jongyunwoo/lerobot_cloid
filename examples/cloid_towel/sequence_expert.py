"""Episode 6 continuation. All targets refer to the Omnipicker capture points, in metres."""

from __future__ import annotations

import numpy as np
from expert import END, FirstFoldExpert, ramp
from fold_metrics import MaterialGrid
from robot import Robot
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

SECOND_CLOSE, SECOND_LIFT, SECOND_OPEN = 420, 528, 583
HEM_RECHECK, HEM_ADJUSTED = 575, 590
ALIGN_START, ALIGN_CLOSE, ALIGN_OPEN, FINISH = 647, 701, 794, 887
RIGHT_EDGE_Y = -0.445

# Quaternions (xyzw) from FK of the right hand at frames 524, 560, 600, 640,
# 680, 760 and 810 in the 30 Hz demonstration. Positions come from live cloth.
PICK = [0.618, 0.576, 0.406, 0.349]
PULL = [0.648, 0.486, 0.408, 0.421]
HIGH = [0.472, 0.582, 0.515, 0.417]
CROSS = [0.351, 0.678, 0.487, 0.424]
DROP = [0.340, 0.693, 0.475, 0.422]
REGRASP = [0.494, 0.626, 0.456, 0.397]
SLIDE = [0.651, 0.449, 0.399, 0.464]


def second_pick(grid: np.ndarray, top: float) -> tuple[np.ndarray, int]:
    """Find an overlapping pair at the middle of the live double hem, on the robot's right."""
    hem = grid[0]
    n = len(hem) - 1
    js = np.arange(round(0.17 * n), round(0.33 * n) + 1)
    a, b = hem[js], hem[n - js]
    # The midpoint should put both layers in the existing 10 mm capture sphere.
    costs = np.linalg.norm(a - b, axis=1) + 0.060 * np.abs(js / n - 0.25)
    j = int(js[costs.argmin()])
    point = (hem[j] + hem[n - j]) * 0.5
    point[1] += 0.003
    point[2] = np.clip(point[2], top + 0.008, top + 0.016)
    return point, j


def crease_pick(grid: np.ndarray, top: float) -> np.ndarray:
    """Reobserve the outer side of the new bend, between its two corners."""
    n, m = np.array(grid.shape[:2]) - 1
    a = grid[round(0.37 * n) : round(0.63 * n) + 1]
    j = np.arange(m + 1)
    band = a[:, np.abs(np.abs(j / m - 0.5) - 0.25) < 0.08].reshape(-1, 3)
    centre = np.median(band[:, 0])
    # Pick a real bend vertex, with a bias towards the middle rather than a corner.
    score = band[:, 1] + 0.32 * np.abs(band[:, 0] - centre) + 0.5 * np.abs(band[:, 2] - top - 0.014)
    point = band[score.argmin()].copy()
    point[1] += 0.003
    point[2] = np.clip(point[2], top + 0.010, top + 0.022)
    return point


def compensated_landing(hems: np.ndarray, goal: np.ndarray) -> np.ndarray:
    """Adjust the right pad's XY goal from the two live material edges, in metres."""
    moving, base = hems[:, :, :2].mean(axis=1)
    # The final slide tends to draw the upper panel toward +X and -Y.
    # Leave a small X lead. In Y the moving edge is still advancing on descent.
    # Only correct the direction that compounds the slide, within arm reach.
    residual = (base - moving) - np.array([0.009, 0.005])
    shift = np.clip(0.85 * residual, [-0.014, 0.0], [0.0, 0.032])
    # At larger X the right wrist loses orientation range on cross-body reaches.
    # Limit the extra travel without retracting a previously planned Y goal.
    target = goal + shift
    target[0] = max(target[0], 0.595)
    y_limit = 0.242 - 1.25 * max(0.0, target[0] - 0.650)
    target[1] = min(target[1], max(goal[1], y_limit))
    return target


class SequenceExpert(FirstFoldExpert):
    """Continue the same controller and live world after the settled first-fold frame."""

    def __init__(
        self,
        robot: Robot,
        initial: np.ndarray,
        top: float,
        *,
        adaptive: bool = False,
        compensate: bool = False,
    ) -> None:
        super().__init__(robot, initial, top)
        self.adaptive = adaptive or compensate
        self.compensate = compensate
        self.late_offset = np.zeros(2)
        self.hem_offset = np.zeros(2)
        self.grid = MaterialGrid.from_points(initial).indices
        self.offset = np.zeros(2)
        self.plan: dict[str, list[float]] = {}

    def plan_second(self, grid: np.ndarray) -> None:
        xyz, rot = self.ik.pose(self.command)
        self.left = np.array([0.51, 0.38, self.top + 0.145])
        self.left_rot = Rotation.from_matrix(rot[0])
        self.initial_left = xyz[0].copy()
        pick, self.j = second_pick(grid, self.top)
        self.plan["second_pick"] = pick.tolist()
        self.pick = pick
        self.x = float(np.clip(pick[0] - 0.018, 0.605, 0.67))
        # Pull towards -Y first to bring the opposing edge within reach of the right arm.
        outer = min(pick[1] - 0.035, -0.55)
        self.outer = max(-0.575, outer)
        self.landing = np.array([self.x, np.clip(self.outer + 2 * self.half - 0.041, 0.086, 0.182)])
        scale = self.half / 0.4
        outer_height, lift_height, lift_y = 0.068, 0.170 * scale, self.outer + 0.055
        if self.adaptive:
            # Reach the opposite end by moving the cloth before crossing.
            # Lift the held side clear of the table rim before moving past it.
            # Use the actual end-to-end span of the folded towel, not its nominal yaw.
            span = float(grid[-1, :, 1].mean() - grid[0, :, 1].mean())
            self.plan["right_hem_start"] = grid[0, :, :2].mean(axis=0).tolist()
            self.x = min(self.x, 0.642)
            self.outer = float(np.clip(0.185 - span, -0.684, -0.548))
            outer_height = 0.15
            lift_height = 0.224
            lift_y = self.outer + 0.035
            self.landing = np.array([self.x, 0.177])
            self.plan["second_outer"] = [self.x, self.outer, self.top + outer_height]
        self.path_right = PchipInterpolator(
            [END, 385, 403, 416, 443, 453, 480, 497, SECOND_LIFT, 553, 577, 600, 619, ALIGN_START],
            [
                xyz[1],
                pick + [0, 0, 0.080],
                pick + [0, 0, 0.022],
                pick,
                pick,
                pick + [0, 0, 0.023],
                [self.x, self.outer, self.top + outer_height],
                [self.x, lift_y, self.top + lift_height],
                [self.x, (self.outer + self.landing[1]) / 2, self.top + 0.252 * scale],
                [self.x, self.landing[1] - 0.060, self.top + 0.179 * scale],
                [*self.landing, self.top + 0.035],
                [*self.landing, self.top + 0.034],
                [self.x, self.landing[1] - 0.03, self.top + 0.154],
                [self.x, -0.115, self.top + 0.15],
            ],
        )
        self.wrist = Slerp(
            [END, 408, 443, 480, SECOND_LIFT, 555, 580, 605, ALIGN_START],
            Rotation.from_quat(
                [Rotation.from_matrix(rot[1]).as_quat(), PICK, PICK, PULL, HIGH, CROSS, DROP, DROP, REGRASP]
            ),
        )

    def opposite(self, grid: np.ndarray) -> np.ndarray:
        return grid[-1, [self.j, -1 - self.j], :2].mean(axis=0)

    def plan_align(self, grid: np.ndarray) -> None:
        pick = crease_pick(grid, self.top)
        if self.adaptive:
            # Approach from outside the crease to avoid pushing it into the lower layers.
            pick[1] -= 0.006
        self.plan["crease_pick"] = pick.tolist()
        # Bring the bend to the demonstrated right-hand destination. Correct
        # skew from the two free ends without moving vertices directly.
        ends = grid[[0, -1], :, :2].mean(axis=(0, 1))
        x_goal = np.clip(pick[0] + np.clip(ends[0] - pick[0], -0.026, 0.026), 0.595, 0.695)
        target = np.array([x_goal, RIGHT_EDGE_Y, self.top + 0.020])
        if self.adaptive:
            target[1] += 0.009
            target[2] = self.top + 0.025
        self.plan["alignment_goal"] = target.tolist()
        start = self.path_right(ALIGN_START)
        nodes = [
            (ALIGN_START, start),
            (670, pick + [0, 0, 0.070]),
            (695, pick),
            (724, pick),
            (738, pick + [0, -0.042, 0.014]),
            (783, target),
            (811, target),
        ]
        if self.compensate:
            # Clear the outside of the bend after opening before returning over the towel.
            nodes.extend([(822, target + [0, -0.025, 0.012]), (834, target + [0, -0.025, 0.085])])
        else:
            nodes.append((832, target + [-0.015, 0.01, 0.085]))
        nodes.append((861, self.start[1]))
        self.path_right = PchipInterpolator([i for i, _ in nodes], [point for _, point in nodes])
        self.wrist = Slerp(
            [ALIGN_START, 724, 784, 817, 861],
            Rotation.from_quat([REGRASP, REGRASP, SLIDE, SLIDE, self.start_rot[1].as_quat()]),
        )

    def act(self, frame: int, particles: np.ndarray) -> np.ndarray:
        if frame < END:
            return super().act(frame, particles)
        if frame == END:
            self.plan_second(particles[self.grid].astype(float))
        if frame == SECOND_LIFT:
            # The free end moves as the cloth is drawn across the table.
            edge = self.opposite(particles[self.grid])
            target = edge + np.array([0.0, 0.012])
            target[0] = np.clip(target[0], 0.595, 0.675)
            target[1] = np.clip(target[1], 0.025, 0.212 if self.adaptive else 0.185)
            self.offset = target - self.landing
            self.plan["second_goal"] = target.tolist()
        if self.adaptive and frame == 554:
            # The unheld side is still sliding at the apex. Track the whole hem
            # again during descent and allow for the centre grip and subsequent drag.
            grid = particles[self.grid].astype(float)
            edge = grid[-1, :, :2].mean(axis=0)
            pick_bias_x = self.pick[0] - self.plan["right_hem_start"][0]
            target = np.array(
                [np.clip(edge[0] + pick_bias_x, 0.595, 0.674), np.clip(edge[1] + 0.030, 0.048, 0.222)]
            )
            self.late_offset = target - self.landing - self.offset
            self.plan["second_goal_late"] = target.tolist()
            self.plan["opposite_late"] = edge.tolist()
        if self.compensate and frame == HEM_RECHECK:
            hems = particles[self.grid[[0, -1]]].astype(float)
            goal = np.array(self.plan["second_goal_late"])
            corrected = compensated_landing(hems, goal)
            self.hem_offset = corrected - goal
            self.plan["second_goal_compensated"] = corrected.tolist()
        if frame == ALIGN_START:
            self.plan_align(particles[self.grid].astype(float))
        if frame > 861:
            return self.command.copy()
        right = self.path_right(frame)
        if SECOND_LIFT <= frame < ALIGN_START:
            right[:2] += self.offset * ramp((frame - SECOND_LIFT) / 46) * ramp((ALIGN_START - frame) / 42)
            if self.adaptive:
                right[:2] += self.late_offset * ramp((frame - 554) / 23) * ramp((ALIGN_START - frame) / 42)
            if self.compensate:
                # The real gripper drive takes several frames to open. Finish before
                # the measured detachment, then fade the correction during retreat.
                blend = ramp((frame - HEM_RECHECK) / (HEM_ADJUSTED - HEM_RECHECK))
                right[:2] += self.hem_offset * blend * ramp((ALIGN_START - frame) / 42)
        left = self.initial_left + (self.left - self.initial_left) * ramp((frame - END) / 49)
        left += (self.start[0] - self.left) * ramp((frame - 811) / 50)
        rot_left = self.left_rot
        if frame >= 811:
            rot_left = (
                Rotation.from_rotvec(
                    (self.start_rot[0] * self.left_rot.inv()).as_rotvec() * ramp((frame - 811) / 50)
                )
                * self.left_rot
            )
        goals = np.stack([left, right])
        rotations = np.stack([rot_left.as_matrix(), self.wrist(frame).as_matrix()])
        self.command = self.ik.solve_bounded(self.command, goals, rotations)
        self.command[14:] = [
            -np.pi / 4,
            0.0 if SECOND_CLOSE <= frame < SECOND_OPEN or ALIGN_CLOSE <= frame < ALIGN_OPEN else -np.pi / 4,
        ]
        self.ik_error.append(np.linalg.norm(self.ik.pose(self.command)[0] - goals, axis=1))
        return self.command.copy()
