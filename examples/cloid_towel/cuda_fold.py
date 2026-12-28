"""CUDA substeps for CLOiD. The host supplies IK commands and records 30 Hz observations."""

from __future__ import annotations

import mujoco_warp as mjw
import newton
import numpy as np
import warp as wp
from cloth import HemPivot, OmniGrasp, Towel
from robot import DT, SUBSTEPS, Robot


@wp.kernel
def _drive(
    action: wp.array(dtype=float),
    goal: wp.array(dtype=float),
    speed: wp.array(dtype=float),
    dt: float,
):
    hand = wp.tid()
    delta = action[14 + hand] - goal[hand]
    v = speed[hand]
    v += wp.clamp(wp.clamp(delta / dt, -2.2, 2.2) - v, -5.3 * dt, 5.3 * dt)
    goal[hand] += wp.clamp(v * dt, wp.min(0.0, delta), wp.max(0.0, delta))
    speed[hand] = wp.where(wp.abs(goal[hand] - action[14 + hand]) < 1.0e-8, 0.0, v)


@wp.kernel
def _acceleration(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    index: wp.array(dtype=int),
    driver: wp.array(dtype=int),
    multiplier: wp.array(dtype=float),
    action: wp.array(dtype=float),
    goal: wp.array(dtype=float),
    acc: wp.array2d(dtype=float),
):
    i = wp.tid()
    k = driver[i]
    j = index[k]
    target = action[k]
    if k >= 14:
        target = goal[k - 14]
    acc[0, i] = multiplier[i] * (7225.0 * (target - q[0, j]) - 170.0 * v[0, j])


@wp.kernel
def _torque(tau: wp.array2d(dtype=float), bias: wp.array2d(dtype=float), limit: wp.array(dtype=float)):
    i = wp.tid()
    tau[0, i] = wp.clamp(tau[0, i] + bias[0, i], -limit[i], limit[i])


@wp.kernel
def _mimic(
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    index: wp.array(dtype=int),
    driver: wp.array(dtype=int),
    multiplier: wp.array(dtype=float),
    zero: wp.array(dtype=float),
):
    i = wp.tid()
    j = index[driver[i]]
    if i != j:
        q[0, i] = multiplier[i] * q[0, j] + zero[i]
        v[0, i] = multiplier[i] * v[0, j]


@wp.kernel
def _pads(
    tips: wp.array(dtype=int),
    index: wp.array(dtype=int),
    q: wp.array2d(dtype=float),
    pos: wp.array2d(dtype=wp.vec3),
    quat: wp.array2d(dtype=wp.quat),
    previous: wp.array(dtype=wp.transform),
    frames: wp.array(dtype=wp.transform),
    velocities: wp.array(dtype=wp.spatial_vector),
    drive: wp.array3d(dtype=float),
    dt: float,
):
    i = wp.tid()
    j = tips[i]
    p = pos[0, j]
    wxyz = quat[0, j]
    # MuJoCo stores WXYZ even in its wp.quat arrays. Newton uses XYZW.
    rot = wp.normalize(wp.quat(wxyz[1], wxyz[2], wxyz[3], wxyz[0]))
    last = previous[i]
    linear = (p - wp.transform_get_translation(last)) / dt
    delta = rot * wp.quat_inverse(wp.transform_get_rotation(last))
    axis = wp.vec3(delta[0], delta[1], delta[2])
    if delta[3] < 0.0:
        axis = -axis
    angle = 2.0 * wp.atan2(wp.length(axis), wp.abs(delta[3]))
    velocities[i] = wp.spatial_vector(linear, wp.normalize(axis) * (angle / dt))
    frames[i] = wp.transform(p, rot)
    if i < 2:
        drive[0, 0, i] = q[0, index[14 + i]]


@wp.kernel
def _penetration(dist: wp.array(dtype=float), count: wp.array(dtype=int), worst: wp.array(dtype=float)):
    i = wp.tid()
    if i < count[0]:
        wp.atomic_max(worst, 0, -dist[i])


@wp.kernel
def _pivot(
    counts: wp.array2d(dtype=int),
    pins: wp.array3d(dtype=int),
    local: wp.array3d(dtype=wp.vec3),
    xyz: wp.array(dtype=wp.vec3),
    poses: wp.array(dtype=wp.transform),
    active: wp.array(dtype=int),
    ref: wp.array2d(dtype=wp.vec3),
    lateral: wp.array(dtype=int),
):
    # Fit a hinge rotation to the free patch, about the line between the two
    # hands. This follows the held edge as it straightens during the pull.
    h = wp.tid()
    n = counts[0, h]
    if n < 2:
        active[h] = 0
        return
    y = wp.transform_get_translation(poses[0]) - wp.transform_get_translation(poses[1])
    y = wp.normalize(wp.vec3(y[0], y[1], 0.0))
    # The one-handed fold turns about the short edge, independent of the
    # idle left hand. Read a device flag so the captured graph need not change.
    if lateral[0] == 1:
        y = wp.vec3(1.0, 0.0, 0.0)
    x = wp.vec3(y[1], -y[0], 0.0)
    p = xyz[pins[0, h, 0]]
    if active[h] == 0:
        for k in range(n):
            initial = xyz[pins[0, h, k]] - p
            ref[h, k] = wp.vec3(wp.dot(initial, x), wp.dot(initial, y), initial[2])
        active[h] = 1
        return
    a_mean = wp.vec2(0.0)
    b_mean = wp.vec2(0.0)
    dot = float(0.0)  # noqa: UP018 - Warp loop accumulator must be mutable
    cross = float(0.0)  # noqa: UP018
    for k in range(n):
        r = ref[h, k]
        a = wp.vec2(r[0], r[2])
        offset = xyz[pins[0, h, k]] - p
        b = wp.vec2(wp.dot(offset, x), offset[2])
        a_mean += a
        b_mean += b
        dot += wp.dot(a, b)
        cross += a[1] * b[0] - a[0] * b[1]
    dot -= wp.dot(a_mean, b_mean) / float(n)
    cross -= (a_mean[1] * b_mean[0] - a_mean[0] * b_mean[1]) / float(n)
    hinge = wp.quat_from_axis_angle(y, wp.atan2(cross, dot))
    wrist = wp.transform_get_rotation(poses[h])
    for k in range(1, n):
        r = ref[h, k]
        turned = wp.quat_rotate(hinge, x * r[0] + y * r[1] + wp.vec3(0.0, 0.0, r[2]))
        local[0, h, k] = local[0, h, 0] + wp.quat_rotate_inv(wrist, turned)


class CudaPivot(HemPivot):
    def __init__(self, grasp: OmniGrasp) -> None:
        self.active = wp.zeros(2, dtype=int, device=grasp.device)
        self.lateral = wp.zeros(1, dtype=int, device=grasp.device)
        self.ref = wp.zeros((2, grasp.pin_capacity), dtype=wp.vec3, device=grasp.device)

    def update(self, grasp: OmniGrasp, current: newton.State, target: newton.State) -> None:
        wp.launch(
            _pivot,
            2,
            inputs=[
                grasp.pin_count,
                grasp.pins,
                grasp.pin_local,
                current.particle_q,
                target.body_q,
                self.active,
                self.ref,
                self.lateral,
            ],
            device=grasp.device,
        )


class CudaFold:
    """Both physics solvers and the assisted grasp share one CUDA device and stream."""

    def __init__(self, robot: Robot, cloth: Towel, *, graph: bool = True) -> None:
        self.device = cloth.model.device
        if not self.device.is_cuda or wp.get_device() != self.device:
            raise RuntimeError("Use a CUDA device scope for both MuJoCo Warp and Newton.")
        if not np.all(np.count_nonzero(robot.map, axis=1) == 1) or robot.model.nq != robot.model.nv:
            raise ValueError("Expected the single-driver hinge joints of G2L.")
        self.model = mjw.put_model(robot.model)
        self.data = mjw.make_data(robot.model, nworld=1, nconmax=64, njmax=256)
        if any(
            buf.device != self.device for buf in (self.data.qpos, cloth.current.particle_q, cloth.grasp.pins)
        ):
            raise RuntimeError("CUDA device mismatch.")
        self.data.qpos.assign(robot.data.qpos[None].astype(np.float32))
        self.action = wp.zeros(16, dtype=float)
        self.goal = wp.array(robot.goal, dtype=float)
        self.speed = wp.zeros(2, dtype=float)
        self.index = wp.array(robot.index, dtype=int)
        self.driver = wp.array(np.abs(robot.map).argmax(axis=1), dtype=int)
        self.multiplier = wp.array(robot.map.sum(axis=1), dtype=float)
        self.zero = wp.array(robot.zero, dtype=float)
        self.limit = wp.array(robot.limit, dtype=float)
        self.tips = wp.array(robot.tips, dtype=int)
        self.acc = wp.zeros_like(self.data.qvel)
        self.overlap = wp.zeros(1, dtype=float)
        self.cloth = cloth
        self.pivot = CudaPivot(cloth.grasp)
        self.enable_graph = graph
        self.graph = None
        self.frames = 0
        mjw.step1(self.model, self.data)

    def substep(self) -> None:
        m, d, c = self.model, self.data, self.cloth
        wp.launch(_drive, 2, inputs=[self.action, self.goal, self.speed, DT])
        wp.launch(
            _acceleration,
            m.nv,
            inputs=[
                d.qpos,
                d.qvel,
                self.index,
                self.driver,
                self.multiplier,
                self.action,
                self.goal,
                self.acc,
            ],
        )
        mjw.mul_m(m, d, d.qfrc_applied, self.acc)
        wp.launch(_torque, m.nv, inputs=[d.qfrc_applied, d.qfrc_bias, self.limit])
        mjw.step2(m, d)
        wp.launch(_mimic, m.nv, inputs=[d.qpos, d.qvel, self.index, self.driver, self.multiplier, self.zero])
        mjw.step1(m, d)
        wp.launch(_penetration, d.naconmax, inputs=[d.contact.dist, d.nacon, self.overlap])
        c.current.clear_forces()
        c.next.clear_forces()
        wp.launch(
            _pads,
            len(self.tips),
            inputs=[
                self.tips,
                self.index,
                d.qpos,
                d.xpos,
                d.xquat,
                c.current.body_q,
                c.next.body_q,
                c.next.body_qd,
                c.drive.q,
                DT,
            ],
        )
        c.integrate(self.pivot)

    def advance(self, action: np.ndarray) -> None:
        self.action.assign(action.astype(np.float32))
        self.overlap.zero_()
        # Use the first actual control frame for warmup. Two swaps return
        # Newton's buffer references to their original order during capture.
        if self.enable_graph and self.frames == 1:
            if SUBSTEPS % 2:
                raise ValueError("CUDA graph requires an even number of substeps")
            wp.synchronize_device(self.device)
            with wp.ScopedCapture(device=self.device, force_module_load=False) as capture:
                self.substep()
                self.substep()
            self.graph = capture.graph
        if self.graph is not None:
            for _ in range(SUBSTEPS // 2):
                wp.capture_launch(self.graph)
        else:
            for _ in range(SUBSTEPS):
                self.substep()
        self.frames += 1
        if self.frames % 2 == 0:
            self.cloth.solver.rebuild_bvh(self.cloth.current)
