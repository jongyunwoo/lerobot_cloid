"""Bridge MuJoCo wrist and pad frames to ClothDojo's single-world Style3D solver."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import newton
import numpy as np
import warp as wp
from clothdojo.sim.cloth import add_style3d_garment
from clothdojo.sim.grasp import ParticleGrasp
from clothdojo.sim.scene import ShirtFlattenSpec
from desk import Desk
from robot import DT, FPS, PAD_OFFSETS, PROXIES, SUBSTEPS, pad_geometry
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Setup(Desk):
    near: float = 0.53
    center_y: float = 0.02
    width: float = 0.40
    length: float = 0.80
    mass: float = 0.15
    spacing: float = 0.0125
    radius: float = 0.004  # Newton particle-to-rigid contact radius in m
    layer_gap: float = 0.004  # Style3D self-contact distance in m
    bend_scale: float = 1.0  # scale all three anisotropic bending coefficients
    layer_friction: float = 0.35  # ClothDojo default cloth-on-cloth coefficient
    table_friction: float = 0.8  # Newton shape material, mixed with soft_contact_mu at contact
    stretch_scale: float = 1.0  # scale the in-plane stretch and shear coefficients
    assisted: bool = True
    yaw_deg: float = 0.0

    @property
    def origin(self) -> tuple[float, float, float]:
        # near is the near edge midpoint X. center_y is the full towel centre Y.
        return (
            self.near,
            self.center_y - self.width / 2 * np.sin(np.deg2rad(self.yaw_deg)),
            self.top + self.radius + 0.001,
        )

    def initial_points(self) -> np.ndarray:
        """Rest mesh in world coordinates for geometry checks without a physics step."""
        return Rotation.from_euler("z", self.yaw_deg, degrees=True).apply(sheet(self)[0]) + self.origin


def sheet(cfg: Setup) -> tuple[np.ndarray, ...]:
    """Build a rectangular triangulation with physical in-plane coordinates in metres."""
    nx, ny = (int(np.ceil(side / cfg.spacing)) for side in (cfg.width, cfg.length))
    x, y = np.meshgrid(
        np.linspace(0, cfg.width, nx + 1), np.linspace(-cfg.length / 2, cfg.length / 2, ny + 1)
    )
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]).astype(np.float32)
    faces = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 1, a + nx + 2
            faces.extend([(a, b, c), (b, d, c)] if (i + j) % 2 else [(a, b, d), (a, d, c)])
    indices = np.asarray(faces, dtype=np.int32).ravel()
    return points, indices, points[:, :2], indices


class DriverView:
    """Two independent driver coordinates, one per hand, from the MuJoCo model."""

    def __init__(self, device: str = "cpu") -> None:
        self.q = wp.zeros((1, 1, 2), dtype=wp.float32, device=device)
        self.lower = wp.full((1, 1, 2), -np.pi / 4, dtype=wp.float32, device=device)

    def get_attribute(self, name: str, _source: object) -> wp.array:
        return {"joint_q": self.q, "joint_limit_lower": self.lower}[name]


class OmniGrasp(ParticleGrasp):
    """The coupling uses explicit pad shapes in place of a Newton wrist articulation."""

    def _gripper_collision_shapes(self) -> tuple[np.ndarray, np.ndarray, int]:
        ids = np.array(self.scene.pad_shapes, dtype=np.int32).reshape(2, -1)
        return ids[None], np.full((1, 2), ids.shape[1], np.int32), int(newton.ShapeFlags.COLLIDE_PARTICLES)


class HemPivot:
    """Let a captured patch turn about the long edge (base Y) at its nearest pin."""

    def __init__(self) -> None:
        self.reference: list[tuple[np.ndarray, np.ndarray] | None] = [None, None]

    def update(self, grasp: OmniGrasp, current: newton.State, target: newton.State) -> None:
        counts = grasp.pin_count.numpy()[0]
        if not counts.any():
            self.reference = [None, None]
            return
        offsets_host = grasp.pin_local.numpy()
        local = offsets_host[0]
        pins = grasp.pins.numpy()[0]
        xyz = current.particle_q.numpy()
        rotations = Rotation.from_quat(target.body_q.numpy()[:2, 3:]).as_matrix()
        for side, count in enumerate(counts):
            if count < 2:
                self.reference[side] = None
                continue
            ids = pins[side, :count]
            points = xyz[ids].astype(float)
            ref = self.reference[side]
            if ref is None:
                self.reference[side] = (points - points[0], local[side, 0].copy())
                continue
            offsets, anchor = ref
            # Fit the patch's current rotation in XZ by least squares. The free
            # cloth determines the angle, without a target pose or opposite edge.
            a, b = offsets[:, [0, 2]], points[:, [0, 2]]
            covariance = (a - a.mean(0)).T @ (b - b.mean(0))
            angle = np.arctan2(covariance[1, 0] - covariance[0, 1], covariance[0, 0] + covariance[1, 1])
            turned = Rotation.from_rotvec([0, angle, 0]).apply(offsets)
            local[side, :count] = anchor + turned @ rotations[side]
        # Only CPU arrays share storage with their NumPy views.
        if grasp.device.is_cuda:
            grasp.pin_local.assign(offsets_host)


class Towel:
    def __init__(self, cfg: Setup, initial: np.ndarray, *, device: str = "cpu") -> None:
        self.cfg = cfg
        self.previous = initial
        defaults = ShirtFlattenSpec()
        spec = ShirtFlattenSpec(
            self_contact_radius=cfg.layer_gap / 2,
            self_contact_friction_mu=cfg.layer_friction,
            bend_stiffness_uv=tuple(value * cfg.bend_scale for value in defaults.bend_stiffness_uv),
            stretch_stiffness_uv=tuple(value * cfg.stretch_scale for value in defaults.stretch_stiffness_uv),
            table_position=cfg.table,
            table_half_extents=cfg.table_half_extents,
            garment_position=cfg.origin,
            garment_rotation_xyzw=tuple(Rotation.from_euler("z", cfg.yaw_deg, degrees=True).as_quat()),
            garment_scale=1,
            cloth_density=cfg.mass / (cfg.width * cfg.length),
            particle_radius=cfg.radius,
            control_fps=FPS,
            sim_substeps=SUBSTEPS,
        )
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverStyle3D.register_custom_attributes(builder)
        builder.begin_world()
        box = newton.ModelBuilder.ShapeConfig(mu=cfg.table_friction, has_shape_collision=False)
        builder.add_shape_box(
            body=-1,
            hx=spec.table_half_extents[0],
            hy=spec.table_half_extents[1],
            hz=spec.table_half_extents[2],
            cfg=box,
            xform=wp.transform(wp.vec3(*cfg.table), wp.quat_identity()),
        )
        pad_shapes = []
        # Keep pad friction independent of the table in sliding experiments.
        pad = newton.ModelBuilder.ShapeConfig(mu=defaults.table_friction, has_shape_collision=False)
        for index, name in enumerate(PROXIES):
            body = builder.add_body(label=name, is_kinematic=True, lock_inertia=True)
            if index < 2:
                continue
            # Approximate the narrower inner and wider outer link4 pads, with the
            # capsule axis along link-local Z. All four follow the actual mimic FK.
            pos, radius, half = pad_geometry(name)
            pad_shapes.append(
                builder.add_shape_capsule(
                    body=body,
                    xform=wp.transform(wp.vec3(*pos), wp.quat_identity()),
                    radius=radius,
                    half_height=half,
                    cfg=pad,
                )
            )
        mesh = sheet(cfg)
        self.faces = mesh[1].reshape(-1, 3)
        particles = add_style3d_garment(builder, "procedural", spec, mesh=mesh)
        builder.end_world()
        model = builder.finalize(device=device)
        model.soft_contact_ke = spec.soft_contact_ke
        model.soft_contact_kd = spec.soft_contact_kd
        model.soft_contact_mu = spec.soft_contact_mu
        self.model = model
        self.current, self.next = model.state(), model.state()
        self.pipeline = newton.CollisionPipeline(model, soft_contact_margin=spec.cloth_contact_margin)
        self.contacts = self.pipeline.contacts()
        self.solver = newton.solvers.SolverStyle3D(
            model,
            iterations=spec.style3d_iterations,
            linear_iterations=spec.style3d_linear_iterations,
            self_contact_friction_mu=spec.self_contact_friction_mu,
            self_contact_friction_epsilon=spec.self_contact_friction_epsilon,
            self_contact_max_candidates_per_primitive=spec.self_contact_max_candidates_per_primitive,
        )
        collision = self.solver.collision
        collision.body_contact_max = self.contacts.soft_contact_max
        collision.radius = spec.self_contact_radius
        collision.friction_epsilon = spec.cloth_body_friction_epsilon
        collision.stiff_vf, collision.stiff_ee, collision.stiff_ef = (
            spec.self_contact_vf_stiffness,
            spec.self_contact_ee_stiffness,
            spec.self_contact_ef_stiffness,
        )
        self.drive = DriverView(device)
        profile = SimpleNamespace(
            attach_frames=[SimpleNamespace(position=v) for v in PAD_OFFSETS],
            gripper_coords_per_side=1,
            gripper_closed_positions=(0.0,),
            gripper_open_positions=(-np.pi / 4,),
        )
        self.grasp = OmniGrasp(
            SimpleNamespace(
                model=model,
                robot_profile=profile,
                grippers=self.drive,
                spec=spec,
                pad_shapes=pad_shapes,
                garment_particles_per_world=particles,
                end_effector_body_indices=(0, 1),
            )
        )
        self.current.body_q.assign(initial)
        self.pad_shapes = np.array(pad_shapes)
        self.pad_contacts = np.zeros(4, dtype=int)

    def step(self, frames: np.ndarray, q: np.ndarray, *, pivot: HemPivot | None = None) -> None:
        s, t = self.current, self.next
        s.clear_forces()
        t.clear_forces()
        t.body_q.assign(frames)
        vel = np.empty((len(frames), 6), dtype=np.float32)
        vel[:, :3] = (frames[:, :3] - self.previous[:, :3]) / DT
        rotation = Rotation.from_quat(frames[:, 3:]) * Rotation.from_quat(self.previous[:, 3:]).inv()
        vel[:, 3:] = rotation.as_rotvec() / DT
        t.body_qd.assign(vel)
        self.previous = frames
        self.drive.q.assign(q.reshape(1, 1, 2))
        self.integrate(pivot, count_contacts=True)

    def integrate(self, pivot: HemPivot | None, *, count_contacts: bool = False) -> None:
        """Advance from the pad poses and velocities already in the device buffer."""
        s, t = self.current, self.next
        if self.cfg.assisted:
            self.grasp.update(s, t)
            if pivot is not None:
                pivot.update(self.grasp, s, t)
            self.grasp.enforce(s, t, DT)
        # Use current cloth positions against the freshly advanced rigid poses.
        out = t.particle_q
        t.particle_q = s.particle_q
        try:
            self.pipeline.collide(t, self.contacts)
        finally:
            t.particle_q = out
        if count_contacts:
            count = int(self.contacts.soft_contact_count.numpy()[0])
            ids = self.contacts.soft_contact_shape.numpy()[:count]
            self.pad_contacts += np.bincount(ids, minlength=self.model.shape_count)[self.pad_shapes]
        self.solver.step(s, t, None, self.contacts, DT)
        self.current, self.next = t, s
