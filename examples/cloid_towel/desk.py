"""Measured desk in the base_link frame shared by Newton and MuJoCo."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Desk:
    table_width: float = 1.20  # Y, left to right
    table_depth: float = 0.60  # X, away from the base
    table_height: float = 0.75  # floor to upper surface
    table_x: float = 0.79  # provisional center, not a measured distance
    table_y: float = 0.0
    base_height: float = 0.030  # wheel mesh minimum is z = -0.030 in the G2L URDF

    @property
    def top(self) -> float:
        return self.table_height - self.base_height

    @property
    def table_half_extents(self) -> tuple[float, float, float]:
        return self.table_depth / 2, self.table_width / 2, 0.025

    @property
    def table(self) -> tuple[float, float, float]:
        return self.table_x, self.table_y, self.top - self.table_half_extents[2]

    @classmethod
    def from_report(cls, setup: dict) -> Desk:
        # Traces predating measured dimensions used a wider placeholder and a different floor.
        if "table_height" not in setup:
            return cls(
                table_width=1.30, table_depth=1.04, table_height=setup["top"] + 0.038, base_height=0.038
            )
        return cls(**{f.name: setup[f.name] for f in fields(cls)})
