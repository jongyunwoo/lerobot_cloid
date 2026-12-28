"""ClothDojo layout and Poly Haven diffuse maps for the CLOiD MuJoCo replay."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco as mj
import numpy as np
from clothdojo.assets.materials import load_material_catalog
from clothdojo.data.isaac_render import MaterialAppearance, VisualLayout, sample_visual_layout
from desk import Desk
from fold_metrics import MaterialGrid
from PIL import Image
from robot import nums


def terry_layout(seed: int, trial: int, *, include_room: bool = False) -> VisualLayout:
    """Use the same independent material and lighting streams for both renderers."""
    layout = sample_visual_layout(
        seed, trial, randomize=("table", "ground", "lighting", "background"), include_room=include_room
    )
    return replace(layout, cloth=MaterialAppearance("terry_cloth", "Diffuse"))


@dataclass
class DojoAppearance:
    seed: int
    layout: VisualLayout
    paths: dict[str, Path]
    preview: bool

    @classmethod
    def sample(cls, seed: int, trial: int, assets: Path, *, preview: bool = False) -> DojoAppearance:
        layout = terry_layout(seed, trial)
        catalog = load_material_catalog()
        paths = {}
        for role in ("cloth", "table", "ground"):
            choice = getattr(layout, role)
            material = catalog.material(choice.material)
            if preview:
                path = assets / f"{material.id}.png"
            else:
                path = material.directory(assets / "polyhaven") / material.base_color_name(
                    choice.color_channel
                )
            if not path.is_file():
                raise FileNotFoundError(f"Missing {role} map {path}. Check the asset directory and seed.")
            paths[role] = path.resolve()
        return cls(seed, layout, paths, preview)

    def bind(
        self, xml: ET.Element, points: np.ndarray, edges: np.ndarray, desk: Desk
    ) -> dict[str, np.ndarray]:
        """Bind the rest-pose UVs once so the pattern travels with each cloth vertex."""
        asset, world = xml.find("asset"), xml.find("worldbody")
        catalog = load_material_catalog()
        textures = {}
        for role, names in (
            ("cloth", ("front", "back", "rim")),
            ("table", ("tabletop",)),
            ("ground", ("floor",)),
        ):
            material = catalog.material(getattr(self.layout, role).material)
            with Image.open(self.paths[role]) as source:
                pixels = np.asarray(source.convert("RGB"))
            textures[role] = pixels
            height, width = pixels.shape[:2]
            ET.SubElement(
                asset, "texture", name=role, type="2d", builtin="flat", width=str(width), height=str(height)
            )
            repeat = material.uv_scale()
            if role == "cloth":
                xy = points[:, :2] @ MaterialGrid.from_points(points).axes
                xy -= xy.min(axis=0)
                uv = xy * 100 * repeat  # ClothDojo cloth coordinates are in cm.
                for name in ("front", "back"):
                    asset.find(f"mesh[@name='{name}']").set("texcoord", nums(uv))
                rim_uv = uv[edges[:, [0, 0, 1, 1]]]
                asset.find("mesh[@name='rim']").set("texcoord", nums(rim_uv))
                repeat = (1, 1)
            ET.SubElement(
                asset,
                "material",
                name=role,
                texture=role,
                texrepeat=nums(repeat),
                texuniform="false" if role == "cloth" else "true",
                specular="0.015" if role == "cloth" else "0.09",
            )
            for name in names:
                geom = world.find(f"geom[@name='{name}']")
                geom.attrib.pop("rgba", None)
                geom.set("material", role)

        # Keep the backdrop fixed and the shadow frustum centred on the work surface.
        ET.SubElement(xml, "statistic", center=nums(desk.table), extent="2.4")
        ET.SubElement(xml.find("visual"), "map", shadowclip=".65", znear=".025", zfar="10")
        xml.find("visual/quality").set("shadowsize", "2048")
        for pos, size, color in (
            ((3.4, 0, 1.45), ".025 4 1.5", ".75 .77 .78 1"),
            ((3.365, 0, 0.045 - desk.base_height), ".01 4 .045", ".49 .51 .52 1"),
        ):
            ET.SubElement(
                world, "geom", type="box", size=size, pos=nums(pos), rgba=color, contype="0", conaffinity="0"
            )

        # Approximate the sampled Isaac area light with a directional key and a soft fill.
        lighting = self.layout.lighting
        key = world.find("light")
        direction = np.array([desk.table_x, desk.table_y, desk.top]) - lighting.position
        key.set("pos", nums(lighting.position))
        key.set("dir", nums(direction))
        warmth = np.clip((6500 - lighting.temperature) / 2500, -1, 1)
        tint = np.array([1 + 0.12 * warmth, 1, 1 - 0.28 * warmth])
        key.set("diffuse", nums(0.40 * tint * np.sqrt(lighting.intensity / 17000)))
        xml.find("visual/headlight").set("ambient", ".49 .49 .49")
        xml.find("visual/headlight").set("diffuse", ".30 .30 .30")
        return textures

    @staticmethod
    def upload(model: mj.MjModel, textures: dict[str, np.ndarray]) -> None:
        for role, pixels in textures.items():
            start = model.tex_adr[model.texture(role).id]
            model.tex_data[start : start + pixels.size] = pixels.ravel()

    def metadata(self) -> dict:
        return {
            "base_seed": self.seed,
            "layout": asdict(self.layout),
            "maps": {role: str(path) for role, path in self.paths.items()},
            "preview_maps": self.preview,
            "renderer": "MuJoCo diffuse RGB, approximate directional lighting",
        }
