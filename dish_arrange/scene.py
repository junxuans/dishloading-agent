"""Scene configuration and MJCF generation.

The scene = FR3+hand (assets/fr3_hand.xml) + table + rack + N free objects + cameras.
`build_scene_xml` returns a complete MJCF string with absolute asset paths so it
can be compiled from a string anywhere. `save_scene_xml` writes a copy next to
the assets for teammates, together with a JSON sidecar of the config.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .assets import (ASSET_DIR, DEFAULT_MUGS, NDF_DEFAULT_SCALE, ObjectAsset, list_ndf_mugs,
                     make_bowl, make_plate, make_simple_cup, prepare_ndf_mug)
from .rack import RackConfig, rack_body_xml

ROBOT_XML = ASSET_DIR / "fr3_hand.xml"


@dataclass
class ObjectSpec:
    object_id: str                      # e.g. "mug_0" (also the MuJoCo body name)
    kind: str = "ndf_mug"               # "ndf_mug" | "simple_cup" | "bowl" | "plate"
    mug_id: Optional[str] = None        # NDF mug hash (prefix ok); None -> first mug
    scale: float = NDF_DEFAULT_SCALE
    mass: float = 0.3
    rgba: Tuple[float, float, float, float] = (0.85, 0.85, 0.9, 1.0)
    radius: Optional[float] = None
    height: Optional[float] = None
    design: Optional[str] = None        # kind "utensil": a name in dish_arrange.utensils.CATALOG

    def load_asset(self) -> ObjectAsset:
        if self.kind == "ndf_mug":
            mug_id = self.mug_id or DEFAULT_MUGS[0]
            return prepare_ndf_mug(mug_id, scale=self.scale, mass=self.mass, verbose=False)
        if self.kind == "simple_cup":
            kw = dict(name=f"simple_cup_{self.object_id}", mass=self.mass, rgba=self.rgba)
            if self.radius is not None:
                kw["radius"] = self.radius
            if self.height is not None:
                kw["height"] = self.height
            return make_simple_cup(**kw)
        if self.kind == "bowl":
            kw = dict(name=f"bowl_{self.object_id}", mass=self.mass, rgba=self.rgba)
            if self.radius is not None:
                kw["radius"] = self.radius
            if self.height is not None:
                kw["height"] = self.height
            return make_bowl(**kw)
        if self.kind == "plate":
            kw = dict(name=f"plate_{self.object_id}", mass=self.mass, rgba=self.rgba)
            if self.radius is not None:
                kw["radius"] = self.radius
            if self.height is not None:
                kw["height"] = self.height
            return make_plate(**kw)
        if self.kind == "utensil":
            from .utensils import make_utensil
            return make_utensil(self.design, name=f"{self.design}_{self.object_id}", mass=self.mass,
                                rgba=self.rgba)
        raise ValueError(self.kind)


@dataclass
class SceneConfig:
    objects: List[ObjectSpec] = field(default_factory=lambda: [
        ObjectSpec("mug_0", "ndf_mug", mug_id=DEFAULT_MUGS[0]),
        ObjectSpec("mug_1", "ndf_mug", mug_id=DEFAULT_MUGS[1]),
    ])
    rack: RackConfig = field(default_factory=RackConfig)
    # Table top is z=0; the table block extends below. Size = half-extents (x, y, z).
    table_center: Tuple[float, float] = (0.45, 0.0)
    table_half_size: Tuple[float, float, float] = (0.6, 0.7, 0.02)
    # Region (x_lo, x_hi, y_lo, y_hi) on the table where objects are spawned.
    spawn_region: Tuple[float, float, float, float] = (0.30, 0.65, -0.05, 0.45)
    spawn_min_gap: float = 0.02       # min clearance between spawned objects
    spawn_yaw_range: Tuple[float, float] = (-np.pi, np.pi)
    timestep: float = 0.002
    object_friction: Tuple[float, float, float] = (1.0, 0.005, 0.0001)
    name: str = "dish_arrange"

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1, default=lambda o: list(o) if isinstance(o, np.ndarray) else o)

    @staticmethod
    def from_json(text: str) -> "SceneConfig":
        """Inverse of ``to_json`` (lists become tuples; nested dataclasses are rebuilt)."""
        d = json.loads(text)
        objs = [ObjectSpec(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in o.items()}) for o in d.pop("objects")]
        rack = RackConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.pop("rack").items()})
        rest = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
        return SceneConfig(objects=objs, rack=rack, **rest)

    @staticmethod
    def simple(n_objects: int = 1, **kw) -> "SceneConfig":
        """Easy baseline: procedural cups only (no mesh decomposition needed)."""
        objs = [ObjectSpec(f"mug_{i}", "simple_cup", mass=0.15, rgba=(0.9, 0.6, 0.3, 1.0))
                for i in range(n_objects)]
        return SceneConfig(objects=objs, name=f"simple_{n_objects}", **kw)

    @staticmethod
    def ndf(mug_ids: Optional[List[str]] = None, n_objects: int = 2, scale: float = NDF_DEFAULT_SCALE,
            **kw) -> "SceneConfig":
        mug_ids = mug_ids or DEFAULT_MUGS[:n_objects]
        objs = [ObjectSpec(f"mug_{i}", "ndf_mug", mug_id=m, scale=scale) for i, m in enumerate(mug_ids)]
        return SceneConfig(objects=objs, name=f"ndf_{len(objs)}", **kw)

    @staticmethod
    def tableware() -> "SceneConfig":
        """Two cups, a bowl, and a plate. Four rack slots, one per dish."""
        specs = [
            ObjectSpec("cup_0", "simple_cup", mass=0.15, rgba=(0.90, 0.55, 0.25, 1.0)),
            ObjectSpec("cup_1", "simple_cup", mass=0.13, rgba=(0.25, 0.45, 0.75, 1.0),
                       radius=0.032, height=0.11),
            ObjectSpec("bowl_0", "bowl", mass=0.18, rgba=(0.20, 0.55, 0.40, 1.0)),
            ObjectSpec("plate_0", "plate", mass=0.22, rgba=(0.88, 0.88, 0.90, 1.0)),
        ]
        return SceneConfig(objects=specs, rack=RackConfig(n_slots=4, slot_spacing=0.14), name="tableware")


CAMERAS_XML = """
  <camera name="front" pos="1.6 0.0 0.9" xyaxes="0 1 0 -0.5 0 0.87" fovy="45"/>
  <camera name="side" pos="0.5 1.3 0.8" xyaxes="-1 0 0 0 -0.5 0.87" fovy="45"/>
  <camera name="top" pos="0.5 0.0 1.6" xyaxes="0 1 0 -1 0 0" fovy="55"/>
  <camera name="rack_cam" pos="1.1 -0.9 0.6" xyaxes="0.7 0.7 0 -0.35 0.35 0.87" fovy="50"/>
"""


def build_scene_xml(cfg: SceneConfig, assets: Optional[Dict[str, ObjectAsset]] = None) -> str:
    """Return the full MJCF for the configured scene (absolute asset paths)."""
    if assets is None:
        assets = {o.object_id: o.load_asset() for o in cfg.objects}
    mesh_lines, body_lines = [], []
    for idx, spec in enumerate(cfg.objects):
        a = assets[spec.object_id]
        if a.mesh_assets_xml:
            mesh_lines.append(a.mesh_assets_xml)
        geoms = a.body_geoms_xml
        if a.kind == "ndf_mug":
            rgba = " ".join(f"{c:.3f}" for c in spec.rgba)
            geoms = geoms.replace('rgba="0.85 0.85 0.9 1"', f'rgba="{rgba}"')
        # Spawn above the table; reset() places objects properly.
        body_lines.append(
            f'<body name="{spec.object_id}" pos="{0.5 + 0.3 * idx:.3f} 0.2 {0.3 + 0.05 * idx:.3f}">\n'
            f'  <freejoint name="{spec.object_id}_joint"/>\n'
            f'  <site name="{spec.object_id}_origin" pos="0 0 0" size="0.003" rgba="0 1 0 0.6" group="4"/>\n'
            + "\n".join("  " + l for l in geoms.splitlines()) + "\n</body>")

    tc = cfg.table_center
    ts = cfg.table_half_size
    fr = " ".join(f"{v}" for v in cfg.object_friction)
    xml = f"""<mujoco model="{cfg.name}">
  <include file="{ROBOT_XML}"/>
  <compiler angle="radian" meshdir="{ASSET_DIR}" autolimits="true"/>
  <option timestep="{cfg.timestep}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3"/>
  <size memory="64M"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="150" elevation="-25" offwidth="1280" offheight="960"/>
  </visual>

  <default>
    <default class="object_visual">
      <geom type="mesh" group="2" contype="0" conaffinity="0" mass="0" density="0"/>
    </default>
    <default class="object_collision">
      <geom type="mesh" group="3" friction="{fr}" condim="4" solref="0.01 1" solimp="0.95 0.99 0.001"
            rgba="0.8 0.8 0.85 0.3"/>
    </default>
    <default class="rack">
      <geom group="0" friction="0.8 0.005 0.0001" condim="3"/>
    </default>
  </default>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="table_mat" rgba="0.72 0.6 0.45 1"/>
{chr(10).join("    " + l for l in chr(10).join(mesh_lines).splitlines())}
  </asset>

  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" directional="true"/>
    <light pos="1.5 1.0 2.0" dir="-0.5 -0.3 -1" diffuse="0.5 0.5 0.5"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane" pos="0 0 {-2*ts[2]-0.75}"/>
    <geom name="table_top" type="box" size="{ts[0]} {ts[1]} {ts[2]}" pos="{tc[0]} {tc[1]} {-ts[2]}"
          material="table_mat" friction="{fr}" condim="4"/>
    <geom name="table_leg" type="box" size="{ts[0]*0.9} {ts[1]*0.9} 0.375" pos="{tc[0]} {tc[1]} {-2*ts[2]-0.375}"
          rgba="0.4 0.35 0.3 1" contype="0" conaffinity="0"/>
{CAMERAS_XML}
{chr(10).join("    " + l for l in rack_body_xml(cfg.rack).splitlines())}

{chr(10).join("    " + l for l in chr(10).join(body_lines).splitlines())}
  </worldbody>
</mujoco>
"""
    return xml


def save_scene_xml(cfg: SceneConfig, path: Optional[Path] = None) -> Path:
    """Write the scene MJCF plus a JSON sidecar; returns the xml path."""
    path = Path(path) if path else ASSET_DIR / "scenes" / f"{cfg.name}.xml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_scene_xml(cfg))
    path.with_suffix(".json").write_text(cfg.to_json())
    return path
