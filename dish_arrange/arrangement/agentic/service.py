"""Robot service: the isolated process that owns the DishArrangeEnv and commands the robot.

``RobotService(arm, seed)`` builds the five-dish benchmark scene (``demo_scene.full_loop_scene`` or
``varied_shape_scene`` + ``stage_objects``), computes the ranked grasp hypotheses once, builds the
five lightweight physical checkers for the assisted arm, and answers tool calls via ``call(name, args)``.
Every call is logged to ``calls.jsonl`` and ``state.json`` is updated after every call so the session
runner stops immediately on the first accepted judge.

Arms (identical base tools, grasps, motion planner, and prompts; only the five checkers differ):
  raw      (alias: naive)    : observe, grasp_candidates, pick_place, settle, judge, reset, done
  assisted (alias: analytic) : + within, cfree, hand_clearance, reach, orientation
"""
from __future__ import annotations

import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ...contracts import Placement
from ...env import DishArrangeEnv
from .. import grasps as grasp_mod
from .. import planner_tweaks, policy
from ..demo_scene import full_loop_scene, stage_objects, varied_shape_scene

PLACE_Z_FOR = lambda e, o: grasp_mod.release_offset(e.assets[o])          # noqa: E731
MAX_UP_FOR = lambda e, o: grasp_mod.MAX_UP.get(e.assets[o].kind, 0.2)    # noqa: E731
SETTLE_AFTER = 500            # steps after an executed pick-and-place (task_plan.execute_task)
STEPS_PER_WAYPOINT = 4        # task_plan.STEPS_PER_WAYPOINT
ARMS = ("raw", "assisted")
ARM_ALIASES = {"raw": "raw", "naive": "raw", "assisted": "assisted", "analytic": "assisted"}
BASE_TOOLS = ("observe", "grasp_candidates", "pick_place", "settle", "judge", "reset", "done")
QUERY_TOOLS = ("within", "cfree", "hand_clearance", "reach", "orientation")


def normalize_arm(arm: str) -> str:
    if arm not in ARM_ALIASES:
        raise ValueError(f"Unknown arm {arm!r}; choose from raw (naive) or assisted (analytic)")
    return ARM_ALIASES[arm]


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _r(x, nd=4):
    return np.round(np.asarray(x, dtype=np.float64), nd).tolist()


# ----------------------------------------------------------------------------- tool schemas
_POSE = {
    "type": "object",
    "description": ("Target pose of the object. Either rack-cell form {cell, x, y, tilt}: cell 0-3, x / y = "
                    "offset (m) of the object origin from the cell centre along rack x (toward the far wall, "
                    "away from the robot) / rack y, tilt (deg) about the object's policy axis (bowls and plates "
                    "only; omitted = the default policy tilt; mugs are always inverted). Axes pinned by the "
                    "policy are ignored and reported back (plates: y set by the tine row they lean on; bowls: "
                    "x set by the far rim bar). Or {T: 4x4 world pose, row-major nested lists}. Or "
                    "{current: true} = where the object is now."),
    "properties": {"cell": {"type": "integer", "minimum": 0, "maximum": 3}, "x": {"type": "number"},
                   "y": {"type": "number"}, "tilt": {"type": "number"},
                   "T": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                   "current": {"type": "boolean"}},
}
_OBJ = {"type": "string", "description": "object id, e.g. mug_0, bowl_1, plate_0"}
_GRASP = {"type": "string", "description": "grasp name from grasp_candidates(object)"}

TOOL_SPECS = {
    "observe": dict(
        description=("Observe the scene: every object's id, kind, world pose (position, quaternion wxyz, 4x4), "
                     "bounding size, facing (tilt of its axis from world up, where its opening points), supports "
                     "(what it rests on), which rack cell it is over; the rack's pose and the four cell boxes in "
                     "world and rack frames; the arm state; episode counters. point_cloud=N adds N surface points "
                     "per object (world frame, mm precision)."),
        inputSchema={"type": "object", "properties": {"point_cloud": {"type": "integer", "minimum": 0, "maximum": 512}}}),
    "grasp_candidates": dict(
        description=("The robot's grasp hypotheses for an object (fixed per scene, ranked best first): name, "
                     "family, score, approach direction in the world frame now, whether pickup IK exists from "
                     "the object's CURRENT pose and which objects the arm/hand would touch at pickup."),
        inputSchema={"type": "object", "properties": {"object": _OBJ}, "required": ["object"]}),
    "pick_place": dict(
        description=("Plan (RRT pick-and-place primitive against the current scene) and, if planning succeeds, "
                     "EXECUTE picking the object with the named grasp and releasing it at the target pose; then "
                     "the scene settles. Returns the planning status (phase and reason when it fails; nothing "
                     "moves then), and after execution where the object ended up (pose, facing, supports, "
                     "placed / stable). Takes 0.5-5 minutes."),
        inputSchema={"type": "object", "properties": {"object": _OBJ, "grasp": _GRASP, "target": _POSE},
                     "required": ["object", "grasp", "target"]}),
    "settle": dict(
        description="Let physics run for n steps (default 300, 2 ms each) with the arm holding still; returns how far each object moved.",
        inputSchema={"type": "object", "properties": {"steps": {"type": "integer", "minimum": 1, "maximum": 5000}}}),
    "judge": dict(
        description=("Judge the current scene. Per object: placed (resting on the rack, not on a finger), stable "
                     "(stays put over 1 s of simulation), supports, facing (tilt, opening), accepted (placed, "
                     "stable and inside its orientation band: mugs opening down, tilt >= 140 deg; bowls opening "
                     "down, tilt 95-135 deg; plates tilt 60-120 deg, any opening). The episode is accepted when "
                     "every object is accepted; that ends the task."),
        inputSchema={"type": "object", "properties": {}}),
    "reset": dict(
        description="End the current episode and restore the scene to its initial state (same scene) as a new episode.",
        inputSchema={"type": "object", "properties": {}}),
    "done": dict(
        description="End the current episode: runs the judge one last time and returns it. Call reset to try again.",
        inputSchema={"type": "object", "properties": {}}),
    "within": dict(
        description=("Containment checker: logit that the object at the pose is NOT inside its rack cell "
                     "(between the tine rows, inside the side walls; a mug handle may overhang the open front). "
                     "sigmoid(logit) = P(violated); negative = OK."),
        inputSchema={"type": "object", "properties": {"object": _OBJ, "pose": _POSE}, "required": ["object", "pose"]}),
    "cfree": dict(
        description=("Collision checker: logit that object_a at pose_a and object_b at pose_b collide (or come "
                     "closer than the 1.5 cm clearance). sigmoid(logit) = P(violated); negative = OK."),
        inputSchema={"type": "object", "properties": {"object_a": _OBJ, "pose_a": _POSE, "object_b": _OBJ,
                                                      "pose_b": _POSE},
                     "required": ["object_a", "pose_a", "object_b", "pose_b"]}),
    "hand_clearance": dict(
        description=("Released-hand checker: logit that the open hand, holding the object with this grasp at the "
                     "pose, hits the cell's tine rows / far wall or another object at its current pose. "
                     "sigmoid(logit) = P(violated); negative = OK."),
        inputSchema={"type": "object", "properties": {"object": _OBJ, "grasp": _GRASP, "pose": _POSE},
                     "required": ["object", "grasp", "pose"]}),
    "reach": dict(
        description=("Reachability checker: logit that the arm canNOT reach the release hand pose (object at the "
                     "pose, held with this grasp). sigmoid(logit) = P(violated); negative = OK."),
        inputSchema={"type": "object", "properties": {"object": _OBJ, "grasp": _GRASP, "pose": _POSE},
                     "required": ["object", "grasp", "pose"]}),
    "orientation": dict(
        description=("Orientation checker for a leaning dish (bowls, plates): band_logit (planned tilt vs the "
                     "acceptance band), rest_logit with the predicted tilt after release and P(falls) (learned "
                     "settle predictor), approach_up_logit if a grasp is given (released hand would point up). "
                     "All logits: sigmoid = P(violated); negative = OK."),
        inputSchema={"type": "object", "properties": {"object": _OBJ, "pose": _POSE, "grasp": _GRASP},
                     "required": ["object", "pose"]}),
}


def tools_for(arm: str) -> List[str]:
    arm = normalize_arm(arm)
    names = list(BASE_TOOLS)
    if arm == "assisted":
        names += list(QUERY_TOOLS)
    return names


class ToolError(Exception):
    pass


# ----------------------------------------------------------------------------- grasp hypotheses
def grasp_hypotheses(env, checkers, n: int = 4, use_lndf: bool = True) -> Dict[str, list]:
    """Ranked grasps per object for its target rack pose (nominal cell 1, x = -0.08), re-ranked by
    released-hand clearance against the rack cell wires so candidates whose hand clears the tines
    rank first. Identical across raw and assisted arms. Names are made unique per object."""
    out = {}
    for oid in env.object_ids:
        T_nom = policy.rack_pose(env, oid, cell=1, x=-0.08)
        gs = grasp_mod.candidate_grasps(env, oid, T_nom, n=max(n, 6), use_lndf=use_lndf, place_z=PLACE_Z_FOR(env, oid))
        spec = dict(cell=1, dx=-0.08, dy=0.0)
        scored = []
        for g in gs:
            hc = checkers.hand_clearance(oid, g, T_nom, spec)
            scored.append((max(hc["rack"], 0.0), -g.score, g))
        scored.sort(key=lambda t: (t[0], t[1]))
        seen, keep = set(), []
        for _, _, g in scored[:n]:
            name = g.name or "grasp"
            k = 1
            while name in seen:
                k += 1
                name = f"{g.name}_{k}"
            g.name = name
            seen.add(name)
            keep.append(g)
        out[oid] = keep
    return out


# ----------------------------------------------------------------------------- service
class RobotService:
    def __init__(self, arm: str, seed: int, outdir: Path, n_mugs: int = 2, n_bowls: int = 2, n_plates: int = 1,
                 reach_mode: str = "ik", use_lndf: bool = True, prescreen: bool = False,
                 varied_shapes: bool = False):
        arm = normalize_arm(arm)
        self.arm, self.seed, self.prescreen = arm, int(seed), bool(prescreen)
        self.varied_shapes = bool(varied_shapes)
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.calls_path = self.outdir / "calls.jsonl"
        self.state_path = self.outdir / "state.json"
        t0 = time.time()
        planner_tweaks.install(task_planner=True)
        scene_cfg = (varied_shape_scene(self.seed, n_mugs=n_mugs, n_bowls=n_bowls, n_plates=n_plates)
                     if self.varied_shapes
                     else full_loop_scene(n_mugs=n_mugs, n_bowls=n_bowls, n_plates=n_plates))
        self.env = DishArrangeEnv(scene_cfg)
        self.env.reset(seed=self.seed, randomize=False)
        stage_objects(self.env, self.seed)
        self.initial_state = self.env.get_state()
        self.ids = list(self.env.object_ids)
        from .checkers import Checkers
        # The checkers object is always built once for deterministic grasp hand-clearance ranking;
        # only the assisted arm exposes the five checker tools to the agent.
        self._base_checkers = Checkers(self.env, place_z_for=PLACE_Z_FOR, reach_mode=reach_mode)
        self.checkers = self._base_checkers if arm == "assisted" else None
        self.hyps = grasp_hypotheses(self.env, self._base_checkers, use_lndf=use_lndf)
        self.env.set_state(self.initial_state)
        self.tool_names = tools_for(arm)
        self.n_calls = 0
        self.episodes: List[dict] = []
        self.first_accept: Optional[dict] = None
        self.attempt = 0
        self._new_episode("start")
        self.setup_s = time.time() - t0
        obj_specs = {}
        for sp in scene_cfg.objects:
            a = self.env.assets[sp.object_id]
            entry = dict(kind=sp.kind, size_xyz=_r(a.extents, 4))
            if sp.mug_id is not None:
                entry["mug_id"] = sp.mug_id
            if sp.radius is not None:
                entry["radius"] = float(sp.radius)
            if sp.height is not None:
                entry["height"] = float(sp.height)
            obj_specs[sp.object_id] = entry
        self.meta = dict(arm=arm, seed=self.seed, tools=self.tool_names, objects=self.ids, setup_s=self.setup_s,
                         scene=dict(mugs=n_mugs, bowls=n_bowls, plates=n_plates, varied_shapes=self.varied_shapes,
                                    objects=obj_specs),
                         reach_mode=reach_mode,
                         prescreen=self.prescreen,
                         grasps={o: [g.name for g in gs] for o, gs in self.hyps.items()})
        self._write_state()

    # ------------------------------------------------------------------ bookkeeping
    def _new_episode(self, why: str):
        if self.episodes and self.episodes[-1]["end"] is None:
            self.episodes[-1].update(end=time.time(), end_reason=why)
        self.episodes.append(dict(index=len(self.episodes), start=time.time(), end=None, end_reason=None,
                                  tool_calls=0, pick_place=0, planned_ok=0, plan_failed=0, executed=0,
                                  judge=0, rejections=0, accepted=False))

    @property
    def ep(self) -> dict:
        return self.episodes[-1]

    def _write_state(self):
        st = dict(meta=self.meta, n_calls=self.n_calls, episodes=self.episodes, first_accept=self.first_accept,
                  success=self.first_accept is not None, updated=time.time())
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=1, default=float))
        tmp.replace(self.state_path)

    def tool_list(self) -> List[dict]:
        return [dict(name=n, description=TOOL_SPECS[n]["description"], inputSchema=TOOL_SPECS[n]["inputSchema"])
                for n in self.tool_names]

    def call(self, name: str, args: Optional[dict], source: str = "mcp") -> dict:
        args = dict(args or {})
        t0 = time.time()
        self.n_calls += 1
        self.ep["tool_calls"] += 1
        ep_index = self.ep["index"]
        ok, err = True, None
        try:
            if name not in self.tool_names:
                raise ToolError(f"unknown tool {name!r}; available: {', '.join(self.tool_names)}")
            res = getattr(self, f"t_{name}")(**args)
        except ToolError as e:
            ok, err, res = False, str(e), dict(error=str(e))
        except TypeError as e:
            ok, err, res = False, f"bad arguments: {e}", dict(error=f"bad arguments: {e}")
        except Exception as e:                      # a simulator / planner exception must not kill the session
            ok, err = False, f"{type(e).__name__}: {e}"
            res = dict(error=err, traceback=traceback.format_exc(limit=4)[-1500:])
        t1 = time.time()
        row = dict(i=self.n_calls, tool=name, source=source, episode=ep_index, t0=t0, t1=t1, t0_iso=iso(t0),
                   t1_iso=iso(t1), dur_s=round(t1 - t0, 3), ok=ok, error=err, args=args, summary=res.get("_summary"))
        res.pop("_summary", None)
        with self.calls_path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        self._write_state()
        return res

    # ------------------------------------------------------------------ pose resolution
    def _check_obj(self, oid: str):
        if oid not in self.ids:
            raise ToolError(f"unknown object {oid!r}; objects: {', '.join(self.ids)}")

    def _grasp(self, oid: str, name: str):
        for g in self.hyps.get(oid, []):
            if g.name == name:
                return g
        raise ToolError(f"unknown grasp {name!r} for {oid}; grasps: {', '.join(g.name for g in self.hyps.get(oid, []))}")

    def _cell_of(self, xy_rack) -> int:
        cy = self._base_checkers.scorer.centers_np[:, 1]
        return int(np.argmin(np.abs(cy - float(xy_rack[1]))))

    def _spec_of(self, T: np.ndarray, cell: Optional[int] = None) -> dict:
        T_ro = np.linalg.inv(self.env.cfg.rack.T_world_rack()) @ T
        k = self._cell_of(T_ro[:2, 3]) if cell is None else int(cell)
        c = self._base_checkers.scorer.centers_np[k]
        tilt = float(np.degrees(np.arccos(np.clip(T[2, 2], -1.0, 1.0))))
        return dict(cell=k, dx=float(T_ro[0, 3] - c[0]), dy=float(T_ro[1, 3] - c[1]), tilt=tilt)

    def _resolve(self, oid: str, pose) -> tuple:
        """pose -> (T_world_obj, spec)."""
        if not isinstance(pose, dict):
            raise ToolError("pose must be an object: {cell, x, y, tilt} or {T: 4x4} or {current: true}")
        if pose.get("current"):
            T = self.env.T_world_obj(oid)
            return T, self._spec_of(T)
        if pose.get("T") is not None:
            T = np.asarray(pose["T"], dtype=np.float64)
            if T.shape != (4, 4):
                raise ToolError("T must be a 4x4 nested list")
            R = T[:3, :3]
            if np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
                raise ToolError("T[:3,:3] is not a rotation matrix")
            return T, self._spec_of(T)
        if "cell" not in pose:
            raise ToolError("pose needs 'cell' (or 'T', or 'current')")
        cell = int(pose["cell"])
        if not 0 <= cell < self.env.cfg.rack.n_slots:
            raise ToolError(f"cell must be 0..{self.env.cfg.rack.n_slots - 1}")
        dx, dy = float(pose.get("x", 0.0) or 0.0), float(pose.get("y", 0.0) or 0.0)
        tilt = pose.get("tilt")
        mode = policy.target_mode(self.env.assets[oid])
        if tilt is not None and not mode.leaning:
            tilt = None                                     # mugs: always the inverted policy pose
        cy = float(self._base_checkers.scorer.centers_np[cell, 1])
        cx = float(self._base_checkers.scorer.centers_np[cell, 0])
        T = policy.rack_pose(self.env, oid, cell, x=cx + dx, y=cy + dy,
                             tilt_deg=None if tilt is None else float(tilt))
        spec = self._spec_of(T, cell)
        if mode.leaning:
            spec["tilt"] = float(mode.tilt_deg if tilt is None else tilt)
        return T, spec

    # ------------------------------------------------------------------ observation helpers
    def _facing(self, oid):
        f = policy.facing(self.env, oid)
        return dict(tilt_deg=round(f["tilt_deg"], 1), opening=f["opening"])

    def _obj_view(self, oid: str) -> dict:
        T = self.env.T_world_obj(oid)
        p, q = self.env.get_object_pose(oid)
        a = self.env.assets[oid]
        T_ro = np.linalg.inv(self.env.cfg.rack.T_world_rack()) @ T
        cfg = self.env.cfg.rack
        in_rack = abs(T_ro[0, 3]) <= cfg.slot_width / 2 and abs(T_ro[1, 3]) <= cfg.length / 2
        mode = policy.target_mode(a)
        return dict(id=oid, kind=a.kind, pos=_r(p), quat_wxyz=_r(q), T=_r(T), size_xyz=_r(a.extents, 3),
                    policy_mode=mode.name, policy_tilt_deg=mode.tilt_deg, facing=self._facing(oid),
                    supports=self.env.object_supports(oid),
                    rack_cell=self._cell_of(T_ro[:2, 3]) if in_rack else None,
                    rack_xy=_r(T_ro[:2, 3]))

    def _rack_view(self) -> dict:
        cfg = self.env.cfg.rack
        T_wr = cfg.T_world_rack()
        cells = []
        for k in range(cfg.n_slots):
            xmin, xmax, ymin, ymax = policy.cell_bounds(cfg, k)
            corners = np.array([[xmin, ymin, 0, 1], [xmax, ymax, 0, 1]]) @ T_wr.T
            c = self._base_checkers.scorer.centers_np[k]
            cells.append(dict(cell=k, rack_box_xy=_r([xmin, xmax, ymin, ymax]), centre_rack_xy=_r(c),
                              world_box_xy=_r([min(corners[:, 0]), max(corners[:, 0]), min(corners[:, 1]), max(corners[:, 1])])))
        return dict(T_world_rack=_r(T_wr), size_xy=_r([cfg.slot_width, cfg.length]), tine_height=cfg.tine_height,
                    rim_height=cfg.rim_height, base_height=cfg.base_height, open_front="-x (toward the robot)",
                    cells=cells,
                    note=("rack frame: x toward the far wall (away from the robot, open front at -x), y along the "
                          "rack, z up; cells are separated by tine rows along rack x"))

    # ------------------------------------------------------------------ tools: base
    def t_observe(self, point_cloud: int = 0) -> dict:
        objs = [self._obj_view(o) for o in self.ids]
        if point_cloud:
            for o in objs:
                o["point_cloud_world"] = _r(self.env.get_point_cloud(o["id"], n=int(point_cloud), frame="world"), 3)
        return dict(objects=objs, rack=self._rack_view(),
                    robot=dict(arm_q=_r(self.env.arm_q, 3), gripper_width_per_finger=round(float(self.env.gripper_width), 4),
                               base="world origin, z up; table top z = 0"),
                    episode=dict(index=self.ep["index"], tool_calls=self.ep["tool_calls"],
                                 pick_place=self.ep["pick_place"], ended=self.ep["end"] is not None),
                    _summary="observe")

    def t_grasp_candidates(self, object: str) -> dict:
        self._check_obj(object)
        from ..grasps import _ik_and_hits
        T = self.env.T_world_obj(object)
        rows = []
        for g in self.hyps[object]:
            q, _, hits = _ik_and_hits(self.env, g, T, carrying=False)
            blockers = sorted({b for pair in hits for b in pair if b in self.ids and b != object})
            touches = sorted({"-".join(p) for p in hits})
            Tt = g.tcp_in_world(T)
            rows.append(dict(name=g.name, score=round(float(g.score), 3), pickup_ik=q is not None,
                             pickup_blocked_by=blockers, pickup_contacts=touches,
                             approach_world=_r(Tt[:3, 2], 3), tcp_world=_r(Tt[:3, 3], 3),
                             closing_axis_world=_r(Tt[:3, 1], 3), width=round(float(g.width), 4)))
        return dict(object=object, grasps=rows, _summary=f"{len(rows)} grasps")

    def _ended(self):
        if self.ep["end"] is not None:
            raise ToolError("the episode has ended (done / accepted); call reset to start a new one")

    def t_pick_place(self, object: str, grasp: str, target: dict) -> dict:
        self._check_obj(object)
        self._ended()
        g = self._grasp(object, grasp)
        T, spec = self._resolve(object, target)
        self.attempt += 1
        self.ep["pick_place"] += 1
        env = self.env
        placement = Placement(object_id=object, T_world_obj=T, slot=f"slot_{spec['cell']}")
        t0 = time.perf_counter()
        seed = 1000 * self.seed + 10 * self.attempt
        if self.prescreen:          # the task planner with its planning-world settle check (EVAL.md: off)
            from ..task_plan import plan_task
            plan = plan_task(env, [(placement, [g])], seed=seed, max_grasps=1, place_z_for=PLACE_Z_FOR,
                             max_up_for=MAX_UP_FOR, reorder=False)
            ok = plan.complete
            res = plan.steps[0].result if plan.steps else None
            fail = None if ok else dict(phase=plan.blame.phase, reason=plan.blame.reason, status="failed")
        else:                       # the pick-and-place primitive the task planner calls (planner_tweaks v2)
            from .. import task_plan
            if not g.feasible_at(T, MAX_UP_FOR(env, object)):
                res, ok = None, False
                fail = dict(status="infeasible", phase="approach", reason="gripper would point up at the target")
            else:
                state = env.get_state()
                res = task_plan.plan_pick_place(env, g, placement, seed=seed, place_z=PLACE_Z_FOR(env, object))
                env.set_state(state)
                ok = res.ok
                fail = None if ok else dict(status=res.status, phase=res.phase, reason=res.reason)
        plan_s = time.perf_counter() - t0
        out = dict(object=object, grasp=grasp, target_spec=spec, target_T=_r(T), plan_s=round(plan_s, 1))
        if not ok:
            self.ep["plan_failed"] += 1
            out.update(planned=False, executed=False, failure=fail)
            out["_summary"] = f"plan failed: {fail['phase']}: {fail['reason'][:80]}"
            return out
        self.ep["planned_ok"] += 1
        t1 = time.perf_counter()
        env.follow_trajectory(res.joint_traj, res.gripper_cmds, steps_per_waypoint=STEPS_PER_WAYPOINT)
        env.settle(SETTLE_AFTER)
        self.ep["executed"] += 1
        T_fin = env.T_world_obj(object)
        sup = env.object_supports(object)
        stab = env.check_stability([object], n_steps=400)[object]
        f = self._facing(object)
        from ..task_plan import pose_drift
        dpos, dang = pose_drift(T, T_fin)
        kind = env.assets[object].kind
        out.update(planned=True, executed=True, exec_s=round(time.perf_counter() - t1, 1),
                   final=dict(pos=_r(T_fin[:3, 3]), T=_r(T_fin), facing=f, supports=sup,
                              placed="rack" in sup and "finger" not in sup, stable=bool(stab["stable"]),
                              in_band=policy.facing_ok(kind, f), spec=self._spec_of(T_fin),
                              offset_from_target_cm=round(100 * dpos, 1), rotation_from_target_deg=round(dang, 1)))
        others = {}
        for o in self.ids:
            if o != object:
                others[o] = dict(supports=env.object_supports(o), facing=self._facing(o))
        out["others"] = others
        out["_summary"] = (f"executed: placed={out['final']['placed']} stable={out['final']['stable']} "
                           f"tilt={f['tilt_deg']} {f['opening']}")
        return out

    def t_settle(self, steps: int = 300) -> dict:
        self._ended()
        before = {o: self.env.T_world_obj(o) for o in self.ids}
        self.env.settle(int(steps))
        from ..task_plan import pose_drift
        moved = {}
        for o in self.ids:
            d, a = pose_drift(before[o], self.env.T_world_obj(o))
            moved[o] = dict(moved_cm=round(100 * d, 2), rotated_deg=round(a, 1))
        return dict(steps=int(steps), moved=moved, _summary=f"settle {steps}")

    def _judge(self) -> dict:
        env = self.env
        stab = env.check_stability(self.ids, n_steps=500)
        per = {}
        for o in self.ids:
            f = self._facing(o)
            sup = env.object_supports(o)
            placed = "rack" in sup and "finger" not in sup
            kind = env.assets[o].kind
            band = policy.accept_band(kind)
            in_band = policy.facing_ok(kind, f)
            per[o] = dict(kind=kind, placed=placed, stable=bool(stab[o]["stable"]), supports=sup, facing=f,
                          band=dict(opening=band[0], tilt_min=band[1], tilt_max=band[2]), in_band=in_band,
                          accepted=bool(placed and stab[o]["stable"] and in_band))
        touching = sorted({tuple(sorted((c["body1"], c["body2"]))) for c in env.get_contacts()
                           if c["body1"] in self.ids and c["body2"] in self.ids})
        acc = all(v["accepted"] for v in per.values())
        return dict(accepted=acc, n_accepted=sum(v["accepted"] for v in per.values()), n_objects=len(self.ids),
                    objects=per, object_object_contacts=[list(t) for t in touching])

    def _record_judge(self, j: dict, via: str):
        self.ep["judge"] += 1
        if j["accepted"]:
            self.ep["accepted"] = True
            if self.first_accept is None:
                self.first_accept = dict(t=time.time(), t_iso=iso(time.time()), episode=self.ep["index"],
                                         tool_call=self.n_calls, via=via)
            self.ep.update(end=time.time(), end_reason="accepted")
            j["message"] = "Episode accepted: the task is complete. Stop now."
        else:
            self.ep["rejections"] += 1

    def t_judge(self) -> dict:
        j = self._judge()
        if self.ep["end"] is None:
            self._record_judge(j, "judge")
        j["_summary"] = f"judge accepted={j['accepted']} {j['n_accepted']}/{j['n_objects']}"
        return j

    def t_done(self) -> dict:
        self._ended()
        j = self._judge()
        self._record_judge(j, "done")
        if self.ep["end"] is None:
            self.ep.update(end=time.time(), end_reason="done")
        j["episode_ended"] = True
        j["_summary"] = f"done accepted={j['accepted']} {j['n_accepted']}/{j['n_objects']}"
        return j

    def t_reset(self) -> dict:
        self.env.set_state(self.initial_state)
        self._new_episode("reset")
        return dict(episode=self.ep["index"], message="scene restored to its initial state; new episode started",
                    _summary=f"reset -> episode {self.ep['index']}")

    # ------------------------------------------------------------------ tools: checkers
    def _need_checkers(self):
        if self.checkers is None:
            raise ToolError("no checkers in this arm")

    def t_within(self, object: str, pose: dict) -> dict:
        self._need_checkers(); self._check_obj(object)
        T, spec = self._resolve(object, pose)
        r = self.checkers.within(object, spec)
        r["_summary"] = f"within {r['logit']}"
        return r

    def t_cfree(self, object_a: str, pose_a: dict, object_b: str, pose_b: dict) -> dict:
        self._need_checkers(); self._check_obj(object_a); self._check_obj(object_b)
        if object_a == object_b:
            raise ToolError("object_a and object_b must differ")
        _, sa = self._resolve(object_a, pose_a)
        _, sb = self._resolve(object_b, pose_b)
        r = self.checkers.cfree(object_a, sa, object_b, sb)
        r["_summary"] = f"cfree {r['logit']}"
        return r

    def t_hand_clearance(self, object: str, grasp: str, pose: dict) -> dict:
        self._need_checkers(); self._check_obj(object)
        g = self._grasp(object, grasp)
        T, spec = self._resolve(object, pose)
        r = self.checkers.hand_clearance(object, g, T, spec)
        r["_summary"] = f"hand {r['logit']}"
        return r

    def t_reach(self, object: str, grasp: str, pose: dict) -> dict:
        self._need_checkers(); self._check_obj(object)
        g = self._grasp(object, grasp)
        T, _ = self._resolve(object, pose)
        r = self.checkers.reach(object, g, T)
        r["_summary"] = f"reach {r['logit']}"
        return r

    def t_orientation(self, object: str, pose: dict, grasp: Optional[str] = None) -> dict:
        self._need_checkers(); self._check_obj(object)
        T, spec = self._resolve(object, pose)
        r = self.checkers.orientation(object, spec, T, None if grasp is None else self._grasp(object, grasp))
        r["_summary"] = f"orientation band={r['band_logit']} rest={r.get('rest_logit')}"
        return r
