"""Greedy versus joint selection of complete rack arrangements (coordinator side).

Junxuan's module will supply the learned energies; until then this file supplies a
*stand-in* with the same shape so the comparison harness, the hard scenes and the
coordinator can be built and tested now:

    E(arrangement) = sum_i E_place(i) + sum_{i<j} E_pair(i, j)

* ``E_place``: preference for a placement on its own: centred in the slot, handle pointing
  away from the robot, short travel. A placeholder for the NDF placement energy.
* ``E_pair`` and the collision part of ``E_place``: an **oracle** collision-free energy from
  the simulator (objects posed kinematically, penetrating contacts with the rack or each
  other, plus a settle test). The learned ``E_cfree`` is trained to imitate exactly these
  labels, so the oracle is the upper bound the learned model is compared against.

Selection, with the same candidates and energy:

* ``greedy``: objects in their given order; each takes its lowest-energy candidate given the
  objects already committed, and never revisits them.
* ``joint``: best-first search over complete assignments (distinct slots), top ``n`` kept.

Candidates per object: every slot x in-slot offset along the rack's slot axis x yaw
(handled objects only; symmetric ones keep a free yaw).
"""
from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..contracts import euler_xyz_to_quat, pose_to_mat

COLLIDE = 50.0          # energy of a placement that penetrates the rack or a neighbour
PENETRATION = 0.0015    # contact distance below -PENETRATION counts as a collision (m)
OFFSETS = (0.0, -0.025, 0.025)
# Yaw in the rack frame for objects with a handle (handle along object +y):
# -pi/2 handle -> rack +x (away from the robot, the default), +pi/2 toward it, 0 / pi along the slot axis.
HANDLE_YAWS = {-np.pi / 2: 0.0, np.pi / 2: 0.4, 0.0: 0.8, np.pi: 0.8}


@dataclass
class Cand:
    object_id: str
    slot: int
    dy: float
    yaw: float
    T: np.ndarray
    pref: float                     # E_place without the collision term
    collide: bool = False           # alone in the rack: penetrates the rack or falls over
    why: str = ""

    @property
    def energy(self) -> float:
        return self.pref + (COLLIDE if self.collide else 0.0)

    def key(self):
        return (self.object_id, self.slot, round(self.dy, 4), round(self.yaw, 4))


@dataclass
class Choice:
    """A complete (or, for a failed greedy run, partial) arrangement."""
    cands: List[Cand]
    energy: float
    mode: str
    pair_hits: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def feasible(self) -> bool:
        return self.energy < COLLIDE

    def describe(self) -> str:
        return ", ".join(f"{c.object_id}->s{c.slot}{'+' if c.dy > 0 else '-' if c.dy < 0 else ''}"
                         f"{'' if c.yaw == 0 else f'@{np.degrees(c.yaw):.0f}'}" for c in self.cands)


class Oracle:
    """Collision / stability labels from the simulator, cached. Restores the state after every query."""

    def __init__(self, env, settle_steps: int = 300):
        self.env = env
        self.settle_steps = settle_steps
        self._pair: Dict[tuple, bool] = {}
        self.queries = 0

    def _posed(self, cands: Sequence[Cand]):
        env = self.env
        state = env.get_state()
        for c in cands:
            env.set_object_T(c.object_id, c.T)
        return state

    def _hits(self, ids, pairs_only=False) -> List[tuple]:
        out = []
        for c in self.env.get_contacts():
            if c["dist"] > -PENETRATION:
                continue
            b = (c["body1"], c["body2"])
            mine = [x for x in b if x in ids]
            if not mine:
                continue
            if pairs_only:
                if len(mine) == 2 and mine[0] != mine[1]:
                    out.append(tuple(sorted(mine)))
            elif "rack" in b or "arm" in c["kind"] or "finger" in c["kind"]:
                out.append((mine[0], "rack" if "rack" in b else "robot"))
        return out

    def unary(self, cand: Cand) -> None:
        """Mark ``cand.collide``: alone at its pose, does it penetrate the rack or not stay put?"""
        env = self.env
        self.queries += 1
        state = self._posed([cand])
        try:
            hits = self._hits({cand.object_id})
            if hits:
                cand.collide, cand.why = True, "penetrates rack"
                return
            rep = env.check_stability([cand.object_id], n_steps=self.settle_steps, pos_tol=0.012, rot_tol_deg=8.0)
            r = rep[cand.object_id]
            if not r["stable"] or "rack" not in r["supports"]:
                cand.collide, cand.why = True, f"unstable ({r['dpos'] * 1000:.0f} mm, {r['dang_deg']:.0f} deg)"
        finally:
            env.set_state(state)

    def pair(self, a: Cand, b: Cand) -> bool:
        """True when ``a`` and ``b`` overlap when both are placed."""
        if a.slot == b.slot:
            return True
        if abs(a.slot - b.slot) > 1:
            return False
        k = tuple(sorted((a.key(), b.key())))
        if k not in self._pair:
            self.queries += 1
            state = self._posed([a, b])
            try:
                self._pair[k] = bool(self._hits({a.object_id, b.object_id}, pairs_only=True))
            finally:
                self.env.set_state(state)
        return self._pair[k]


def candidates(env, object_id: str, offsets=OFFSETS, travel_weight: float = 0.3,
               oracle: Optional[Oracle] = None) -> List[Cand]:
    """Every slot x offset x yaw for one object, with E_place (and collision labels if ``oracle``)."""
    meta = env.assets[object_id].meta
    yaws = HANDLE_YAWS if meta.get("handle") else {0.0: 0.0}
    T_wr = env.T_world_rack()
    here = env.get_object_pose(object_id)[0][:2]
    out = []
    for yaw, yaw_pen in yaws.items():
        slots = env.rack_slot_poses(object_id, orientation="upright", yaw_in_rack=yaw)
        for name, T0 in slots.items():
            k = int(name.split("_")[1])
            for dy in offsets:
                T = T0.copy()
                T[:3, 3] += T_wr[:3, :3] @ np.array([0.0, dy, 0.0])
                pref = abs(dy) / 0.025 * 0.3 + yaw_pen + travel_weight * float(np.linalg.norm(T[:2, 3] - here))
                c = Cand(object_id, k, dy, yaw, T, pref)
                if oracle is not None:
                    oracle.unary(c)
                out.append(c)
    return out


def arrangement_energy(cands: Sequence[Cand], oracle: Oracle) -> Tuple[float, List[tuple]]:
    e = sum(c.energy for c in cands)
    hits = []
    for a, b in itertools.combinations(cands, 2):
        if oracle.pair(a, b):
            e += COLLIDE
            hits.append((a.object_id, b.object_id))
    return e, hits


def greedy(order: Sequence[str], table: Dict[str, List[Cand]], oracle: Oracle,
           committed: Sequence[Cand] = (), banned=frozenset()) -> Choice:
    """Each object in ``order`` takes its best candidate given everything committed before it."""
    placed = list(committed)
    for oid in order:
        best, best_e = None, np.inf
        for c in table[oid]:
            if c.key() in banned:
                continue
            e = c.energy + sum(COLLIDE for p in placed if oracle.pair(c, p))
            if e < best_e:
                best, best_e = c, e
        if best is None:
            break
        placed.append(best)
    mine = placed[len(committed):]
    e, hits = arrangement_energy(placed, oracle)
    return Choice(mine, e, "greedy", hits)


def joint(order: Sequence[str], table: Dict[str, List[Cand]], oracle: Oracle, n: int = 10,
          committed: Sequence[Cand] = (), banned=frozenset(), max_expansions: int = 20000) -> List[Choice]:
    """Best-first search over complete assignments; returns the ``n`` lowest-energy ones.

    Admissible bound: energy so far + each remaining object's cheapest candidate, so the first
    complete arrangements popped are the best ones.
    """
    tables = {o: sorted((c for c in table[o] if c.key() not in banned), key=lambda c: c.energy) for o in order}
    floor = {o: (tables[o][0].energy if tables[o] else np.inf) for o in order}
    rest = [sum(floor[o] for o in order[i:]) for i in range(len(order) + 1)]
    base_e, _ = arrangement_energy(committed, oracle) if committed else (0.0, [])
    heap = [(base_e + rest[0], 0, base_e, ())]
    tie = itertools.count(1)
    out, expansions = [], 0
    while heap and len(out) < n and expansions < max_expansions:
        bound, _, e, chosen = heapq.heappop(heap)
        depth = len(chosen)
        if depth == len(order):
            _, hits = arrangement_energy(list(committed) + list(chosen), oracle)
            out.append(Choice(list(chosen), e, "joint", hits))
            continue
        expansions += 1
        oid = order[depth]
        for c in tables[oid]:
            de = c.energy + sum(COLLIDE for p in itertools.chain(committed, chosen) if oracle.pair(c, p))
            ne = e + de
            heapq.heappush(heap, (ne + rest[depth + 1], next(tie), ne, chosen + (c,)))
    return out


def select(env, object_ids: Sequence[str], mode: str, oracle: Optional[Oracle] = None, n: int = 10,
           table: Optional[Dict[str, List[Cand]]] = None) -> Tuple[List[Choice], Dict[str, List[Cand]], Oracle]:
    oracle = oracle or Oracle(env)
    table = table or {o: candidates(env, o, oracle=oracle) for o in object_ids}
    if mode == "greedy":
        return [greedy(object_ids, table, oracle)], table, oracle
    return joint(list(object_ids), table, oracle, n=n), table, oracle


# --------------------------------------------------------------------------- execution
def run_selection(env, object_ids: Sequence[str], mode: str, grasp_source, budget=None, planner: str = "rrt",
                  table: Optional[Dict[str, List[Cand]]] = None, oracle: Optional[Oracle] = None,
                  goal_retries: int = 1) -> dict:
    """Place every object with goals chosen by ``mode`` ("greedy" | "joint") and the closed-loop coordinator.

    Objects go in ``object_ids`` order. Before each object the selection is redone given the
    objects already in the rack: greedy takes the object's own best candidate (earlier choices
    stay committed), joint takes the object's entry in the best completion of the remaining
    objects. When execution fails at a goal, that goal is banned and the object gets up to
    ``goal_retries`` other goals before it is given up. Same budget and grasp source for both.
    """
    import time

    from .fallback import Budget, Goal, Log, StuckOnGripper, place_object, seated, tilt_deg, MAX_PLACED_TILT_DEG

    budget = budget or Budget()
    oracle = oracle or Oracle(env)
    t0 = time.perf_counter()
    table = table or {o: candidates(env, o, oracle=oracle) for o in object_ids}
    select_s = time.perf_counter() - t0
    log = Log()
    placed: List[Cand] = []
    goals: Dict[str, Cand] = {}
    predicted: Dict[str, bool] = {}
    results: Dict[str, dict] = {}
    banned = set()
    remaining = list(object_ids)
    initial = None
    stuck = None
    while remaining:
        oid = remaining[0]
        ts = time.perf_counter()
        if mode == "greedy":
            ch = greedy(remaining, table, oracle, committed=placed, banned=banned)
        else:
            best = joint(remaining, table, oracle, n=1, committed=placed, banned=banned)
            ch = best[0] if best else None
        select_s += time.perf_counter() - ts
        if initial is None and ch is not None:
            initial = ch
        if ch is None or not ch.cands:
            results[oid] = {"object": oid, "ok": False, "reason": "no candidate goal left"}
            predicted.setdefault(oid, False)
            remaining.pop(0)
            continue
        c = ch.cands[0]
        # Feasibility of this object's goal given what is already in the rack.
        feasible = c.energy + sum(COLLIDE for p in placed if oracle.pair(c, p)) < COLLIDE
        predicted.setdefault(oid, feasible)
        goals[oid] = c
        meta = env.assets[oid].meta
        goal = Goal(oid, c.T, yaw_free=not meta.get("handle"), slot=f"slot_{c.slot}")
        log.add(event="goal", object=oid, ok=feasible, mode=mode, slot=c.slot, dy=c.dy,
                yaw_deg=round(float(np.degrees(c.yaw))), energy=round(ch.energy, 2))
        try:
            res = place_object(env, goal, grasp_source, budget, log, planner)
        except StuckOnGripper as e:
            stuck = str(e)
            results[oid] = {"object": oid, "ok": False, "reason": f"episode ended: {stuck} stuck on the gripper"}
            break
        results[oid] = res
        if res["ok"]:
            placed.append(c)
            remaining.pop(0)
            continue
        banned.add(c.key())
        tries = sum(1 for k in banned if k[0] == oid)
        exhausted = budget.used_exec >= budget.executions or budget.used_plans >= budget.plans
        if tries > goal_retries or exhausted or not budget.closed_loop:
            remaining.pop(0)
    final = {}
    for oid in object_ids:
        ok, supports = seated(env, oid)
        c = goals.get(oid)
        err = float(np.linalg.norm(env.get_object_pose(oid)[0][:2] - c.T[:2, 3])) if c is not None else 1.0
        tilt = tilt_deg(env, oid)
        final[oid] = {"seated": ok and tilt < MAX_PLACED_TILT_DEG, "goal_err_mm": round(err * 1000, 1),
                      "tilt_deg": round(tilt, 1), "supports": supports}
    success = all(v["seated"] and v["goal_err_mm"] < 30 for v in final.values())
    return {"success": success, "objects": results, "final": final, "log": log.rows, "stuck": stuck,
            "plans": budget.used_plans, "executions": budget.used_exec, "predicted": predicted,
            "initial": None if initial is None else dict(feasible=initial.feasible, energy=initial.energy,
                                                         plan=initial.describe()),
            "select_s": round(select_s, 2), "oracle_queries": oracle.queries,
            "seconds": round(time.perf_counter() - t0, 1)}
