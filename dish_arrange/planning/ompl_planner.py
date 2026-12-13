"""OMPL RRT-Connect as an optional joint-space planner.

Same job as ``plan_to_config``: a 7-DoF path whose collision test is
``env.forbidden_contacts``. OMPL owns the search. MuJoCo still owns the scene.
Install with ``uv pip install ompl`` (wheels, no ROS). The caller's sim state
is restored.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..contracts import MotionResult
from .rrt import DIST_TOL, densify_path, joint_limits


def checker_type():
    """Subclass OMPL's checker after the package is imported."""
    cached = getattr(checker_type, "cls", None)
    if cached is not None:
        return cached
    from ompl import base as ob

    class ArmChecker(ob.StateValidityChecker):
        def __init__(self, si, env, held_object, T_obj_tcp):
            super().__init__(si)
            self.env = env
            self.held_object = held_object
            self.T_obj_tcp = T_obj_tcp
            self.checks = 0

        def isValid(self, state):
            self.checks += 1
            q = np.array([float(state[i]) for i in range(7)], dtype=np.float64)
            self.env.set_arm_q(q)
            if self.held_object is not None:
                self.env.set_object_T(
                    self.held_object, self.env.T_world_tcp() @ np.linalg.inv(self.T_obj_tcp))
            return not any(c["dist"] <= DIST_TOL for c in self.env.forbidden_contacts(self.held_object))

    checker_type.cls = ArmChecker
    return ArmChecker


def plan_with_ompl(env, q_goal, q_start=None, *, held_object: Optional[str] = None,
                   T_obj_tcp: Optional[np.ndarray] = None, gripper: float = 0.0,
                   step: float = 0.2, check_step: float = 0.05, solve_s: float = 5.0,
                   seed: int = 0) -> MotionResult:
    """Collision-free joint path from OMPL's RRT-Connect. Restores ``env``."""
    try:
        from ompl import base as ob
        from ompl import geometric as og
        from ompl import util as ou
    except ImportError:
        return MotionResult(status="unreachable", phase="transport",
                            reason="ompl is not installed (uv pip install ompl)")

    ArmChecker = checker_type()

    state = env.get_state()
    try:
        ou.setLogLevel(ou.LOG_ERROR)
        # OMPL rejects seed 0 and ignores a seed once sampling has started.
        if not getattr(plan_with_ompl, "seeded", False):
            ou.RNG.setSeed(int(seed) + 1)
            plan_with_ompl.seeded = True
        env.set_gripper(gripper)
        q_start = env.arm_q if q_start is None else np.asarray(q_start, dtype=np.float64)
        q_goal = np.asarray(q_goal, dtype=np.float64)
        lo, hi = joint_limits(env.model)

        space = ob.RealVectorStateSpace(7)
        bounds = ob.RealVectorBounds(7)
        for i in range(7):
            bounds.setLow(i, float(lo[i]))
            bounds.setHigh(i, float(hi[i]))
        space.setBounds(bounds)

        si = ob.SpaceInformation(space)
        checker = ArmChecker(si, env, held_object, T_obj_tcp)
        si.setStateValidityChecker(checker)
        extent = float(space.getMaximumExtent())
        si.setStateValidityCheckingResolution(check_step / max(extent, 1e-6))
        si.setup()

        def blocked(q):
            env.set_arm_q(q)
            if held_object is not None:
                env.set_object_T(held_object, env.T_world_tcp() @ np.linalg.inv(T_obj_tcp))
            return any(c["dist"] <= DIST_TOL for c in env.forbidden_contacts(held_object))

        if blocked(q_start):
            return MotionResult(status="collision", reason="start configuration is in collision",
                                phase="transport")
        if blocked(q_goal):
            return MotionResult(status="collision", reason="goal configuration is in collision",
                                phase="transport")

        start = space.allocState()
        goal = space.allocState()
        for i in range(7):
            start[i] = float(q_start[i])
            goal[i] = float(q_goal[i])

        setup = og.SimpleSetup(si)
        setup.setStartAndGoalStates(start, goal)
        planner = og.RRTConnect(si)
        planner.setRange(float(step))
        setup.setPlanner(planner)
        solved = setup.solve(float(solve_s))
        if not solved or "Exact" not in str(solved):
            return MotionResult(
                status="unreachable",
                reason=f"ompl RRTConnect: {solved}",
                phase="transport",
                extra={"checks": checker.checks},
            )
        setup.simplifySolution(0.5)
        path = setup.getSolutionPath()
        raw = [np.array([float(path.getState(i)[j]) for j in range(7)]) for i in range(path.getStateCount())]
        dense = densify_path(raw, check_step)
        return MotionResult(
            status="success",
            joint_traj=dense,
            gripper_cmds=np.full(len(dense), gripper, dtype=np.float64),
            phase="transport",
            extra={"checks": checker.checks, "waypoints": len(raw), "samples": int(len(dense)),
                   "planner": "ompl-rrtconnect"},
        )
    finally:
        env.set_state(state)
