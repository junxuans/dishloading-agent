"""Motion planning and the runtime coordinator (owner: Soumya).

Contract (see ``dish_arrange/contracts.py`` and README "Module interfaces"):

    plan_pick_place(env, grasp, placement) -> MotionResult

Given a ``Grasp`` (object frame) and a ``Placement`` (world frame), return a
``MotionResult`` whose ``joint_traj`` is (T, 7) arm joint positions and ``gripper_cmds``
is (T,) per-finger openings, or ``status != "success"`` with a ``reason`` and the
``phase`` that failed (approach / grasp / lift / transport / release / retreat).
Collision checking must cover the robot, the carried object, the rack, the table and
the other objects at their *current* poses: snapshot with ``env.get_state()``, plan,
and restore with ``env.set_state(state)``. ``env.forbidden_contacts(held_object=...)``
is the ground-truth check the smoke test and the evaluation use.

The coordinator (``run_episode``) owns the search budget: it asks the arrangement
module for ranked arrangements, the grasp module for grasp options, tries their
combinations (both object orders for two objects), replans against the updated scene
after each executed action, and records which module a failure is attributed to.

``dish_arrange.ik.solve_ik`` and ``env.move_to`` are available as a straight-line
fallback; ``scripts/smoke_test.py`` shows the full scripted sequence.
"""
from __future__ import annotations

from .episode import run_episode
from .pick_place import plan_pick_place
from .rrt import plan_to_config, rrt_connect

__all__ = [
    "plan_pick_place",
    "run_episode",
    "plan_to_config",
    "rrt_connect",
]
