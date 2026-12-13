# Task: load the dish rack

A simulated Franka arm stands at the world origin (z up, table top at z = 0). On the table in front of it are
{n_objects} dishes ({object_list}) and a half-size dishwasher rack with {n_cells} cells (cells 0-{last_cell}
along the rack's y axis, separated by rows of 8 cm tines; a 5 cm rim on three sides; the side toward the robot is
open). Put every dish into the rack so that the judge accepts the scene:

| kind | accepted orientation (tilt = angle of the dish's axis from world up) |
| --- | --- |
| mug (`ndf_mug`) | opening down, tilt >= 140 deg (upside down) |
| bowl | opening down, tilt 95-135 deg (leaning) |
| plate | tilt 60-120 deg (standing roughly vertical), any opening |

and every dish is **placed** (resting on the rack, not on a finger or the table) and **stable** (stays put over
1 s of simulation). Dishes may share a cell. The robot moves only through the `robot` tools below; every
`pick_place` really moves the simulated robot, and physics decides where the dish ends up.

## Tools (MCP server `robot`)

Robot and scene, the same in every session:

- `observe(point_cloud?)`: objects (id, kind, pose, size, facing, supports, rack cell), rack geometry and
  the four cell boxes, arm state, episode counters.
- `grasp_candidates(object)`: the robot's grasp hypotheses for that dish (fixed for this scene, best first),
  with whether the pickup is reachable from where the dish is now and what the arm would touch.
- `pick_place(object, grasp, target)`: plan and execute one pick-and-place with the robot's motion planner.
  `target` is `{{cell, x, y, tilt}}` (offsets in metres of the dish origin from the cell centre along rack x /
  rack y, tilt in degrees for bowls and plates; omitted fields take the robot's default policy pose), or a
  4x4 world pose `{{T}}`. Every dish kind has a fixed placement mode (`observe`: `policy_mode`): mugs go in
  upside down; bowls lean back on the far rim bar (`lean_y`, tilt about rack y); plates lean against a tine
  row (`lean`, tilt about rack x). A failed plan moves nothing and says which phase failed.
- `settle(steps?)`: let physics run.
- `judge()`: score the scene (per dish: placed, stable, supports, facing, accepted). An accepted scene ends
  the task.
- `reset()`: restore the initial scene and start a new episode. `done()`: judge and end the episode.
{extra_tools}
The same tools are reachable from Python: `code/robot.py` (`from robot import call; call("observe")`); those
calls count as robot tool calls exactly like MCP calls.

## Rules and budget

- Episodes: the session starts in episode 0 on the initial scene. An episode ends when the judge accepts it,
  when you call `done`, or when you call `reset`. The task is complete at the first accepted judge; stop then.
- Your budget is measured in **model turns** (each of your responses counts one). The session is stopped after
  {cap} turns. Use as few as you can. Robot calls also take simulated and wall-clock time
  (`pick_place` 0.5-5 minutes).
- You have no access to the simulator, its source code or the internet; only to this workspace and the tools.
