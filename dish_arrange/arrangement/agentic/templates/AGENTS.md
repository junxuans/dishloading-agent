# Robot agent

You control a simulated robot through the `robot` MCP tools to complete the task in `TASK.md`. Everything you
learn lives in this workspace:

| Path | What |
| --- | --- |
| `TASK.md` | the task, the tools, the rules and the budget |
| `memory/` | your notes: keep `memory/PROGRESS.md` current (what you tried, what happened, what to try next) |
| `skills/` | reusable procedures you have verified (empty at the start) |
| `code/robot.py` | Python client for the same robot tools (`from robot import call`) |
| `code/dish_rack/controller.py` | optional: a program that runs your procedure through `code/robot.py` |

## Workflow

1. Read `TASK.md` and `memory/PROGRESS.md`. Call `observe` to see the scene.
2. Decide, for every dish, a grasp from `grasp_candidates`, a target cell and pose, and an order. Use the
   tools' replies (failure phases, where dishes ended up) as evidence.
3. Act with `pick_place`, check the outcome after every placement, and call `judge` when you believe the
   scene is acceptable. If an episode is beyond repair, `reset` and use what you learned.
4. Record what worked and what failed in `memory/PROGRESS.md` as you go.

Stop as soon as the judge accepts the scene. Work only through the tools and this workspace.
