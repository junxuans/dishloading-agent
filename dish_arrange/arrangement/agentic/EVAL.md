# Controlled Raw vs. Checker-Assisted Robot Agent Evaluation

This package implements the isolated benchmark harness used in Section III-E of the final report
(`report/report.pdf`) to evaluate whether equipping a general-purpose LLM robot agent with five
lightweight physical checkers improves reliability and planning efficiency on long-horizon
five-dish dishwasher loading.

## Isolation & Architecture

A single isolated server process (`dish_arrange.arrangement.agentic.server`) owns the MuJoCo
simulator (`DishArrangeEnv`), seeded resets, ranked grasp hypotheses, and 7-DoF RRT-Connect
motion planner. The evaluated agent runs inside a fresh sandboxed workspace with **zero access
to repository source code or simulator internals**, communicating with the robot solely through:

- MCP stdio tools (`bridge.py` -> Unix domain socket -> `server.py`), and
- a thin Python client (`code/robot.py`) for batching checker queries locally.

Every tool call is logged with wall-clock timestamps to `service/calls.jsonl`, and `service/state.json`
tracks episode counts and the first 5/5 judge acceptance so the harness stops immediately on success
or at the model-call budget (`--cap 60`).

## Matched Arms

Both arms share the exact same model, prompt template (`templates/TASK.md`), scenes, ranked
grasps, motion planner (`DISH_PLANNER_FIX=1`), and MuJoCo judge:

| Arm (`--arm`) | Tools Exposed |
| --- | --- |
| `raw` (alias `naive`) | `observe`, `grasp_candidates`, `pick_place`, `settle`, `judge`, `reset`, `done` |
| `assisted` (alias `analytic`) | Same base tools + 5 lightweight checkers: `within`, `cfree`, `hand_clearance`, `reach`, `orientation` |

Every checker follows one calibrated convention: it returns a score `logit` where
`sigmoid(logit) = P(violated)` — negative means satisfied, zero is on the boundary, positive
means violated.

| Checker | Implementation | Question Answered |
| --- | --- | --- |
| `within` | Analytic wire-height-aware box check (`scoring.py`) | Does the dish fit inside the rack cell wires (allowing mug handles to overhang the open front)? |
| `cfree` | Analytic envelope-SDF clearance, 1.5 cm margin (`scoring.py`, `geometry.py`) | Do two dishes stay safely apart (including enclosed cavities)? |
| `hand_clearance` | Analytic open-hand proxy points (`geometry.py`) | Does the open FR3 hand clear rack wires and live dishes at release? |
| `reach` | Exact multi-seed collision-aware release IK (`planner_fixes.py`) or optional MLP (`--reach-mode mlp`) | Is collision-free release IK feasible with hand-body clearance? |
| `orientation` | Analytic band + upward-approach guard + 3-layer MLP settle predictor (`orientation.py`, `checkpoints/rest.pt`) | Is the planned tilt valid and will the dish settle stably inside its acceptance band? |

## Running Sessions

```bash
# Standard five-dish suite (seeds 0-4)
python scripts/agentic_session.py --arm raw      --seed 0 --agent agy --cap 60
python scripts/agentic_session.py --arm assisted --seed 0 --agent agy --cap 60

# Unseen-shape generalization suite (10 unseen ShapeNet mugs + varied bowls/plates)
python scripts/agentic_session.py --arm raw      --seed 0 --agent agy --cap 60 --varied-shapes
python scripts/agentic_session.py --arm assisted --seed 0 --agent agy --cap 60 --varied-shapes

# Aggregate summary table
python scripts/agentic_aggregate.py --dir out/agentic
```
