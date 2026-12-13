# Assisting Long-Horizon Robot Agents with Small Manipulation Components

**MIT 6.4212 Robotic Manipulation — Final Project**  
Kirill Kim · Junxuan Shen · Debojoti Das Soumya

[![Final Report](https://img.shields.io/badge/Report-PDF-b31b1b.svg)](report/report.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![System Overview](docs/figures/overview_clean.png)

## Overview

General-purpose robot agents powered by large language models can sequence long-horizon manipulation tasks and recover from execution failures, yet raw agents struggle in tight 3D geometries: they guess colliding poses, select grasps that leave the arm unreachable at release, or place dishes that tip over as soon as the fingers open.

We study **robotic dishwasher loading** in MuJoCo with a 7-DoF Franka FR3 arm — grasping unfamiliar mugs, bowls, and plates from a table and packing them stably into a crowded four-cell wire dishwasher rack. Rather than replacing the agent with a rigid open-loop script, we build **small, modular manipulation components** behind frozen $\mathrm{SE}(3)$ contracts:

1. **Category-Level Recognition & Grasp Transfer** (`dish_arrange/grasp/`, `LNDF/`): geometric RGB-D mug/bowl classification, size-normalized Local Neural Descriptor Fields (LNDF) conditioned on human handle and rim-pinch demonstrations, and observation-based cloud refinement for noisy depth views.
2. **Collision-Aware 7-DoF Motion Planning** (`dish_arrange/planning/`, `dish_arrange/arrangement/planner_fixes.py`): damped least-squares IK with null-space home pull and release re-seeding, carried-object RRT-Connect, multi-direction release descent ladder, and a closed-loop execution coordinator.
3. **Five Lightweight Physical Checkers** (`dish_arrange/arrangement/`): zero-motion tools that let the robot agent verify candidate placements in milliseconds before moving — wire-height-aware cell containment (`within`), envelope-SDF pairwise clearance (`cfree`), open-hand clearance (`hand_clearance`), collision-aware release reachability (`reach`), and orientation + learned 3-layer MLP post-release settle prediction (`orientation`).

Full technical details and experimental protocols are in [report/report.pdf](report/report.pdf).

---

## Key Results

![Benchmark Results](docs/figures/results_bars.png)

### Five-Dish Benchmark (10 Seeds: 5 Standard + 5 Unseen Shapes)

| Suite | Method | 5/5 Success | Median Model Calls | Median Pick-Place Attempts | Planning Hit Rate | Median Tokens |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| Standard (5 seeds) | cuTAMP + RRT-Connect (open-loop) | 0/5 (0%) | — | — | — | — |
| Standard (5 seeds) | cuTAMP + cuRobo (open-loop, H200) | 0/5 (0%) | — | — | — | — |
| Standard (5 seeds) | Raw Robot Agent | 2/5 (40%) | >60 | 47.0 | 36% (81/225) | 5.93M |
| Standard (5 seeds) | **Assisted Agent (5 Checkers)** | **4/5 (80%)** | **52.0** | **20.0** | **55% (61/110)** | **4.59M** |
| Unseen Shapes (5 seeds) | Raw Robot Agent | 2/5 (40%) | >60 | 41.0 | 41% (82/202) | 5.22M |
| Unseen Shapes (5 seeds) | **Assisted Agent (5 Checkers)** | **3/5 (60%)** | **52.0** | **14.0** | **61% (60/98)** | **5.12M** |
| **Combined (10 seeds)** | Raw Robot Agent | 4/10 (40%) | >60 | 41.0 | 38% (163/427) | 5.57M |
| **Combined (10 seeds)** | **Assisted Agent (5 Checkers)** | **7/10 (70%)** | **52.0** | **18.5 (−55%)** | **58% (121/208)** | **4.94M (−11%)** |

### Module Benchmarks

- **Grasp Stress Test (222 paired trials, 7 stress conditions):** Size-normalized LNDF + observation-based refinement achieves **82% (182/222)** first-grasp lift success vs. **76% (168/222)** plain LNDF and **59% (132/222)** classical rim heuristic (`56:6` discordant pairs, Holm-corrected McNemar $p < 0.001$; **31/33 vs. 1/33** at 6 mm depth noise).
- **30 Held-Out Three-Dish RGB-D Scenes:** Closed-loop execution places **85/90 (94.4%)** unseen dishes vs. **78/90 (86.7%)** open-loop.
- **Lightweight Learned Physical Checkers:** Post-release settle predictor (`checkpoints/rest.pt`) reaches **2.4° MAE** on final tilt and **0.987 AUC** on fall/instability detection; collision-aware reachability MLP v2 (`checkpoints/reach_coll.pt`) reaches **0.9822 AUC / 92.8% accuracy**.

<p align="center">
  <img src="docs/figures/generalization_3scenes_slide.png" alt="Unseen Shapes Generalization" width="90%" />
</p>

---

## Repository Layout

```text
dishloading-agent/
├── dish_arrange/
│   ├── contracts.py            # Frozen SE(3) frames, units, and shared dataclasses
│   ├── env.py, scene.py, rack.py, assets.py, ik.py, utensils.py
│   ├── assets/fr3/             # Franka FR3 + parallel-jaw hand meshes & XML
│   ├── grasp/                  # Geometric RGB-D recognition, size-normalized LNDF,
│   │                           # cloud refinement, rim heuristic, scripted baselines
│   ├── planning/               # 7-DoF RRT-Connect, pick-and-place primitive,
│   │                           # closed-loop fallback coordinator, hard-scene metrics
│   └── arrangement/            # Orientation policy, envelope-SDF & hand-clearance scorers,
│       ├── scoring.py          # Analytic wire-aware within + envelope-SDF cfree checkers
│       ├── geometry.py         # Point-cloud envelope SDFs & open-hand proxy model
│       ├── orientation.py      # Leaning contact geometry + settle-risk scoring
│       ├── rest_model.py       # 3-layer MLP post-release settle predictor (+ rest_data.py)
│       ├── reach.py            # 3-layer MLP collision-aware reachability classifier
│       ├── planner_fixes.py    # Release IK re-seeding, multi-direction descent ladder
│       ├── agentic/            # Isolated MCP robot service & raw vs. assisted harness
│       └── baselines/cutamp/   # Open-loop cuTAMP + cuRobo / RRT-Connect baseline port
├── LNDF/                       # Manual grasp demo collection, visualization, & LNDF runner
├── checkpoints/                # Pretrained rest.pt (140 KB) & reach_coll.pt (1.1 MB)
├── scripts/                    # Smoke test, grasp/planning/TAMP/agentic evaluation scripts
├── report/                     # Final IEEE report (report.pdf, LaTeX source, figures)
└── docs/figures/               # Course presentation summary figures (PNG)
```

---

## Installation

Python $\ge 3.10$ is required. The Franka FR3 meshes are included in the repository so the headless smoke test runs immediately after installation.

```bash
git clone https://github.com/junxuans/dishloading-agent.git && cd dishloading-agent
pip install -e .
pip install torch          # required for placement checkers, settle/reach MLPs, and LNDF tests

# Verify installation (headless procedural cup pick-and-place, ~10 s)
python scripts/smoke_test.py

# Run unit tests
PYTHONPATH=.:LNDF python -m unittest \
    dish_arrange/grasp/test_convert_demos.py \
    dish_arrange/grasp/test_lndf_scaling.py \
    dish_arrange/grasp/test_recognition.py \
    LNDF/test_manual_predict.py
```

### Optional External Assets & Runtimes

- **ShapeNet NDF Mugs** (required for five-dish benchmark & NDF mug evaluations):
  ```bash
  bash scripts/fetch_assets.sh
  python scripts/smoke_test.py --ndf
  ```
- **Pretrained LNDF Runtime** (for running neural grasp inference & grasp stress tests): see [LNDF/README.md](LNDF/README.md).
- **Rendering:** On a GPU node, set `MUJOCO_GL=egl`. On CPU-only Linux machines with Mesa installed, prefix commands with `scripts/render_cpu.sh`.

---

## Reproducing Experiments

### 1. Object Recognition & Category-Level Grasping (LNDF)

```bash
# RGB-D geometric mug/bowl recognition
python experiments/kirill/recognize.py --seeds 5

# Size-normalized LNDF rim-pinch demos, unseen-design lift test, & 3-dish episodes
python scripts/lndf_utensils.py demos
python scripts/lndf_utensils.py lift
python scripts/lndf_utensils.py episodes --seeds 5

# 30-scene held-out RGB-D evaluation (closed-loop vs. open-loop)
python scripts/eval_utensils.py run --grasp lndf --loop closed --obs depth --scenes 30
python scripts/eval_utensils.py report

# Paired grasp stress test (222 trials: heuristic vs. LNDF vs. LNDF + refinement)
python scripts/grasp_stress.py run
python scripts/grasp_stress.py report
```

### 2. Cup Inversion & Hard-Rack Motion Planning

```bash
# Cup inversion study (two tall cups inverted + upright bowl)
python scripts/demo_facing_down.py --seeds 8 --record out/ep.npz
python scripts/replay.py out/ep.npz --live

# Hard rack scenes (greedy vs. joint selectors)
python scripts/hard_scenes.py run --mode joint --scenes 30
python scripts/hard_scenes.py report
```

### 3. Lightweight Learned Physical Checkers

Pretrained checkpoints are included in [`checkpoints/`](checkpoints/README.md). To retrain from scratch:

```bash
# Post-release settle predictor (2,456 MuJoCo rollouts -> checkpoints/rest.pt)
python -m dish_arrange.arrangement.rest_data --out out/rest/data.npz --workers 16
python -m dish_arrange.arrangement.rest_model --data out/rest/data.npz --out checkpoints/rest.pt

# Collision-aware reachability classifier v2 (100k poses -> checkpoints/reach_coll.pt)
python scripts/gen_reach_labels.py --n 100000 --procs 8 --collisions --out out/reach/labels_coll.npz
python scripts/train_reach.py --labels out/reach/labels_coll.npz --out checkpoints/reach_coll.pt
```

### 4. Open-Loop TAMP Baseline (cuTAMP)

Requires a separate GPU environment with `cutamp` and `cuRobo` for the `plan` stage:

```bash
python scripts/baseline_cutamp.py export  --setting full --seeds 0-4
python scripts/baseline_cutamp.py plan    --setting full --seeds 0-4 --particles 1024 --max-dur 120
python scripts/baseline_cutamp.py execute --setting full --seeds 0-4
python scripts/baseline_cutamp.py report
```

### 5. Controlled Raw vs. Checker-Assisted Robot Agent Benchmark

See [dish_arrange/arrangement/agentic/EVAL.md](dish_arrange/arrangement/agentic/EVAL.md) for the full isolation protocol:

```bash
# Standard five-dish suite (seeds 0-4)
python scripts/agentic_session.py --arm raw      --seed 0 --agent agy --cap 60
python scripts/agentic_session.py --arm assisted --seed 0 --agent agy --cap 60

# Unseen-shape generalization suite
python scripts/agentic_session.py --arm raw      --seed 0 --agent agy --cap 60 --varied-shapes
python scripts/agentic_session.py --arm assisted --seed 0 --agent agy --cap 60 --varied-shapes

# Aggregate summary table & deterministically replay a recorded episode
python scripts/agentic_aggregate.py --dir out/agentic
python scripts/record_agentic_episode.py /path/to/session_dir --out out/demo_5of5.npz
```

---

## Authors & Acknowledgments

- **Kirill Kim** — RGB-D geometric object recognition, manual grasp demonstration tooling, and LNDF grasp integration.
- **Debojoti Das Soumya** — 7-DoF RRT-Connect motion planning, closed-loop execution coordinator, 24-design utensil catalog, LNDF cloud refinement, and grasp stress evaluation.
- **Junxuan Shen** — Shared MuJoCo simulation environment and frozen $\mathrm{SE}(3)$ contracts, five lightweight physical checkers, settle/reach MLP predictors, release-motion fixes, cuTAMP baseline integration, and isolated agentic benchmark.

We build upon the open-source [MuJoCo Menagerie Franka FR3](https://github.com/google-deepmind/mujoco_menagerie), [Local Neural Descriptor Fields (LNDF)](https://arxiv.org/abs/2302.03573), and [cuTAMP](https://arxiv.org/abs/2503.11602) / [cuRobo](https://curobo.org/).
