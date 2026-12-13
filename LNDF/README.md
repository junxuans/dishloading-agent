# LNDF: install and reproduce Kirill's grasp pipeline

Run commands from the **dish-arrange repository root** unless a block says otherwise.
This runs frozen pretrained LNDF weights conditioned on grasp demonstrations; it
optimizes a TCP pose for each target. It does not train or save new network weights.
All 23 original human recordings are in `LNDF/demonstrations/`, used by default.
Generated bowl references are recreated below.

## 1. Get this branch and install the simulator

Prerequisites: Git, curl, a native Python >=3.10 for simulation, and **Python 3.10**
for LNDF. CPU inference works without an NVIDIA GPU. Commands target macOS and Linux;
on Windows use a Linux/WSL2 environment. Apple Silicon is the locally exercised
platform; Linux installation commands below have not been run in a fresh environment here.

On a new Apple Silicon Mac, install Homebrew first if needed, then:

```bash
xcode-select --install
brew install python@3.10 wget
```

`xcode-select` opens an installer; finish it before compiling `torch-scatter`.
Skip it when the command-line tools are already installed. On Ubuntu/Debian,
install `git curl wget build-essential python3-dev python3-venv`; provide Python
3.10 from your system or a conda environment if your distribution has another version.

For a fresh checkout (the branch must have been pushed by Kirill first):

```bash
git clone --branch kirill/normalize-manual-demos https://github.com/junxuans/dish-arrange.git
cd dish-arrange
```

For an existing checkout, switch/pull that branch only after preserving your local
work. After merge, use the commit containing this guide on `main` instead.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e . pillow
.venv/bin/python scripts/smoke_test.py
```

The smoke test should print `SMOKE TEST DONE`; it is an integration execution check,
not an assertion that every physical placement succeeded. On the lab cluster the
simulation environment (Python >= 3.10 with MuJoCo); the launchers
still expect `.venv/bin/python` unless `run_grasp.py --sim-python` is supplied.
The shared worker uses the fixed paths below, so the local
`.venv` layout is the least ambiguous setup.

Download the NDF mug meshes without changing the tracked robot meshes. This portable
Python extraction avoids GNU-tar-only flags in the shared asset-fetch script:

```bash
mkdir -p third_party/ndf_objects
curl -fL --retry 3 'https://www.dropbox.com/s/831szjnb8l7gbdh/ndf_obj_assets.tar.gz?dl=1' -o /tmp/dish-arrange-ndf-objects.tar.gz
.venv/bin/python - <<'PY'
from pathlib import Path
import shutil
import tarfile

prefix = 'objects/mug_centered_obj_normalized/'
destination = Path('third_party/ndf_objects/mug_centered_obj_normalized').resolve()
with tarfile.open('/tmp/dish-arrange-ndf-objects.tar.gz', 'r:gz') as archive:
    count = 0
    for member in archive:
        if not member.name.startswith(prefix) or not member.isfile():
            continue
        target = (destination / member.name[len(prefix):]).resolve()
        if destination not in target.parents:
            raise ValueError(f'Unsafe archive member: {member.name}')
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.extractfile(member) as source, target.open('wb') as output:
            shutil.copyfileobj(source, output)
        count += 1
    if not count:
        raise RuntimeError('Mug asset directory not found in downloaded archive')
print(f'Extracted {count} mug files to {destination}')
PY
```

## 2. Install the separate LNDF Python 3.10 environment

Do not install old PyTorch into the main simulation environment. The launchers
exchange NPZ/JSON files with the LNDF subprocess, so the two Python versions can differ.

```bash
python3.10 -c 'import platform, sys; print(sys.version); print(platform.machine())'
python3.10 -m venv LNDF/.venv
LNDF/.venv/bin/python -m pip install --upgrade pip 'setuptools<70' wheel ninja
LNDF/.venv/bin/python -m pip install -r LNDF/requirements-mac.txt
```

Despite its filename, `requirements-mac.txt` is the project's pinned CPU baseline:
Python 3.10, NumPy 1.26.4, PyTorch 2.2.2, SciPy 1.11.4. Keep NumPy below 2 for this
PyTorch build. On Apple Silicon the architecture above should say `arm64`.

**Apple Silicon: compile scatter after installing torch:**

```bash
MAX_JOBS=2 LNDF/.venv/bin/python -m pip install --no-build-isolation --no-binary=torch-scatter --no-deps torch-scatter==2.1.2
```

**Linux x86_64 (or Intel macOS): use the matching CPU wheel instead:**

```bash
LNDF/.venv/bin/python -m pip install --no-index --only-binary=:all: --no-deps 'torch-scatter==2.1.2' -f 'https://data.pyg.org/whl/torch-2.2.0+cpu.html'
```

The upstream [scatter instructions](https://github.com/rusty1s/pytorch_scatter)
require matching the torch version and CPU/CUDA build. The
[PyTorch 2.2 CPU index](https://data.pyg.org/whl/torch-2.2.0+cpu.html) includes
CPython 3.10 Linux x86_64 and Intel macOS wheels; it has no Apple Silicon wheel.
For Linux ARM64, use the source-build command with a working C++ toolchain.
This project's worker explicitly runs on CPU even on a CUDA machine.

Clone the **exact** upstream source revision, then apply the checked-in import patch.
On an existing LNDF installation, first inspect any edits inside `LNDF/lndf_robot`;
do not discard local changes to reset it.

```bash
git clone https://github.com/elchun/lndf_robot.git LNDF/lndf_robot
git -C LNDF/lndf_robot checkout 5418659b02839cee00d7a7703dfda8ba93b232f8
LNDF/.venv/bin/python LNDF/patch_mac.py
mkdir -p LNDF/weights
curl -fL --retry 3 'https://www.dropbox.com/s/mtni5sh01dxxjs7/lndf_weights.pth?dl=1' -o LNDF/weights/lndf_weights.pth
LNDF/.venv/bin/python - <<'PY'
import hashlib
from pathlib import Path
p = Path('LNDF/weights/lndf_weights.pth')
actual = hashlib.sha256(p.read_bytes()).hexdigest()
expected = '739f5a88d6fd3ec5560f9a100c3c246a008f0a05bcdc62cb408d8fff681e873f'
assert actual == expected, f'Weight checksum mismatch: {actual}'
print('Pretrained weight checksum OK')
PY
```

The minimal inference route imports source directly; no upstream editable install,
recursive submodules, PyBullet/airobot, ROS, or IKFast build is needed. The patch
removes unused simulator imports and substitutes SciPy's KD-tree. It does not port
the upstream training/evaluation framework. Downloads, clones and environments
remain local and ignored by Git. No per-shell `source lndf_env.sh` is needed for
these project launchers, which set their source path themselves.

## 3. Verify imports, scatter gradients and the actual checkpoint

```bash
LNDF/.venv/bin/python - <<'PY'
import os
import sys
from pathlib import Path
import torch
from torch_scatter import scatter_mean, scatter_max

source = Path('LNDF/lndf_robot/src').resolve()
sys.path.insert(0, str(source))
os.environ['LNDF_SOURCE_DIR'] = str(source / 'ndf_robot')
from ndf_robot.model.conv_occupancy_net.conv_occupancy_net import ConvolutionalOccupancyNetwork
from ndf_robot.opt.optimizer_lite import OccNetOptimizer

x = torch.tensor([1., 3., 2.], requires_grad=True)
index = torch.tensor([0, 0, 1])
y = scatter_mean(x, index)
y.sum().backward()
assert torch.isfinite(x.grad).all()
print('Torch', torch.__version__, 'scatter means', y.detach().tolist())
print('Scatter maxima', scatter_max(x.detach(), index)[0].tolist())
model = ConvolutionalOccupancyNetwork(latent_dim=128, return_features=True, sigmoid=False, acts='last')
model.load_state_dict(torch.load('LNDF/weights/lndf_weights.pth', map_location='cpu', weights_only=True))
model.eval().requires_grad_(False)
print('CPU imports, scatter gradients and pretrained checkpoint OK')
PY
.venv/bin/python -m unittest dish_arrange.grasp.test_convert_demos dish_arrange.grasp.test_lndf_scaling
LNDF/.venv/bin/python -m unittest discover -s LNDF -p 'test_*.py'
```

## 4. Run LNDF

One-iteration check (execution only):

```bash
.venv/bin/python LNDF/run_grasp.py --mug-id 1bc5 --iterations 1 --starts 2 --queries 32 --no-demo-initialization --no-view --output LNDF/outputs/install_check
```

Predict with a larger budget, then inspect with the full robot:

```bash
.venv/bin/python LNDF/run_grasp.py --mug-id 1bc5 --scene-seed 24 --iterations 200 --starts 10 --queries 1000 --demo-initialization --no-view --output LNDF/outputs/example
.venv/bin/python LNDF/run_grasp.py --view-only --output LNDF/outputs/example
```

Use a full ShapeNet ID or a unique prefix. Change `--scene-seed` for object placement,
`--seed` for optimization starts. All 23 human demos are loaded from
`LNDF/demonstrations/`; override with `--demos PATH`.
`--demo-initialization` starts some candidates from recorded object-relative grasps;
`--no-demo-initialization` uses random starts only. Standalone default: false;
shared API default: true. Keep normalization enabled: it scales objects, TCPs and
query offsets consistently, then restores predictions in physical meters.

Viewer: C close, O open, E/Q lift/lower, Space pause, R reset, T query points.
IK success alone does not establish a successful physical grasp.

## 5. Generate bowl demos locally

```bash
.venv/bin/python scripts/lndf_utensils.py demos --category bowl --format physical --per-design 3
.venv/bin/python LNDF/visualize.py outputs/lndf_utensils/physical_demos/bowl/grasp_demo_bowl_rice_0.npz
```

The automatic collector keeps lift-tested training examples under
`outputs/lndf_utensils/physical_demos/bowl/`. Do not commit these generated NPZs.
Use `--format physical` for the manual worker; normalized references serve the
older utensil adapter. Replay also accepts original human mug-demo paths.

## 6. Shared task execution with simulator or camera observations

```bash
.venv/bin/python scripts/demo_facing_down.py --mug-id 162201dfe14b73f0281365259d1cf342 --grasp-mode simulator --seed0 0 --seeds 1 --budget 24 --record outputs/mug_episode.npz --json outputs/mug_episode.json
.venv/bin/mjpython scripts/replay.py outputs/mug_episode.npz --live --speed 4
```

Use `mjpython` for passive episode replay on macOS; Linux uses `.venv/bin/python`.
The mug may be placed upright. To change mugs/seeds, record a new episode.

The shared API's settings are in `dish_arrange/grasp/__init__.py`: `GRASP_MODE`
(`simulator`, `camera`, `scripted`), iteration/start/query budgets and demo
initialization. `propose_grasps(env, object_id, n=5, mode="camera")` uses the
observed class to choose mug or bowl references. An explicit `category` checks
that the observation matches the request. Simulator mode infers the category
from the asset. Scores are negative descriptor loss after pickup IK and contact checks.

```bash
.venv/bin/python scripts/demo_facing_down.py --mug-id 1a97 --grasp-mode camera --seed0 10 --seeds 1 --budget 24
```

Camera capture needs rendering even with `--no-view`. On a GPU Linux node use
`MUJOCO_GL=egl`; the team's CPU alternative is `scripts/render_cpu.sh <command>`
after installing conda-forge `mesalib`. macOS uses its native display backend.

To check recognition alone, run `.venv/bin/python experiments/kirill/recognize.py --seeds 5`.
It prints each depth cluster's predicted class and measurements, then the expected
scene labels. Add `--lift --target bowl_0` to physically test the selected grasp.
For a live recognition-driven pickup on macOS, run from the repository root.

```bash
.venv/bin/mjpython experiments/kirill/recognize.py --mug-id 1a97f3c8 --bowl-design bowl_conical_test --seed 6 --lift --target bowl_0 --live --speed 1
```

The experiment defaults to `--mode simulator_recognition`, which recognizes the
category from cameras and supplies simulator cloud and pose to LNDF. Use
`propose_grasps(env, object_id, mode="simulator_recognition")` for the same path
in shared callers. Explicit `--mode camera` also estimates geometry from cameras.
Use `--mode simulator` to supply
exact simulator object clouds, poses, and asset categories for the pickup.
Camera mode prints the detected class and selected demonstration directory.
Close the viewer when finished. Use `--target mug_0` to test the mug, or omit
`--target` to select the highest-scoring candidate across objects.
Use `--record outputs/recognition/pickup.npz` to save the trajectory and
`.venv/bin/mjpython scripts/replay.py outputs/recognition/pickup.npz --live --speed 1`
to replay it. These tests execute a pickup and lift. Outcome depends on grasp
quality and motion planning.

The shared camera path assumes separated upright dishes, calibrated room cameras,
an empty-room depth reference, and a known table height. After classification the
simulator associates each measured center with a planner object ID.

## Troubleshooting

- Missing torch: use the two interpreter paths above. Do not install the old torch
  stack into the main simulator environment.
- Scatter build failure: verify Python 3.10, native architecture, Xcode/C++ tools,
  and install torch before compiling scatter.
- Missing environment/checkpoint: use the exact paths above; virtual environments
  cannot be copied between devices.
- Out-of-grid errors: keep normalization enabled and use original physical demos,
  not converted snapshots from `outputs/lndf_utensils/demos/mug_manual`.
- Invalid grasp: inspect diagnostics, try more starts/another seed, and test the
  physical lift. No held-out success rate is established.
