#!/usr/bin/env bash
# Run a command with MuJoCo rendering through Mesa's software EGL (llvmpipe), so renders
# work on nodes without a GPU. Needs `mesalib` from conda-forge in the active env
# (micromamba install -p "$CONDA_PREFIX" -c conda-forge mesalib). About 1.4 s per 640x480
# frame on a login node; use --render-size 240x320 --every 5 for a whole episode.
#   scripts/render_cpu.sh python scripts/demo_facing_down.py --video out/demo.mp4
set -euo pipefail
export MUJOCO_GL=egl
export EGL_PLATFORM=surfaceless
export LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES="${CONDA_PREFIX:?activate the conda env first}/share/glvnd/egl_vendor.d/50_mesa.json"
exec "$@"
