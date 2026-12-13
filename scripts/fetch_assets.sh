#!/usr/bin/env bash
# Fetch third-party assets: Menagerie FR3/Panda (sparse) and NDF mug meshes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TP="$ROOT/third_party"
mkdir -p "$TP"
if [ ! -d "$TP/mujoco_menagerie/franka_fr3" ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$TP/mujoco_menagerie"
  (cd "$TP/mujoco_menagerie" && git sparse-checkout set franka_fr3 franka_emika_panda)
fi
# Robot meshes used by dish_arrange/assets/fr3_hand.xml
mkdir -p "$ROOT/dish_arrange/assets/fr3"
cp "$TP"/mujoco_menagerie/franka_fr3/assets/* "$ROOT/dish_arrange/assets/fr3/"
cp "$TP"/mujoco_menagerie/franka_emika_panda/assets/{hand.stl,hand_0.obj,hand_1.obj,hand_2.obj,hand_3.obj,hand_4.obj,finger_0.obj,finger_1.obj} "$ROOT/dish_arrange/assets/fr3/"
if [ ! -d "$TP/ndf_objects/mug_centered_obj_normalized" ]; then
  TMP="$(mktemp -d)"
  wget -O "$TMP/ndf_obj_assets.tar.gz" "https://www.dropbox.com/s/831szjnb8l7gbdh/ndf_obj_assets.tar.gz?dl=1"
  mkdir -p "$TP/ndf_objects"
  tar -xzf "$TMP/ndf_obj_assets.tar.gz" -C "$TMP" --wildcards 'objects/mug_centered_obj_normalized/*'
  mv "$TMP/objects/mug_centered_obj_normalized" "$TP/ndf_objects/"
  rm -rf "$TMP"
fi
echo "assets ready"
