"""dish_arrange: MuJoCo simulation for the dishwasher-rack rearrangement project.

Modules
-------
contracts : shared frame / ID / joint conventions and interface dataclasses
assets    : mug asset preparation (NDF ShapeNet mugs -> convex-decomposed MJCF)
rack      : parametric dishwasher rack and its slot target poses
scene     : scene config and MJCF generation (robot + table + rack + objects)
env       : DishArrangeEnv - reset, step, state get/set, observations, contacts
ik        : small damped-least-squares IK for the FR3 (for tests and demos)
"""
from .contracts import (ARM_JOINTS, GRIPPER_JOINTS, GRIPPER_OPEN, Pose, Grasp,
                        Placement, MotionResult, pose_to_mat, mat_to_pose)
from .scene import SceneConfig, ObjectSpec, build_scene_xml
from .env import DishArrangeEnv

__all__ = ["ARM_JOINTS", "GRIPPER_JOINTS", "GRIPPER_OPEN", "Pose", "Grasp", "Placement",
           "MotionResult", "pose_to_mat", "mat_to_pose", "SceneConfig", "ObjectSpec",
           "build_scene_xml", "DishArrangeEnv"]
