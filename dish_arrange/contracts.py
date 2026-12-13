"""Shared conventions for the three modules (grasping, motion planning, final configuration).

Units and frames
----------------
* SI units: meters, radians, seconds, kilograms.
* Quaternions are MuJoCo order (w, x, y, z). Rotation matrices / 4x4 homogeneous
  transforms are numpy float64.
* World frame: z up. The table top is the plane z = 0. The robot base frame is at
  the world origin (FR3 mounted on the table).
* Object frame (every mug): origin at the center of the object's xy bounding box,
  z = 0 at the object's resting bottom, z up when the mug is upright. For the NDF
  mugs the handle points roughly along +y in the object frame.
* Gripper / grasp frame = the "tcp" site of the Franka Hand: origin between the
  finger pads (0.1034 m from the flange), z points out of the gripper (approach
  direction), y is the finger closing axis, x is along the finger pad width.
* Rack frame: origin at the rack's base center on the table, z up, slots along +y.

Identifiers
-----------
* Object IDs are strings "mug_0", "mug_1", ... and are also the MuJoCo body names.
* Rack body is "rack", table geom is "table_top".
* Robot joint order (also qpos[0:9] and ctrl[0:8]) is ARM_JOINTS + GRIPPER_JOINTS.

Interfaces
----------
* Grasp      : returned by the grasp module, expressed in the object frame.
* Placement  : returned by the final-configuration module, expressed in the world frame.
* MotionResult: returned by the motion planner.
The same T_obj_grasp must determine the gripper pose at pickup and at placement:
    T_world_tcp(place) = T_world_obj(target) @ T_obj_grasp.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

ARM_JOINTS = ["fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
              "fr3_joint5", "fr3_joint6", "fr3_joint7"]
GRIPPER_JOINTS = ["finger_joint1", "finger_joint2"]
ARM_ACTUATORS = ARM_JOINTS
GRIPPER_ACTUATOR = "gripper"
TCP_SITE = "tcp"
FLANGE_SITE = "attachment_site"

GRIPPER_OPEN = 0.04     # per-finger opening in meters (total width 0.08)
GRIPPER_CLOSED = 0.0

HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])

# Bodies that are the robot (used to classify contacts). Fingers are listed
# separately because finger/object contact is expected during grasps.
ROBOT_ARM_BODIES = ["fr3_link0", "fr3_link1", "fr3_link2", "fr3_link3", "fr3_link4",
                    "fr3_link5", "fr3_link6", "fr3_link7", "hand"]
ROBOT_FINGER_BODIES = ["left_finger", "right_finger"]


# ---------------------------------------------------------------------------
# Pose helpers (MuJoCo wxyz quaternions)
# ---------------------------------------------------------------------------
def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def mat_to_quat(R) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def pose_to_mat(pos, quat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(quat)
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


def mat_to_pose(T):
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3].copy(), mat_to_quat(T[:3, :3])


def euler_xyz_to_quat(roll, pitch, yaw) -> np.ndarray:
    """Intrinsic x-y-z Euler angles (radians) to a wxyz quaternion."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    # q = qz(yaw) * qy(pitch) * qx(roll)  (extrinsic xyz == intrinsic zyx)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def quat_mul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


@dataclass
class Pose:
    """Position + wxyz quaternion."""
    pos: np.ndarray
    quat: np.ndarray

    @staticmethod
    def identity() -> "Pose":
        return Pose(np.zeros(3), np.array([1.0, 0, 0, 0]))

    @staticmethod
    def from_mat(T) -> "Pose":
        p, q = mat_to_pose(T)
        return Pose(p, q)

    def mat(self) -> np.ndarray:
        return pose_to_mat(self.pos, self.quat)

    def __matmul__(self, other: "Pose") -> "Pose":
        return Pose.from_mat(self.mat() @ other.mat())

    def inv(self) -> "Pose":
        return Pose.from_mat(np.linalg.inv(self.mat()))


@dataclass
class Grasp:
    """Gripper pose in the OBJECT frame (T_obj_tcp), plus opening and approach."""
    object_id: str
    T_obj_tcp: np.ndarray                 # 4x4, tcp frame expressed in object frame
    width: float = GRIPPER_OPEN           # per-finger opening to use before closing
    approach_dir_obj: Optional[np.ndarray] = None   # unit vector in object frame (tcp z)
    score: float = 0.0
    name: str = ""

    def tcp_in_world(self, T_world_obj: np.ndarray) -> np.ndarray:
        return T_world_obj @ self.T_obj_tcp

    def feasible_at(self, T_world_obj: np.ndarray, max_up: float = 0.2) -> bool:
        """True if, with the object at ``T_world_obj``, the gripper does not point upward.

        The same ``T_obj_tcp`` is used at pickup and at placement, so a grasp whose
        approach axis would point up at the target (hand under the object) can never
        be executed there. A top rim pinch fails this for an inverted placement; a
        horizontal side grasp passes for both orientations.
        """
        return approach_not_up(self.tcp_in_world(T_world_obj), max_up)


def approach_not_up(T_world_tcp: np.ndarray, max_up: float = 0.2) -> bool:
    """True if the TCP z axis (approach direction) points down or sideways (upward component <= ``max_up``)."""
    return float(T_world_tcp[2, 2]) <= max_up


@dataclass
class Placement:
    """Target object pose in the WORLD frame."""
    object_id: str
    T_world_obj: np.ndarray               # 4x4
    slot: Optional[str] = None            # rack slot name if applicable
    energy: float = 0.0


@dataclass
class Arrangement:
    """A complete target arrangement for all objects, ranked by the energy."""
    placements: List[Placement]
    energy: float = 0.0
    order: Optional[List[str]] = None     # suggested execution order of object_ids


@dataclass
class MotionResult:
    status: str                           # "success" | "ik_failed" | "collision" | "unreachable" | ...
    joint_traj: Optional[np.ndarray] = None       # (T, 7) arm joint positions
    gripper_cmds: Optional[np.ndarray] = None     # (T,) per-finger opening, same length as traj
    reason: str = ""
    phase: str = ""                       # approach / grasp / lift / transport / release / retreat
    extra: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "success"
