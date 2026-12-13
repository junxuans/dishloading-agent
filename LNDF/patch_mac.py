"""Remove unused simulator imports from the CPU grasp-optimization path.

Run after cloning elchun/lndf_robot into LNDF/lndf_robot. This does not port
the upstream training or PyBullet evaluation pipelines to macOS.
"""
from pathlib import Path


def patch(root):
    replacements = {
        "model/conv_occupancy_net/common.py": [
            ("from ndf_robot.utils.libkdtree import KDTree",
             "from scipy.spatial import cKDTree as KDTree"),
        ],
        "opt/optimizer_lite.py": [
            ("from cv2 import transform\n", "# Unused OpenCV import removed for CPU grasp runner.\n"),
            ("from airobot import log_info, log_warn, log_debug, log_critical",
             "from logging import info as log_info, warning as log_warn, debug as log_debug, critical as log_critical"),
            ("from ndf_robot.utils.eval_gen_utils import object_is_still_grasped\n",
             "# Unused PyBullet evaluation import removed for CPU grasp runner.\n"),
        ],
        "utils/util.py": [
            ("  from airobot.utils import common\n",
             "  # Euler conversion below uses the SciPy Rotation already imported as R.\n"),
            ("common.euler2rot(euler)", "R.from_euler('xyz', euler).as_matrix()"),
            ("common.euler2rot(euler2)", "R.from_euler('xyz', euler2).as_matrix()"),
            ("common.euler2rot(euler3)", "R.from_euler('xyz', euler3).as_matrix()"),
        ],
    }
    pending = {}
    for name, changes in replacements.items():
        path = root / name
        text = path.read_text()
        for old, new in changes:
            if new in text and old not in text:
                continue
            if text.count(old) != 1:
                raise RuntimeError(f"Upstream changed: inspect {path} before patching {old!r}")
            text = text.replace(old, new)
        pending[path] = text
    for path, text in pending.items():
        path.write_text(text)
    print("CPU import patches applied (safe to run again).")


if __name__ == "__main__":
    patch(Path(__file__).resolve().parent / "lndf_robot/src/ndf_robot")
