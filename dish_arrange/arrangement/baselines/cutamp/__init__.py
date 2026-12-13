"""cuTAMP (Shen, Garrett et al., RSS 2025) ported to the five-dish dishwasher benchmark.

Three stages, so MuJoCo never holds a GPU and cuRobo never needs MuJoCo:

* ``export``  (CPU, base env): scene of a seed -> ground-truth geometry, grasp hypotheses,
  FR3 limits, FK calibration samples -> one pickle (``out/baselines/cutamp/scenes``).
* ``domain`` + ``plan`` (GPU, ``cutamp`` env with cuRobo v0.7.8): the cuTAMP problem (rack-cell goal,
  orientation band, our discrete grasps) -> particle optimisation -> cuRobo motion plan -> plan pickle.
* ``execute`` (CPU): plan pickle -> ``task_plan.TaskPlan`` -> ``execute_task`` with our judge.

``domain`` / ``plan`` import torch + cuRobo + cuTAMP only (no MuJoCo).
"""
