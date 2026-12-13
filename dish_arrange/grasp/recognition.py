"""Recognize separated upright tableware in a calibrated world-frame depth cloud."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation, label

from .camera_perception import _fit_circle, estimate_pose


@dataclass
class Detection:
    points: np.ndarray
    center_xy: np.ndarray
    category: str = "unknown"
    pose: np.ndarray | None = None
    evidence: str = ""


def classify(points, table_z=0.0):
    """Use the rim and radial profiles of one foreground component. Distances are meters."""
    result = Detection(points, np.median(points[:, :2], axis=0))
    z = points[:, 2] - table_z
    height = np.percentile(z, 99)
    if height < 0.025 or height > 0.35:
        result.evidence = f"unsupported height {height * 1000:.0f} mm"
        return result

    # The rim supplies a common horizontal center even for a tapered body with a handle.
    try:
        center, rim, _, rim_coverage = _fit_circle(points[abs(z - height) < 0.004, :2])
    except ValueError as exc:
        result.evidence = str(exc)
        return result
    result.center_xy = center
    xy = points[:, :2] - center
    radial = np.linalg.norm(xy, axis=1)
    # Measure the wall at successive heights. A median radius is resistant to
    # protrusions occupying only a small arc. Ignore the flat floor and top lip.
    levels = np.linspace(0.15, 0.90, 6)
    profile = []
    bump_bands = []
    for lower, upper in zip(levels[:-1], levels[1:]):
        band = (z >= lower * height) & (z < upper * height)
        if band.sum() < 20:
            continue
        radius = np.median(radial[band])
        profile.append(((lower + upper) / 2, radius))
        # Compare each point to the wall at its own height so a flared rim
        # does not count as a handle.
        bump_bands.append(np.flatnonzero(band & (radial > radius + max(.009, .15 * rim))))
    if len(profile) < 3 or profile[-1][0] - profile[0][0] < .40:
        result.evidence = "too little of the side wall is visible"
        return result

    levels, radii = np.asarray(profile).T
    # Fractional radius growth per object height (zero for a straight wall).
    growth = np.polyfit(levels, radii / rim, 1)[0]
    ratio = rim / height
    bumps = np.concatenate(bump_bands)
    direction = np.zeros(2)
    if len(bumps):
        direction = np.mean(xy[bumps] / radial[bumps, None], axis=0)
    concentration = np.linalg.norm(direction)
    handle = (len(bumps) >= max(25, .005 * len(points))
              and sum(len(b) >= 5 for b in bump_bands) >= 2 and concentration >= .85)
    result.evidence = (f"radius/height={ratio:.2f}, radius growth={growth:+.2f}, "
                       f"handle={'yes' if handle else 'no'} ({len(bumps)} points)")
    # A very flat object is outside the mug/bowl task. A compact straight
    # bowl is accepted only when enough of the wall is actually visible.
    if handle and ratio < 1.35:
        result.category = "mug"
    elif (not handle and .60 <= ratio <= 1.75
          and (growth > .13 or (rim_coverage >= .85 and abs(growth) < .13 and len(bumps) < 25))):
        result.category = "bowl"
    else:
        return result
    pose = np.eye(4)
    pose[:3, 3] = [*center, table_z]
    if result.category == "mug":
        # Classification uses the rim profile. The LNDF frame uses the established
        # body fit, since a mug's rim can be eccentric relative to its body axis.
        try:
            pose, _ = estimate_pose(points, table_z, category="mug")
        except ValueError as exc:
            result.evidence += f", pose unavailable ({exc})"
            return result
    result.pose = pose
    return result


def recognize_points(points, table_z=0.0):
    """Split the top-down footprints of tabletop objects, then classify each cloud."""
    if not len(points):
        return []
    # Reconstruction already clips the cloud to the calibrated tabletop.
    # A 4 mm grid bridges small holes between camera views while preserving gaps.
    cells = np.floor(points[:, :2] / .004).astype(int)
    cells -= cells.min(axis=0)
    occupied = np.zeros(cells.max(axis=0) + 1, dtype=bool)
    occupied[tuple(cells.T)] = True
    neighbors = np.ones((3, 3), dtype=bool)
    regions, count = label(binary_dilation(occupied, structure=neighbors), structure=neighbors)
    ids = regions[tuple(cells.T)]
    detections = []
    for i in range(1, count + 1):
        cloud = points[ids == i]
        if len(cloud) >= 150:
            detections.append(classify(cloud, table_z))
    return detections
