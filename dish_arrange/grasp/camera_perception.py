"""Array-only RGB-D perception: no simulator imports or object-model access.

Assumptions: calibrated stationary RGB-D cameras, empty-scene reference with the
same robot configuration and horizontal known table. estimate_pose expects one
upright mug or bowl, while reconstruct returns the whole foreground.
The pose origin is the fitted circle center on the table. Mug heading comes
from its handle. Round bowls use a fixed heading in world coordinates.
"""
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares
from scipy.spatial import cKDTree


def backproject(depth, K, T_world_camera):
    """Metric optical-Z depth. Camera axes: x right, y up, looks along -z (MuJoCo)."""
    v, u = np.indices(depth.shape)
    camera = np.stack([(u - K[0, 2]) * depth / K[0, 0],
                       -(v - K[1, 2]) * depth / K[1, 1], -depth], axis=-1)
    return camera @ T_world_camera[:3, :3].T + T_world_camera[:3, 3]


def voxel_downsample(points, size=0.002):
    bins = np.floor(points / size).astype(np.int64)
    _, inverse = np.unique(bins, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    return np.stack([np.bincount(inverse, weights=points[:, k]) / counts for k in range(3)], axis=1)


def reconstruct(frames, bounds=(0.15, 0.85, -0.18, 0.65), table_z=0., voxel=0.002, *, allow_empty=False):
    """Depth foreground + broad fixed workspace crop; never use true object bounds."""
    parts, masks, counts = [], {}, {}
    for name, frame in frames.items():
        depth, background = frame['depth'], frame['background_depth']
        xyz = backproject(depth, frame['K'], frame['T_world_camera'])
        mask = np.isfinite(depth) & (depth > 0) & (depth < 4) & (background - depth > 0.004)
        mask &= ((xyz[..., 0] > bounds[0]) & (xyz[..., 0] < bounds[1]) &
                 (xyz[..., 1] > bounds[2]) & (xyz[..., 1] < bounds[3]) &
                 (xyz[..., 2] > table_z + 0.003) & (xyz[..., 2] < table_z + 0.35))
        # Remove edge pixels with mixed foreground/background depth.
        mask = binary_erosion(mask, iterations=1)
        masks[name] = mask
        counts[name] = int(mask.sum())
        parts.append(xyz[mask])
    points = np.concatenate(parts)
    if len(points) < 150:
        if allow_empty:
            return np.empty((0, 3)), masks, counts
        raise ValueError(f'Too few foreground points: {counts}; check cameras/background/workspace')
    points = voxel_downsample(points, voxel)
    # Reject isolated depth artifacts without requiring a mesh or true center.
    distances = cKDTree(points).query(points, k=6)[0][:, -1]
    points = points[distances < max(0.012, 4 * voxel)]
    if len(points) < 150:
        if allow_empty:
            return np.empty((0, 3)), masks, counts
        raise ValueError('Insufficient connected foreground surface')
    return points, masks, counts


def circle_from_three(p):
    A = 2 * (p[1:] - p[0])
    if abs(np.linalg.det(A)) < 1e-8:
        return None
    center = np.linalg.solve(A, (p[1:]**2).sum(1) - (p[0]**2).sum())
    return center, np.linalg.norm(p[0] - center)


def _fit_circle(xy):
    """Fit a dominant circular band and require observations around it."""
    if len(xy) < 100:
        raise ValueError('Too few visible points to fit the circular body or rim')
    rng = np.random.default_rng(0)
    best, best_count = None, 0
    for _ in range(1200):
        circle = circle_from_three(xy[rng.choice(len(xy), 3, replace=False)])
        if circle is None:
            continue
        c, r = circle
        if not .02 < r < .12:
            continue
        residual = abs(np.linalg.norm(xy - c, axis=1) - r)
        count = int((residual < .0035).sum())
        if count > best_count:
            best, best_count = (c, r), count
    if best is None:
        raise ValueError('No plausible body circle')
    c, r = best
    inliers = abs(np.linalg.norm(xy-c, axis=1)-r) < .005
    fit = least_squares(lambda x: np.linalg.norm(xy[inliers]-x[:2],axis=1)-x[2],
                        np.r_[c,r], loss='soft_l1', f_scale=.002)
    c, r = fit.x[:2], float(fit.x[2])
    angles = np.arctan2(xy[inliers,1]-c[1], xy[inliers,0]-c[0])
    coverage = len(np.unique(np.floor((angles+np.pi)/(2*np.pi)*24).astype(int))) / 24
    if coverage < .45:
        raise ValueError(f'Circular band visibility too partial ({coverage:.0%} angular coverage)')
    return c, r, float(np.sqrt(np.mean(fit.fun**2))), coverage


def estimate_pose(points, table_z=0., *, category="mug"):
    """Fit an upright pose from the cloud and the known table height."""
    if category not in {"mug", "bowl"}:
        raise ValueError(f'Unknown pose category {category!r}')
    z = points[:, 2] - table_z
    height = float(np.percentile(z, 99))
    if not 0.025 < height < 0.35:
        raise ValueError(f'Foreground height {height:.3f} m does not look like a {category}')
    if category == "bowl":
        # Flared bowl walls have many radii. Fit a band around the top rim
        # instead of fitting the entire sloped wall as if it were a cylinder.
        xy = points[abs(z - height) < 0.004, :2]
    else:
        xy = points[(z > .25 * height) & (z < .85 * height), :2]
    c, r, rmse, coverage = _fit_circle(xy)
    T = np.eye(4)
    T[:3, 3] = [c[0], c[1], table_z]
    report = dict(category=category, height_m=height, body_radius_m=r, circle_rmse_m=rmse,
                  body_angular_coverage=coverage, roll_pitch='assumed upright',
                  z='known table support plane')
    if category == "bowl":
        report.update(yaw_deg=0.0, model_prior='circular rim; yaw fixed by rotational symmetry')
        return T, report

    # Estimate outer wall radius (circle may fit the inner wall); handles are
    # directional protrusions beyond it, not whichever axis PCA happens to choose.
    radial = np.linalg.norm(points[:,:2]-c,axis=1)
    body = radial[abs(radial-r) < .012]
    outer = float(np.percentile(body, 90))
    handle_mask = (radial > outer + .010) & (points[:,2] > table_z+.15*height)
    handle = points[handle_mask]
    if len(handle) < 25:
        raise ValueError('Handle not sufficiently visible; cannot determine mug yaw')
    directions = (handle[:,:2]-c) / np.linalg.norm(handle[:,:2]-c,axis=1)[:,None]
    mean = directions.mean(0)
    concentration = float(np.linalg.norm(mean))
    if concentration < .80:
        raise ValueError(f'Handle direction ambiguous (concentration {concentration:.2f})')
    y = mean / concentration
    yaw = float(np.arctan2(y[1],y[0])-np.pi/2)
    T[:3,:3] = [[np.cos(yaw),-np.sin(yaw),0],[np.sin(yaw),np.cos(yaw),0],[0,0,1]]
    report.update(handle_points=len(handle), handle_direction_concentration=concentration,
                  yaw_deg=float(np.degrees(yaw)), model_prior='approximately circular body; handle defines +Y')
    return T, report
