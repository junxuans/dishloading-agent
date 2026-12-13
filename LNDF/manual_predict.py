"""Physical manual demos -> consistently scaled LNDF inputs and pose optimization.

Runs only in LNDF's torch environment, through predict_batch.py. One common scale
is used for all object points, TCP translations, and query offsets in a job.
Network weights are frozen. Each demo remains a separate descriptor prototype.
Inference uses the known object frame (object z up, handle near +y); world poses
are restored afterward. This simulator adapter assumes object pose is available.
"""
from pathlib import Path
import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch


def pose_matrix(pose):
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Expected a finite xyz+xyzw pose')
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix()
    T[:3, 3] = pose[:3]
    return T


def load_scene(path, demo=False):
    with np.load(path, allow_pickle=False) as data:
        if 'demo_convention' in data:
            raise ValueError(f'{path}: use original physical demos, not converted copies')
        T = pose_matrix(data['obj_pose_world'])
        points = np.asarray(data['obj_pcd_ori'], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError(f'{path}: invalid object cloud')
        result = dict(world=points @ T[:3, :3].T + T[:3, 3], T_obj=T,
                      shape=str(data['shapenet_id'].item()), path=str(path))
        if demo:
            result['T_tcp'] = pose_matrix(data['ee_pose_world'])
            result['query'] = np.asarray(data['gripper_pts_uniform'], dtype=float)
        return result


def object_frame(scene):
    """Canonicalize using the saved/simulated object pose, not a target grasp."""
    T = scene['T_obj']
    result = {**scene, 'world': (scene['world'] - T[:3, 3]) @ T[:3, :3], 'T_obj': np.eye(4)}
    if 'T_tcp' in scene:
        result['T_tcp'] = np.linalg.inv(T) @ scene['T_tcp']
    return result


def prepare_inputs(demos, target, queries, normalize=True, half_extent=0.055):
    """Pure geometry conversion; invert TCP translation with p = center + p_net / scale."""
    query = demos[0]['query'][:queries].copy()
    if query.ndim != 2 or query.shape[1] != 3 or not len(query) or not np.isfinite(query).all():
        raise ValueError('Invalid query cloud')
    q_radius = float(np.linalg.norm(query, axis=1).max())
    target_center = target['world'].mean(0)
    target_points = target['world'] - target_center
    # Sphere bounds are independent of object yaw. Reserve room for query offsets
    # around a TCP near the object, rather than fitting only the object's points.
    extent = np.linalg.norm(target_points, axis=1).max() + q_radius + 0.02
    demo_points, demo_queries = [], []
    for demo in demos:
        center = demo['world'].mean(0)
        points = demo['world'] - center
        T = demo['T_tcp']
        coords = query @ T[:3, :3].T + T[:3, 3] - center
        extent = max(extent, np.linalg.norm(points, axis=1).max(), np.linalg.norm(coords, axis=1).max())
        demo_points.append(points)
        demo_queries.append(coords)
    scale = min(1.0, (half_extent - 0.005) / extent) if normalize else 1.0
    arrays = [target_points, *demo_points, *demo_queries]
    clipped = [int(np.any(np.abs(a * scale) >= half_extent, axis=1).sum()) for a in arrays]
    if any(clipped):
        raise ValueError(f'Object/query samples exceed the network grid ({sum(clipped)} points). '
                         'Enable NORMALIZE=True; physical-size mode clips this data.')
    return dict(scale=float(scale), center=target_center, query=query, query_net=query * scale,
                target=target_points * scale,
                demo_points=[p * scale for p in demo_points],
                demo_queries=[q * scale for q in demo_queries],
                clipped_input_points=sum(clipped))


def matrix_from_6d(value):
    """Continuous rotation parameterization; first two matrix columns."""
    a = torch.nn.functional.normalize(value[..., :3], dim=-1)
    b = value[..., 3:] - (a * value[..., 3:]).sum(-1, keepdim=True) * a
    b = torch.nn.functional.normalize(b, dim=-1)
    return torch.stack([a, b, torch.cross(a, b, dim=-1)], dim=-1)


def descriptor_loss(features, prototypes):
    """Distance to an individual demonstrated descriptor, retaining pose gradients."""
    with torch.no_grad():
        distances = torch.stack([(features - p).abs().mean((1, 2)) for p in prototypes], dim=1)
        match = distances.argmin(1)
    return (features - prototypes[match]).abs().mean((1, 2)), match


def initialize_poses(demos, target, prepared, starts, rng, use_demos):
    """Mix explicitly labeled demo pose transfers with generic surface starts.

    Uses the known object frames; same-shape examples get first priority. This is
    an initialization prior, not evidence of generalization from random starts.
    """
    rotations = Rotation.random(starts, random_state=rng).as_matrix()
    points = prepared['target']
    translations = points[rng.integers(len(points), size=starts)].copy()
    sources = ['random_surface'] * starts
    if use_demos:
        same = [i for i, d in enumerate(demos) if d['shape'] == target['shape']]
        other = [i for i, d in enumerate(demos) if d['shape'] != target['shape']]
        rng.shuffle(other)
        order = same + other
        for k, i in enumerate(order[:starts // 2]):
            T = demos[i]['T_tcp']
            rotations[k] = T[:3, :3]
            translations[k] = prepared['scale'] * (T[:3, 3] - prepared['center'])
            sources[k] = demos[i]['path']
    return rotations, translations, sources


def run_job(model, job):
    torch.manual_seed(job['seed'])
    rng = np.random.default_rng(job['seed'])
    demos = [object_frame(load_scene(p, demo=True)) for p in job['demos']]
    target_world = load_scene(job['target'])
    T_world_frame = target_world['T_obj']
    target = object_frame(target_world)
    # Match the actual loaded encoder AND decoder domain, not a guessed mug radius.
    half_extent = min((1 + model.encoder.padding) / (2 * model.scaling),
                      (1 + model.decoder.padding) / (2 * model.scaling))
    prepared = prepare_inputs(demos, target, job['queries'], job.get('normalize', True), half_extent)
    factor, center = prepared['scale'], prepared['center']
    query = torch.tensor(prepared['query_net'], dtype=torch.float32)
    M, Q = job['starts'], len(query)
    print(f'Manual LNDF: {len(demos)} demos, scale={factor:.5f}, queries={Q}; '
          '0 clipped input points', flush=True)

    def latent(points):
        # Deterministic sampling: the same cloud has the same encoding in demos
        # and targets. Every optimization start shares the same target encoding.
        order = np.random.default_rng(0).permutation(len(points))[:2000]
        cloud = torch.tensor(points[order], dtype=torch.float32)[None]
        with torch.no_grad():
            return model.extract_latent({'point_cloud': cloud}).detach()

    prototypes = []
    with torch.no_grad():
        for pts, coords in zip(prepared['demo_points'], prepared['demo_queries']):
            z = latent(pts)
            features = model.forward_latent(z, torch.tensor(coords, dtype=torch.float32)[None])
            prototypes.append(features[0].detach())
    prototypes = torch.stack(prototypes)
    z = latent(prepared['target'])
    z_batch = z.expand(M, *z.shape[1:])

    def evaluate(rotations, translations):
        coords = torch.einsum('mij,qj->mqi', rotations, query) + translations[:, None, :]
        features = model.forward_latent(z_batch, coords)
        # Pick an actual demo, not the mean of potentially incompatible grasps.
        # The discrete assignment is non-differentiable; gradients flow through
        # the selected prototype's distance, exactly as for a minimum objective.
        loss, match = descriptor_loss(features, prototypes)
        outside = (coords.abs() - (half_extent - 0.001)).clamp_min(0)
        penalty = 100 * outside.square().sum(-1).mean(-1)
        return loss + penalty, loss, match, coords

    use_demos = job.get('demo_initialization', False) and not job.get('self_check')
    rotations, sampled, init_sources = initialize_poses(demos, target, prepared, M, rng, use_demos)
    print(f'Initialization: {sum(s != "random_surface" for s in init_sources)} demo poses, '
          f'{sum(s == "random_surface" for s in init_sources)} random starts', flush=True)
    rotation6 = torch.tensor(np.concatenate([rotations[:, :, 0], rotations[:, :, 1]], axis=1),
                             dtype=torch.float32, requires_grad=True)
    translation = torch.tensor(sampled, dtype=torch.float32, requires_grad=True)
    # Camera clouds can favor empty space near the rim. Bound demo-seeded
    # refinements in physical coordinates while random starts remain exploratory.
    demo_mask = np.array([s != "random_surface" for s in init_sources])
    translation_limit = float(job.get("demo_translation_limit_m", 0))
    rotation_limit = np.radians(float(job.get("demo_rotation_limit_deg", 0)))
    initial_t = translation.detach().clone()
    initial_R = rotations.copy()
    optimizer = torch.optim.Adam([{'params': [rotation6], 'lr': 0.02},
                                  {'params': [translation], 'lr': 0.001}])
    best_value = torch.full((M,), float('inf'))
    best_R = torch.eye(3).repeat(M, 1, 1)
    best_t = translation.detach().clone()

    def remember(value, rotations_now):
        with torch.no_grad():
            improved = value < best_value
            best_value[improved] = value[improved]
            best_R[improved] = rotations_now[improved]
            best_t[improved] = translation[improved]

    for iteration in range(job['iterations']):
        optimizer.zero_grad()
        rotations_now = matrix_from_6d(rotation6)
        value, _, _, _ = evaluate(rotations_now, translation)
        remember(value, rotations_now)
        value.mean().backward()
        optimizer.step()
        # Stay within the network's coordinate cube. The query penalty also
        # accounts for offsets extending past its boundary.
        with torch.no_grad():
            if translation_limit > 0 and demo_mask.any():
                delta = translation[demo_mask] - initial_t[demo_mask]
                distance = delta.norm(dim=1, keepdim=True).clamp_min(1e-9)
                translation[demo_mask] = initial_t[demo_mask] + delta * (
                    translation_limit * factor / distance).clamp(max=1)
            if rotation_limit > 0 and demo_mask.any():
                current = matrix_from_6d(rotation6[demo_mask]).numpy()
                relative = current @ initial_R[demo_mask].transpose(0, 2, 1)
                vectors = Rotation.from_matrix(relative).as_rotvec()
                angles = np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-9)
                vectors *= np.minimum(1, rotation_limit / angles)
                bounded = Rotation.from_rotvec(vectors).as_matrix() @ initial_R[demo_mask]
                rotation6[demo_mask] = torch.tensor(
                    np.concatenate([bounded[:, :, 0], bounded[:, :, 1]], axis=1),
                    dtype=rotation6.dtype)
            translation.clamp_(-half_extent + 0.001, half_extent - 0.001)
        if (iteration + 1) % 50 == 0:
            print(f'  iteration {iteration + 1}/{job["iterations"]}: best objective '
                  f'{best_value.min().item():.6f}', flush=True)
    with torch.no_grad():
        rotations_now = matrix_from_6d(rotation6)
        value, _, _, _ = evaluate(rotations_now, translation)
        remember(value, rotations_now)
        objective, losses, matched, coords = evaluate(best_R, best_t)
    transforms = np.tile(np.eye(4), (M, 1, 1))
    transforms[:, :3, :3] = best_R.numpy()
    transforms[:, :3, 3] = center + best_t.numpy() / factor
    transforms = T_world_frame[None] @ transforms
    outside_count = (coords.abs() >= half_extent).any(-1).sum(-1).numpy()
    valid = outside_count == 0
    if not valid.any():
        raise RuntimeError('No candidate keeps its queries inside the network grid; no result saved')
    # Invalid starts remain in the diagnostic archive but cannot win selection.
    ranked_losses = losses.numpy().copy()
    ranked_losses[~valid] = np.inf
    best = int(np.argmin(ranked_losses))
    report = dict(scale=factor, grid_half_extent=half_extent,
                  demo_count=len(demos), query_count=Q, input_clipped_points=0,
                  candidate_clipped_queries=outside_count.tolist(),
                  reference_demos=[d['path'] for d in demos],
                  matched_demos=[demos[i]['path'] for i in matched.tolist()],
                  descriptor_losses=losses.tolist(), normalization='common_uniform_scale',
                  inference_frame='object', requires_known_object_pose=True,
                  initialization_sources=init_sources,
                  demo_translation_limit_m=translation_limit,
                  demo_rotation_limit_deg=float(np.degrees(rotation_limit)),
                  conditioning='nearest_individual_demo', selected_descriptor_start=best)
    if job.get('self_check'):
        # Evaluate the demonstrated pose on its OWN cloud; it is never used to
        # initialize or replace any predicted candidate.
        expected = T_world_frame @ demos[0]['T_tcp']
        expected_query = prepared['demo_queries'][0]
        with torch.no_grad():
            act = model.forward_latent(z, torch.tensor(expected_query, dtype=torch.float32)[None])[0]
            known_loss = (act - prototypes[0]).abs().mean().item()
        errors = np.linalg.norm(transforms[:, :3, 3] - expected[:3, 3], axis=1)
        angle = np.degrees(Rotation.from_matrix(np.swapaxes(transforms[:, :3, :3], 1, 2)
                                               @ expected[:3, :3]).magnitude())
        report['self_check'] = dict(known_pose_loss=known_loss,
                                  best_prediction_loss=float(losses[best]),
                                  position_error_mm=float(errors[best] * 1000),
                                  rotation_error_deg=float(angle[best]))
        print('Self-check: ' + json.dumps(report['self_check']), flush=True)
    Path(job['output']).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(job['output'], candidates=transforms, losses=ranked_losses,
                        descriptor_losses=losses.numpy(), best_index=best, grid_valid=valid,
                        normalization_factor=factor, query_points=prepared['query'],
                        report_json=np.asarray(json.dumps(report)))
    Path(job['output']).with_suffix('.json').write_text(json.dumps(report, indent=2))
    print(f'Manual LNDF finished: {valid.sum()}/{M} candidates within the feature grid.', flush=True)
