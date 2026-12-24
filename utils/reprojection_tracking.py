"""Fixed image correspondences constrain Gaussian-renderer pose refinement.

These are optimization diagnostics, not replacement trajectory metrics.
Accepted PnP inliers stay fixed for the entire current-frame optimization.
"""

import torch
import torch.nn.functional as F


def feature_reprojection_loss(w2c, constraints, config=None):
    """Return a robust pixel residual and support stats without dropping points.

    All landmark/image observations are frozen. Behind-camera, out-of-image and
    nonfinite projections remain in the denominator and invalidate acceptance.
    Only the current world-to-camera pose receives gradients.
    """
    config = config or {}
    points = constraints['points_world'].detach().to(w2c)
    pixels = constraints['pixels'].detach().to(w2c)
    intrinsics = constraints['intrinsics'].detach().to(w2c)
    count = len(points)
    if count == 0:
        return w2c.reshape(-1)[:0].sum(), dict(count=0, valid_count=0, rmse=None)
    camera_points = points @ w2c[:3, :3].T + w2c[:3, 3]
    projected = camera_points @ intrinsics.T
    finite = torch.isfinite(projected).all(dim=1)
    uv = projected[:, :2] / projected[:, 2:3].clamp_min(1e-6)
    height, width = constraints['image_size']
    valid = finite & (camera_points[:, 2] > 1e-6)
    valid &= (uv[:, 0] >= 0) & (uv[:, 0] <= width - 1)
    valid &= (uv[:, 1] >= 0) & (uv[:, 1] <= height - 1)
    # Do not index by 'valid': a pose must not win by moving hard points away.
    residual = torch.nan_to_num(uv - pixels, nan=1e6, posinf=1e6, neginf=-1e6)
    sigma = float(config.get('pixel_sigma', 1.0))
    if sigma <= 0:
        raise ValueError('pixel_sigma must be positive')
    normalized = residual / sigma
    loss = F.smooth_l1_loss(normalized, torch.zeros_like(normalized), beta=1.0)
    rmse = torch.sqrt(residual.detach().square().sum(dim=1).mean())
    stats = dict(count=count, valid_count=int(valid.sum().item()), rmse=float(rmse))
    return loss, stats


def feature_pose_supported(stats, constraints):
    """Accept renderer candidates only inside the PnP reprojection tolerance."""
    return (stats.get('count', 0) > 0
            and stats.get('valid_count', 0) == stats['count']
            and stats.get('rmse') is not None
            and stats['rmse'] <= constraints['max_rmse'])


def prepare_feature_constraints(result, intrinsics, image_size, config=None):
    """Freeze a successful PnP result and its initial pixel-error tolerance."""
    if not result['accepted']:
        return None
    config = config or {}
    constraints = {
        'points_world': torch.as_tensor(result['points_world'], device=intrinsics.device,
                                        dtype=intrinsics.dtype).detach().clone(),
        'pixels': torch.as_tensor(result['pixels'], device=intrinsics.device,
                                 dtype=intrinsics.dtype).detach().clone(),
        'intrinsics': intrinsics.detach().clone(),
        'image_size': tuple(image_size),
    }
    initial_pose = torch.as_tensor(result['w2c'], device=intrinsics.device, dtype=intrinsics.dtype)
    _, initial_stats = feature_reprojection_loss(initial_pose, constraints, config)
    # A pixel margin permits renderer refinement without discarding the match
    # evidence. It is an optimization threshold, unrelated to GT/ATE.
    if initial_stats['count'] == 0 or initial_stats['valid_count'] != initial_stats['count']:
        return None
    constraints['initial_rmse'] = initial_stats['rmse']
    constraints['max_rmse'] = initial_stats['rmse'] + float(config.get('max_reprojection_degradation', 0.5))
    return constraints
