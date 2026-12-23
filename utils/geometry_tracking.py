"""Observed RGB-D constraints for camera tracking, independent of the renderer.

All transforms are world-to-camera transforms and all depths must use the same
metric units. References are frozen observations: gradients flow only through
the current camera pose. No fitted depth scale or trajectory alignment is used.
"""

import torch
import torch.nn.functional as F


def _depth_image(depth):
    if depth.ndim == 3 and depth.shape[0] == 1:
        return depth[0]
    if depth.ndim == 2:
        return depth
    raise ValueError("depth must have shape [1, H, W] or [H, W]")


def valid_observation_mask(depth, color=None, config=None):
    """Return an H x W mask excluding invalid depth and unreliable RGB pixels.

    Colors are expected in [0, 1]. ``specular_threshold`` and ``dark_threshold``
    are conservative intensity heuristics, not a learned specularity detector.
    """
    config = {} if config is None else config
    depth = _depth_image(depth).detach()
    valid = torch.isfinite(depth) & (depth > config.get("min_depth", 1e-6))
    if config.get("max_depth") is not None:
        valid = valid & (depth < config["max_depth"])
    if color is not None:
        if color.shape != (3, *depth.shape):
            raise ValueError("color must have shape [3, H, W] matching depth")
        color = color.detach()
        valid = valid & torch.isfinite(color).all(dim=0)
        valid = valid & (color.amax(dim=0) < config.get("specular_threshold", 0.98))
        valid = valid & (color.amax(dim=0) > config.get("dark_threshold", 0.02))
    return valid


def masked_huber_mean(residual, mask, delta=0.02):
    """Mean smooth L1 penalty over finite selected residuals; empty masks give 0.

    The quadratic branch is ``0.5 * residual**2 / delta``. Channel dimensions
    should be included explicitly in ``mask`` when they cannot be broadcast.
    """
    if delta <= 0:
        raise ValueError("Huber delta must be positive")
    mask = torch.broadcast_to(mask.bool(), residual.shape) & torch.isfinite(residual)
    # Sanitize before any nonlinear operation: masking NaN *after* computing a
    # square can still leave NaNs in backward even when that pixel is excluded.
    safe = torch.where(mask, residual, torch.zeros_like(residual))
    absolute = safe.abs()
    quadratic = absolute.clamp(max=float(delta))
    penalty = 0.5 * quadratic.square() / delta + absolute - quadratic
    return penalty.sum() / mask.sum().clamp_min(1).to(residual.dtype)


def _backproject(depth, intrinsics, yy, xx):
    # Inverting K also handles calibrated intrinsics with nonzero skew.
    pixels = torch.stack((xx, yy, torch.ones_like(xx)), dim=0)
    rays = torch.linalg.solve(intrinsics, pixels.reshape(3, -1))
    return (rays * depth.reshape(1, -1)).reshape(3, *depth.shape)


@torch.no_grad()
def prepare_geometry_reference(depth, color, intrinsics, w2c, config=None):
    """Cache a full-resolution reference point/normal map and reliable mask."""
    config = {} if config is None else config
    depth = _depth_image(depth).detach()
    intrinsics = intrinsics.detach().to(device=depth.device, dtype=depth.dtype)
    valid_depth = valid_observation_mask(depth, config=config)
    observation_mask = valid_observation_mask(depth, color, config)
    safe_depth = torch.where(valid_depth, depth, torch.zeros_like(depth))
    height, width = depth.shape
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=depth.dtype, device=depth.device),
        torch.arange(width, dtype=depth.dtype, device=depth.device),
        indexing="ij",
    )
    points = _backproject(safe_depth, intrinsics, yy, xx)
    normals = torch.zeros_like(points)
    normal_mask = torch.zeros_like(valid_depth)
    if height > 2 and width > 2:
        dx = points[:, 1:-1, 2:] - points[:, 1:-1, :-2]
        dy = points[:, 2:, 1:-1] - points[:, :-2, 1:-1]
        normal = torch.linalg.cross(dx, dy, dim=0)
        magnitude = torch.linalg.vector_norm(normal, dim=0)
        center = safe_depth[1:-1, 1:-1]
        neighborhood_valid = valid_depth[1:-1, 1:-1].clone()
        max_relative_jump = config.get("normal_depth_relative_threshold", 0.05)
        for neighbor, neighbor_valid in (
            (safe_depth[1:-1, 2:], valid_depth[1:-1, 2:]),
            (safe_depth[1:-1, :-2], valid_depth[1:-1, :-2]),
            (safe_depth[2:, 1:-1], valid_depth[2:, 1:-1]),
            (safe_depth[:-2, 1:-1], valid_depth[:-2, 1:-1]),
        ):
            neighborhood_valid &= neighbor_valid
            neighborhood_valid &= (neighbor - center).abs() <= (
                max_relative_jump * center.clamp_min(config.get("min_depth", 1e-6))
            )
        neighborhood_valid &= torch.isfinite(magnitude) & (magnitude > 1e-12)
        normals[:, 1:-1, 1:-1] = normal / magnitude.clamp_min(1e-12).unsqueeze(0)
        normal_mask[1:-1, 1:-1] = neighborhood_valid
    mask = observation_mask & normal_mask
    depth_values = safe_depth[valid_depth]
    depth_scale = depth_values.median() if depth_values.numel() else depth.new_tensor(1.0)
    return {
        "depth": safe_depth.unsqueeze(0),
        "points": points.detach(),
        "normals": normals.detach(),
        "mask": mask.detach(),
        "rgb": torch.nan_to_num(color.detach()).clone(),
        "intrinsics": intrinsics.clone(),
        "w2c": w2c.detach().clone(),
        "depth_scale": depth_scale.detach(),
    }


def _sample(image, grid, mode="bilinear"):
    return F.grid_sample(
        image.unsqueeze(0), grid, mode=mode, padding_mode="zeros", align_corners=True
    )[0, :, 0, :]


def geometry_tracking_loss(
    current_depth, current_color, intrinsics, current_w2c, references, config=None
):
    """Robust projective point-to-plane ICP and optional observed RGB warping.

    Geometry correspondences are frozen per forward pass by default, as in
    projective ICP. The RGB sampling grid remains differentiable. Occluded,
    out-of-image, invalid, dark, saturated and depth-edge pixels are rejected.
    Only the current pose receives gradients; reference poses/maps and current
    RGB-D measurements are detached. Losses are averaged over active references.
    """
    config = {} if config is None else config
    zero = torch.nan_to_num(current_w2c, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0
    stats = {
        "valid_correspondences": 0,
        "active_references": 0,
        "point_to_plane": 0.0,
        "photometric": 0.0,
    }
    if not references or not bool(torch.isfinite(current_w2c.detach()).all()):
        return zero, stats
    depth = _depth_image(current_depth).detach()
    color = current_color.detach()
    intrinsics = intrinsics.detach().to(device=depth.device, dtype=depth.dtype)
    stride = int(config.get("stride", 4))
    if stride < 1:
        raise ValueError("geometry tracking stride must be at least 1")
    full_valid = valid_observation_mask(depth, color, config)
    sampled_valid = full_valid[::stride, ::stride].reshape(-1)
    if not bool(sampled_valid.any()):
        return zero, stats
    valid_depth = valid_observation_mask(depth, config=config)
    # This is a fixed observed scale, never a fitted pose-dependent scale. Metric
    # depth still anchors translation, while residual magnitudes are unit-stable.
    depth_scale = depth[valid_depth].median().clamp_min(config.get("min_depth", 1e-6))
    sampled_depth = depth[::stride, ::stride]
    sampled_depth = torch.where(
        full_valid[::stride, ::stride], sampled_depth, torch.zeros_like(sampled_depth)
    )
    yy, xx = torch.meshgrid(
        torch.arange(0, depth.shape[0], stride, device=depth.device, dtype=depth.dtype),
        torch.arange(0, depth.shape[1], stride, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    source_points = _backproject(sampled_depth, intrinsics, yy, xx).reshape(3, -1)
    source_color = torch.nan_to_num(color[:, ::stride, ::stride]).reshape(3, -1)
    current_c2w = torch.linalg.inv(current_w2c)
    geometry_losses, photo_losses = [], []
    min_correspondences = max(1, int(config.get("min_correspondences", 32)))
    photo_weight = float(config.get("photometric_weight", 0.1))
    for reference in references:
        relative_w2c = reference["w2c"].detach() @ current_c2w
        transformed = relative_w2c[:3, :3] @ source_points + relative_w2c[:3, 3:4]
        projected = reference["intrinsics"].detach() @ transformed
        z = transformed[2]
        denominator = projected[2].clamp_min(config.get("min_depth", 1e-6))
        u, v = projected[0] / denominator, projected[1] / denominator
        height, width = reference["depth"].shape[-2:]
        finite_projection = torch.isfinite(projected).all(dim=0)
        inside = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        inside &= (z > config.get("min_depth", 1e-6)) & finite_projection
        grid = torch.stack(
            (2.0 * u / max(width - 1, 1) - 1.0, 2.0 * v / max(height - 1, 1) - 1.0),
            dim=-1,
        ).reshape(1, 1, -1, 2)
        grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0)
        geometry_grid = grid.detach() if config.get("detach_geometry_correspondences", True) else grid
        target_points = _sample(reference["points"].detach(), geometry_grid)
        target_normals = _sample(reference["normals"].detach(), geometry_grid)
        target_normals = F.normalize(target_normals, dim=0, eps=1e-12)
        target_depth = _sample(reference["depth"].detach(), geometry_grid)[0]
        # Bilinear masks require all contributing pixels to be valid; nearest
        # masks could allow interpolation across depth holes and silhouettes.
        target_valid = _sample(
            reference["mask"].detach().to(depth.dtype).unsqueeze(0), grid.detach()
        )[0] > 0.999
        depth_consistent = (z.detach() - target_depth.detach()).abs() <= (
            float(config.get("max_depth_relative_error", 0.1))
            * target_depth.detach().clamp_min(config.get("min_depth", 1e-6))
        )
        mask = sampled_valid & inside.detach() & target_valid & depth_consistent
        mask &= torch.isfinite(target_points.detach()).all(dim=0)
        mask &= torch.isfinite(target_normals.detach()).all(dim=0)
        mask &= torch.linalg.vector_norm(target_normals.detach(), dim=0) > 0.5
        count = int(mask.sum().item())
        if count < min_correspondences:
            continue
        residual = ((transformed - target_points) * target_normals).sum(dim=0) / depth_scale
        geometry_loss = masked_huber_mean(residual, mask, config.get("huber_delta", 0.02))
        geometry_losses.append(geometry_loss)
        if photo_weight > 0:
            target_color = _sample(reference["rgb"].detach(), grid)
            photo_loss = masked_huber_mean(
                target_color - source_color,
                mask.unsqueeze(0),
                config.get("photometric_huber_delta", 0.1),
            )
        else:
            photo_loss = zero
        photo_losses.append(photo_loss)
        stats["valid_correspondences"] += count
        stats["active_references"] += 1
    if not geometry_losses:
        return zero, stats
    geometry_loss = torch.stack(geometry_losses).mean()
    photo_loss = torch.stack(photo_losses).mean()
    stats["point_to_plane"] = float(geometry_loss.detach())
    stats["photometric"] = float(photo_loss.detach())
    total = float(config.get("point_to_plane_weight", 1.0)) * geometry_loss
    total = total + photo_weight * photo_loss
    return total, stats
