"""Sparse RGB-D camera tracking with measured image correspondences.

Inputs use RGB images in [0, 1], undistorted pixel coordinates, metric depth,
and world-to-camera transforms. Reference poses and metric landmarks stay fixed.
Only NumPy and OpenCV are required; neither dataset optical flow nor ground-truth
poses are read. PnP RANSAC supplies robustness; its subsequent LM refinement is
ordinary least squares on the selected inliers, not a robust LM implementation.
"""

import cv2
import numpy as np


_DEFAULTS = {
    "min_inliers": 30,
    "min_inlier_ratio": 0.5,
    "ransac_reprojection_error": 2.0,
    "ransac_iterations": 150,
    "ransac_confidence": 0.999,
    "max_median_reprojection_error": 1.0,
    "grid_rows": 4,
    "grid_cols": 6,
    "min_spatial_cells": 6,
    "min_hessian_eigenvalue": 1e-5,
    "max_hessian_condition": 1e6,
    "max_depth_relative_error": 0.1,
    "depth_edge_relative_threshold": 0.05,
    "min_depth": 1e-8,
    "max_rotation_correction_deg": 15.0,
    "max_translation_correction_ratio": 0.2,
    "max_cached_references": 8,
    "max_corners_per_reference": 600,
    "max_matches_per_reference": 400,
    "quality_level": 0.01,
    "min_distance": 5.0,
    "lk_window_size": 21,
    "lk_max_level": 3,
    "lk_retry_lower_levels": True,
    "lk_max_error": 30.0,
    "fb_threshold": 1.0,
    "specular_threshold": 0.98,
    "dark_threshold": 0.02,
    "dedup_pixel_radius": 2.0,
    "refine_iterations": 30,
}


def _settings(config):
    result = dict(_DEFAULTS)
    if config:
        result.update(config)
    return result


def _empty_result(initial_w2c, stats, reason):
    stats["reason"] = reason
    return {
        "accepted": False,
        "w2c": np.array(initial_w2c, copy=True),
        "points_world": np.empty((0, 3), dtype=np.float64),
        "pixels": np.empty((0, 2), dtype=np.float64),
        "stats": stats,
    }


def _initial_stats(reference_ids=None):
    ids = [] if reference_ids is None else np.asarray(reference_ids).reshape(-1).tolist()
    return {
        "reason": "not_estimated",
        "inliers": 0,
        "matches": 0,
        "input_matches": 0,
        "inlier_ratio": 0.0,
        "median_reprojection_error": None,
        "reference_ids": sorted(set(int(value) for value in ids)),
        "spatial_cells": 0,
        "hessian_min_eigenvalue": None,
        "hessian_condition": None,
    }


def _depth_reliability(depth, config):
    depth = np.asarray(depth, dtype=np.float64)
    valid = np.isfinite(depth) & (depth > config["min_depth"])
    if config.get("max_depth") is not None:
        valid &= depth < config["max_depth"]
    safe = np.where(valid, depth, 0.0)
    reliable = valid.copy()
    threshold = float(config["depth_edge_relative_threshold"])
    # Four-neighbour consistency rejects depth discontinuities and depth holes.
    # The image boundary cannot provide the complete neighbourhood.
    if min(depth.shape) < 3:
        return np.zeros_like(valid)
    center = safe[1:-1, 1:-1]
    interior = reliable[1:-1, 1:-1]
    for neighbor, neighbor_valid in (
        (safe[1:-1, :-2], valid[1:-1, :-2]),
        (safe[1:-1, 2:], valid[1:-1, 2:]),
        (safe[:-2, 1:-1], valid[:-2, 1:-1]),
        (safe[2:, 1:-1], valid[2:, 1:-1]),
    ):
        interior &= neighbor_valid
        interior &= np.abs(neighbor - center) <= threshold * np.maximum(center, config["min_depth"])
    reliable[[0, -1], :] = False
    reliable[:, [0, -1]] = False
    return reliable


def _image_observation(color, depth, config):
    color = np.asarray(color)
    depth = np.asarray(depth, dtype=np.float64)
    if depth.ndim != 2 or color.shape != (*depth.shape, 3):
        raise ValueError("RGB must be H x W x 3 and depth must be matching H x W")
    finite_color = np.isfinite(color).all(axis=2)
    safe_color = np.nan_to_num(color, nan=0.0, posinf=1.0, neginf=0.0)
    reliable = _depth_reliability(depth, config)
    reliable &= finite_color
    reliable &= safe_color.max(axis=2) < float(config["specular_threshold"])
    reliable &= safe_color.max(axis=2) > float(config["dark_threshold"])
    gray = cv2.cvtColor(
        np.ascontiguousarray(np.rint(np.clip(safe_color, 0.0, 1.0) * 255.0), dtype=np.uint8),
        cv2.COLOR_RGB2GRAY,
    )
    return gray, reliable


def _sample_depth(depth, pixels, reliable):
    """Bilinear depth; all four contributors must be reliable observations."""
    depth = np.asarray(depth, dtype=np.float64)
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    height, width = depth.shape
    result = np.zeros(len(pixels), dtype=np.float64)
    valid = np.isfinite(pixels).all(axis=1)
    valid &= (pixels[:, 0] >= 0) & (pixels[:, 0] < width - 1)
    valid &= (pixels[:, 1] >= 0) & (pixels[:, 1] < height - 1)
    indices = np.flatnonzero(valid)
    if not len(indices):
        return result, valid
    xy = pixels[indices]
    x0, y0 = np.floor(xy).astype(np.int64).T
    reliable_sample = reliable[y0, x0] & reliable[y0, x0 + 1]
    reliable_sample &= reliable[y0 + 1, x0] & reliable[y0 + 1, x0 + 1]
    valid[indices] &= reliable_sample
    indices = indices[reliable_sample]
    if len(indices):
        xy = pixels[indices]
        x0, y0 = np.floor(xy).astype(np.int64).T
        dx, dy = (xy - np.floor(xy)).T
        result[indices] = (
            depth[y0, x0] * (1 - dx) * (1 - dy)
            + depth[y0, x0 + 1] * dx * (1 - dy)
            + depth[y0 + 1, x0] * (1 - dx) * dy
            + depth[y0 + 1, x0 + 1] * dx * dy
        )
    return result, valid


def _deduplicate_pixels(pixels, radius, quality=None):
    """Keep one observation in each radius neighbourhood, including across refs."""
    if len(pixels) == 0:
        return np.empty(0, dtype=np.int64)
    if radius <= 0:
        # Exact duplicates must never inflate the count, even with radius zero.
        _, selected = np.unique(pixels, axis=0, return_index=True)
        return np.sort(selected)
    order = np.arange(len(pixels)) if quality is None else np.argsort(quality, kind="stable")
    buckets, selected = {}, []
    radius_squared = radius * radius
    for index in order:
        point = pixels[index]
        cell = tuple(np.floor(point / radius).astype(np.int64))
        duplicate = False
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for other in buckets.get((cell[0] + dx, cell[1] + dy), ()):
                    if np.sum((point - pixels[other]) ** 2) <= radius_squared:
                        duplicate = True
                        break
                if duplicate:
                    break
            if duplicate:
                break
        if not duplicate:
            selected.append(int(index))
            buckets.setdefault(cell, []).append(int(index))
    return np.asarray(selected, dtype=np.int64)


def _grid_coverage(pixels, image_shape, config):
    if not len(pixels):
        return 0
    height, width = image_shape[:2]
    rows, cols = max(1, int(config["grid_rows"])), max(1, int(config["grid_cols"]))
    gx = np.clip((pixels[:, 0] * cols / width).astype(np.int64), 0, cols - 1)
    gy = np.clip((pixels[:, 1] * rows / height).astype(np.int64), 0, rows - 1)
    return int(len(np.unique(gy * cols + gx)))


def _camera_points(points_world, w2c):
    return points_world @ w2c[:3, :3].T + w2c[:3, 3]


def _pose_from_vectors(rvec, tvec):
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = cv2.Rodrigues(rvec)[0]
    pose[:3, 3] = np.asarray(tvec).reshape(3)
    return pose


def _reprojection(points_world, pixels, intrinsics, w2c, min_depth):
    camera = _camera_points(points_world, w2c)
    homogeneous = camera @ intrinsics.T
    positive = np.isfinite(camera).all(axis=1) & (camera[:, 2] > min_depth)
    positive &= np.abs(homogeneous[:, 2]) > min_depth
    projected = np.full_like(pixels, np.nan)
    projected[positive] = homogeneous[positive, :2] / homogeneous[positive, 2:]
    residuals = np.full(len(pixels), np.inf)
    residuals[positive] = np.linalg.norm(projected[positive] - pixels[positive], axis=1)
    return residuals, camera, positive


def _pose_conditioning(camera_points, intrinsics):
    """Column-normalized local SE(3) information, invariant to world origin.

    Left increments give dX/dxi = [-[X]_cross | I] in the *camera* frame. Column
    normalization removes the numerical dependence on the chosen depth units.
    """
    count = len(camera_points)
    homogeneous = camera_points @ intrinsics.T
    z = homogeneous[:, 2]
    projection_jacobian = np.empty((count, 2, 3), dtype=np.float64)
    for component in range(2):
        projection_jacobian[:, component] = (
            intrinsics[component][None, :] * z[:, None]
            - homogeneous[:, component, None] * intrinsics[2][None, :]
        ) / (z[:, None] ** 2)
    x, y, depth = camera_points.T
    minus_cross = np.zeros((count, 3, 3), dtype=np.float64)
    minus_cross[:, 0, 1], minus_cross[:, 0, 2] = depth, -y
    minus_cross[:, 1, 0], minus_cross[:, 1, 2] = -depth, x
    minus_cross[:, 2, 0], minus_cross[:, 2, 1] = y, -x
    motion_jacobian = np.concatenate(
        (minus_cross, np.broadcast_to(np.eye(3), (count, 3, 3))), axis=2
    )
    jacobian = (projection_jacobian @ motion_jacobian).reshape(-1, 6)
    column_norms = np.linalg.norm(jacobian, axis=0)
    if not np.isfinite(column_norms).all() or np.any(column_norms <= np.finfo(float).tiny):
        return 0.0, None
    jacobian /= column_norms[None, :]
    eigenvalues = np.linalg.eigvalsh(jacobian.T @ jacobian)
    smallest = float(max(0.0, eigenvalues[0]))
    condition = float(eigenvalues[-1] / smallest) if smallest > 0 else None
    if condition is not None and not np.isfinite(condition):
        condition = None
    return smallest, condition


def estimate_pose_from_correspondences(
    points_world, pixels, intrinsics, initial_w2c, config=None,
    current_depth=None, image_shape=None, reference_ids=None,
):
    """Estimate and validate absolute w2c from fixed world points and image pixels.

    ``reference_ids`` may contain one id per correspondence or the unique source
    reference ids. Supplying ``image_shape=(H, W)`` gives the exact coverage gate;
    otherwise current depth or the calibrated principal point determines it.
    Current depth only rejects inconsistent correspondences; no scale is fitted.
    Any failed support, conditioning or motion gate returns the supplied pose and
    empty inlier arrays. Returned arrays are copies suitable for frozen anchors.
    """
    config = _settings(config)
    stats = _initial_stats(reference_ids)
    initial = np.asarray(initial_w2c, dtype=np.float64)
    fallback = lambda reason: _empty_result(initial_w2c, stats, reason)
    try:
        points = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        intrinsics = np.asarray(intrinsics, dtype=np.float64)
        stats["input_matches"] = int(len(points))
        if len(points) != len(pixels) or initial.shape != (4, 4) or intrinsics.shape != (3, 3):
            return fallback("invalid_input")
        if not np.isfinite(initial).all() or not np.isfinite(intrinsics).all():
            return fallback("nonfinite_calibration_or_pose")
        if abs(np.linalg.det(intrinsics)) < np.finfo(float).tiny:
            return fallback("singular_intrinsics")
        if not np.allclose(initial[:3, :3].T @ initial[:3, :3], np.eye(3), atol=1e-3):
            return fallback("invalid_initial_rotation")
        if np.linalg.det(initial[:3, :3]) <= 0:
            return fallback("invalid_initial_rotation")
        if current_depth is not None:
            current_depth = np.asarray(current_depth, dtype=np.float64)
            if current_depth.ndim != 2:
                return fallback("invalid_depth_shape")
            if image_shape is None:
                image_shape = current_depth.shape
        if image_shape is None:
            image_shape = (max(2, int(round(2 * intrinsics[1, 2] + 1))),
                           max(2, int(round(2 * intrinsics[0, 2] + 1))))
        height, width = int(image_shape[0]), int(image_shape[1])
        if height < 2 or width < 2:
            return fallback("invalid_image_shape")
        image_shape = (height, width)
        if current_depth is not None and current_depth.shape != image_shape:
            return fallback("depth_image_shape_mismatch")
        source_ids = None
        if reference_ids is not None and len(np.asarray(reference_ids).reshape(-1)) == len(points):
            source_ids = np.asarray(reference_ids, dtype=np.int64).reshape(-1)
        valid = np.isfinite(points).all(axis=1) & np.isfinite(pixels).all(axis=1)
        valid &= (pixels[:, 0] >= 0) & (pixels[:, 0] < width)
        valid &= (pixels[:, 1] >= 0) & (pixels[:, 1] < height)
        points, pixels = points[valid], pixels[valid]
        if source_ids is not None:
            source_ids = source_ids[valid]
        unique = _deduplicate_pixels(pixels, float(config["dedup_pixel_radius"]))
        points, pixels = np.ascontiguousarray(points[unique]), np.ascontiguousarray(pixels[unique])
        if source_ids is not None:
            source_ids = source_ids[unique]
        stats["matches"] = int(len(points))
        minimum = max(6, int(config["min_inliers"]))
        if len(points) < minimum:
            return fallback("insufficient_matches")
        stats["spatial_cells"] = _grid_coverage(pixels, image_shape, config)
        if stats["spatial_cells"] < int(config["min_spatial_cells"]):
            return fallback("insufficient_spatial_coverage")
        depth_observed, depth_valid = None, None
        if current_depth is not None:
            depth_observed, depth_valid = _sample_depth(
                current_depth, pixels, _depth_reliability(current_depth, config)
            )
        success, rvec, tvec, ransac_inliers = cv2.solvePnPRansac(
            points, pixels, intrinsics, None,
            iterationsCount=int(config["ransac_iterations"]),
            reprojectionError=float(config["ransac_reprojection_error"]),
            confidence=float(config["ransac_confidence"]),
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not success or ransac_inliers is None or rvec is None or tvec is None:
            return fallback("ransac_failed")
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            return fallback("nonfinite_pose")
        stats["ransac_inliers"] = int(len(ransac_inliers))
        candidate = _pose_from_vectors(rvec, tvec)

        def evaluate(pose):
            residuals, camera, positive = _reprojection(points, pixels, intrinsics, pose, config["min_depth"])
            inliers = positive & (residuals <= float(config["ransac_reprojection_error"]))
            if depth_observed is not None:
                depth_consistent = depth_valid & (
                    np.abs(camera[:, 2] - depth_observed)
                    <= float(config["max_depth_relative_error"]) * depth_observed
                )
                inliers &= depth_consistent
            return inliers, residuals, camera

        mask, residuals, camera = evaluate(candidate)
        ransac_mask = np.zeros(len(points), dtype=bool)
        ransac_mask[np.asarray(ransac_inliers).reshape(-1)] = True
        mask &= ransac_mask
        stats["depth_consistent_matches"] = int(mask.sum())
        if int(mask.sum()) < minimum:
            return fallback("insufficient_depth_support" if current_depth is not None else "insufficient_inliers")
        if float(mask.mean()) < float(config["min_inlier_ratio"]):
            return fallback("low_inlier_ratio")
        # Two least-squares refinements with support re-evaluation between them.
        # Robustness comes from RANSAC plus geometric/reprojection rejection.
        for _ in range(2):
            if int(mask.sum()) < minimum:
                break
            rvec, tvec = cv2.solvePnPRefineLM(
                np.ascontiguousarray(points[mask]), np.ascontiguousarray(pixels[mask]),
                intrinsics, None, rvec, tvec,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,
                          int(config["refine_iterations"]), 1e-8),
            )
            candidate = _pose_from_vectors(rvec, tvec)
            mask, residuals, camera = evaluate(candidate)
        count = int(mask.sum())
        stats["inliers"] = count
        stats["inlier_ratio"] = float(count / len(points))
        stats["spatial_cells"] = _grid_coverage(pixels[mask], image_shape, config)
        if source_ids is not None:
            stats["reference_ids"] = sorted(set(int(value) for value in source_ids[mask]))
        if count < minimum:
            return fallback("insufficient_final_inliers")
        if stats["inlier_ratio"] < float(config["min_inlier_ratio"]):
            return fallback("low_final_inlier_ratio")
        if stats["spatial_cells"] < int(config["min_spatial_cells"]):
            return fallback("insufficient_final_spatial_coverage")
        median_error = float(np.median(residuals[mask]))
        stats["median_reprojection_error"] = median_error
        initial_residuals, _, _ = _reprojection(points[mask], pixels[mask], intrinsics, initial, config["min_depth"])
        initial_error = float(np.median(initial_residuals))
        stats["initial_median_reprojection_error"] = initial_error if np.isfinite(initial_error) else None
        if not np.isfinite(median_error) or median_error > float(config["max_median_reprojection_error"]):
            return fallback("high_reprojection_error")
        smallest, condition = _pose_conditioning(camera[mask], intrinsics)
        stats["hessian_min_eigenvalue"] = smallest
        stats["hessian_condition"] = condition
        if (smallest < float(config["min_hessian_eigenvalue"]) or condition is None
                or not np.isfinite(condition) or condition > float(config["max_hessian_condition"])):
            return fallback("ill_conditioned_pose")
        relative_rotation = candidate[:3, :3] @ initial[:3, :3].T
        rotation_deg = float(np.degrees(np.arccos(np.clip((np.trace(relative_rotation) - 1) / 2, -1, 1))))
        initial_center = -initial[:3, :3].T @ initial[:3, 3]
        candidate_center = -candidate[:3, :3].T @ candidate[:3, 3]
        depth_scale = float(np.median(depth_observed[mask] if depth_observed is not None else camera[mask, 2]))
        translation_ratio = float(np.linalg.norm(candidate_center - initial_center) / depth_scale)
        stats["correction_rotation_deg"] = rotation_deg
        stats["correction_translation_ratio"] = translation_ratio
        stats["observed_depth_scale"] = depth_scale
        if rotation_deg > float(config["max_rotation_correction_deg"]):
            return fallback("rotation_correction_too_large")
        if not np.isfinite(translation_ratio) or translation_ratio > float(config["max_translation_correction_ratio"]):
            return fallback("translation_correction_too_large")
        stats["reason"] = "accepted"
        return {
            "accepted": True,
            "w2c": candidate.copy(),
            "points_world": points[mask].copy(),
            "pixels": pixels[mask].copy(),
            "stats": stats,
        }
    except (cv2.error, ValueError, TypeError, np.linalg.LinAlgError, OverflowError) as error:
        stats["error_type"] = type(error).__name__
        return fallback("estimation_failed")


class FeaturePoseTracker:
    """Bounded reference cache and forward/backward measured-image KLT matching.

    A reference id identifies immutable RGB-D measurements. Its supplied w2c is
    read afresh every call, so updated estimates never use a stale cached pose.
    Only the first ``max_cached_references`` supplied references are used.
    """

    def __init__(self, config=None):
        self.config = _settings(config)
        self._cache = {}

    def _prepare_reference(self, reference):
        gray, reliable = _image_observation(reference["color"], reference["depth"], self.config)
        height, width = gray.shape
        rows, cols = max(1, int(self.config["grid_rows"])), max(1, int(self.config["grid_cols"]))
        capacity = max(1, int(self.config["max_corners_per_reference"]))
        per_cell = max(1, int(np.ceil(capacity / (rows * cols))))
        corners = []
        for row in range(rows):
            y0, y1 = row * height // rows, (row + 1) * height // rows
            for col in range(cols):
                x0, x1 = col * width // cols, (col + 1) * width // cols
                if y1 - y0 < 3 or x1 - x0 < 3:
                    continue
                detected = cv2.goodFeaturesToTrack(
                    np.ascontiguousarray(gray[y0:y1, x0:x1]), maxCorners=per_cell,
                    qualityLevel=float(self.config["quality_level"]),
                    minDistance=float(self.config["min_distance"]),
                    mask=np.ascontiguousarray(reliable[y0:y1, x0:x1].astype(np.uint8) * 255),
                    blockSize=3,
                )
                if detected is not None:
                    corners.append(detected.reshape(-1, 2) + np.array([x0, y0], dtype=np.float32))
        corners = np.concatenate(corners) if corners else np.empty((0, 2), dtype=np.float32)
        # Uniform subsampling preserves grid coverage if capacity does not
        # divide the number of cells exactly.
        if len(corners) > capacity:
            indices = np.linspace(0, len(corners) - 1, capacity).astype(np.int64)
            corners = corners[indices]
        depth = np.asarray(reference["depth"], dtype=np.float64).copy()
        depths, valid = _sample_depth(depth, corners, reliable)
        return {
            "gray": gray,
            "corners": np.ascontiguousarray(corners[valid], dtype=np.float32),
            "corner_depths": depths[valid].copy(),
            "depth": depth,
            "reliable": reliable,
        }

    def _match_reference(self, cached, gray, current_depth, reliable):
        """Bidirectional LK, retrying finer pyramids if coarse occlusion dominates.

        A large occluder can contaminate most of a coarse pyramid while enough
        fine-scale texture remains visible. Retrying changes only the pyramid
        initialization: the same FB, intensity, depth and downstream PnP gates
        still apply. Lower levels are tried only when independent tracks are
        fewer than the minimum pose support.
        """
        config = self.config
        corners = cached["corners"]
        window = max(3, int(config["lk_window_size"]))
        if window % 2 == 0:
            window += 1
        max_level = max(0, int(config["lk_max_level"]))
        levels = range(max_level, -1, -1) if config["lk_retry_lower_levels"] else [max_level]
        best = (np.empty(0, dtype=np.int64), np.empty(0), np.empty((0, 2)), max_level)
        for level in levels:
            lk_parameters = dict(
                winSize=(window, window), maxLevel=level,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
            )
            forward, forward_status, forward_error = cv2.calcOpticalFlowPyrLK(
                cached["gray"], gray, corners.reshape(-1, 1, 2), None, **lk_parameters
            )
            if forward is None or forward_status is None or forward_error is None:
                continue
            forward = forward.reshape(-1, 2)
            forward_error = forward_error.reshape(-1)
            valid = forward_status.reshape(-1).astype(bool) & np.isfinite(forward).all(axis=1)
            valid &= np.isfinite(forward_error) & (forward_error <= float(config["lk_max_error"]))
            _, current_valid = _sample_depth(current_depth, forward, reliable)
            indices = np.flatnonzero(valid & current_valid)
            if not len(indices):
                continue
            backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, cached["gray"], np.ascontiguousarray(forward[indices, None, :]),
                None, **lk_parameters
            )
            if backward is None or backward_status is None:
                continue
            backward = backward.reshape(-1, 2)
            fb_error = np.linalg.norm(backward - corners[indices], axis=1)
            good = backward_status.reshape(-1).astype(bool) & np.isfinite(backward).all(axis=1)
            good &= np.isfinite(fb_error) & (fb_error < float(config["fb_threshold"]))
            indices, fb_error = indices[good], fb_error[good]
            if len(indices) > len(best[0]):
                quality = fb_error + 0.01 * forward_error[indices]
                best = (indices, quality, forward[indices].astype(np.float64), level)
            if len(indices) >= max(6, int(config["min_inliers"])):
                break
        return best

    def track(self, current_color, current_depth, intrinsics, initial_w2c, references):
        """Return a validated PnP pose, or the exact supplied fallback pose."""
        config = self.config
        reference_map = {}
        capacity = max(1, int(config["max_cached_references"]))
        for reference in references:
            reference_id = int(reference["id"])
            if reference_id not in reference_map:
                reference_map[reference_id] = reference
            if len(reference_map) >= capacity:
                break
        self._cache = {key: value for key, value in self._cache.items() if key in reference_map}
        stats = _initial_stats(list(reference_map))
        stats.update(detected_features=0, klt_matches=0, tracked_references=0, lk_pyramid_levels={})
        try:
            current_depth = np.asarray(current_depth, dtype=np.float64)
            gray, reliable = _image_observation(current_color, current_depth, config)
        except (cv2.error, ValueError, TypeError) as error:
            stats["error_type"] = type(error).__name__
            return _empty_result(initial_w2c, stats, "invalid_current_observation")
        if not reference_map:
            return _empty_result(initial_w2c, stats, "no_references")
        all_points, all_pixels, all_quality, all_ids = [], [], [], []
        for reference_id, reference in reference_map.items():
            try:
                if reference_id not in self._cache:
                    self._cache[reference_id] = self._prepare_reference(reference)
                cached = self._cache[reference_id]
                corners = cached["corners"]
                stats["detected_features"] += int(len(corners))
                if not len(corners) or cached["gray"].shape != gray.shape:
                    continue
                indices, quality, matched_pixels, pyramid_level = self._match_reference(
                    cached, gray, current_depth, reliable
                )
                stats["lk_pyramid_levels"][str(reference_id)] = int(pyramid_level)
                if not len(indices):
                    continue
                cap = max(1, int(config["max_matches_per_reference"]))
                chosen = np.argsort(quality, kind="stable")[:cap]
                indices, quality, matched_pixels = indices[chosen], quality[chosen], matched_pixels[chosen]
                pixel_homogeneous = np.column_stack((corners[indices], np.ones(len(indices))))
                reference_intrinsics = np.asarray(reference["intrinsics"], dtype=np.float64)
                reference_pose = np.asarray(reference["w2c"], dtype=np.float64)
                if (reference_intrinsics.shape != (3, 3) or reference_pose.shape != (4, 4)
                        or not np.isfinite(reference_intrinsics).all() or not np.isfinite(reference_pose).all()):
                    continue
                camera_points = np.linalg.solve(reference_intrinsics, pixel_homogeneous.T).T
                camera_points *= cached["corner_depths"][indices, None]
                world_points = (camera_points - reference_pose[:3, 3]) @ reference_pose[:3, :3]
                all_points.append(world_points)
                all_pixels.append(matched_pixels)
                all_quality.append(quality)
                all_ids.append(np.full(len(indices), reference_id, dtype=np.int64))
                stats["klt_matches"] += int(len(indices))
                stats["tracked_references"] += 1
            except (cv2.error, ValueError, TypeError, np.linalg.LinAlgError):
                # A corrupt or textureless reference must not stop other views.
                continue
        if not all_points:
            return _empty_result(initial_w2c, stats, "no_valid_tracks")
        points, pixels = np.concatenate(all_points), np.concatenate(all_pixels)
        quality, source_ids = np.concatenate(all_quality), np.concatenate(all_ids)
        unique = _deduplicate_pixels(pixels, float(config["dedup_pixel_radius"]), quality)
        result = estimate_pose_from_correspondences(
            points[unique], pixels[unique], intrinsics, initial_w2c, config,
            current_depth=current_depth, image_shape=gray.shape, reference_ids=source_ids[unique],
        )
        result["stats"].update(
            detected_features=stats["detected_features"], klt_matches=stats["klt_matches"],
            tracked_references=stats["tracked_references"], cached_references=len(self._cache),
            lk_pyramid_levels=stats["lk_pyramid_levels"],
        )
        return result
