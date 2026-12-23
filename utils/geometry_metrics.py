"""CPU geometry evaluation; all public distances and point coordinates are in mm.

No SLAM, torch, LPIPS, or Open3D imports are needed for these functions.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def transform_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def validate_poses(poses, name="poses"):
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.isfinite(poses).all():
        raise ValueError(f"{name}: expected finite N x 4 x 4 matrices")
    if not np.allclose(poses[:, 3], [0, 0, 0, 1], atol=1e-4):
        raise ValueError(f"{name}: invalid last row; check pose layout / transpose")
    rot = poses[:, :3, :3]
    if not np.allclose(rot @ rot.transpose(0, 2, 1), np.eye(3), atol=2e-3):
        raise ValueError(f"{name}: rotations are not orthogonal")
    if not np.allclose(np.linalg.det(rot), 1, atol=2e-3):
        raise ValueError(f"{name}: rotations must have determinant +1")
    return poses


def load_c3vd_poses(path, layout="endogmap"):
    """EndoGMap's loader transposes each comma-separated 4x4 pose."""
    poses = np.loadtxt(path, delimiter=",", ndmin=2).reshape(-1, 4, 4)
    if layout == "endogmap":
        poses = poses.transpose(0, 2, 1)
    return validate_poses(poses, str(path))


def select_frame_ids(total, split="train", start=0, end=-1, stride=1):
    """Reproduce C3VDDataset, including its split-before-start behavior."""
    if start < 0 or stride < 1 or (end != -1 and end <= start):
        raise ValueError("Require start >= 0, stride >= 1, end > start (or -1)")
    end = total if end == -1 else min(end, total)
    ids = np.arange(end)
    held_out = set(range(start + 7, end, 8))
    if split == "train":
        ids = np.array([i for i in ids if i not in held_out], dtype=int)[start::stride]
    elif split == "test":
        # The current dataset's test branch does not apply start/stride again.
        ids = np.array(sorted(held_out), dtype=int)
    else:
        ids = ids[start::stride]
    return ids


def unpack_trajectories(params, raw_c2w, frame_ids, unit_mm=1.0):
    trans = np.asarray(params["cam_trans"], dtype=np.float64)
    quat = np.asarray(params["cam_unnorm_rots"], dtype=np.float64)
    if trans.ndim != 3 or trans.shape[:2] != (1, 3):
        raise ValueError("Expected cam_trans shape (1, 3, T)")
    n = trans.shape[-1]
    if quat.shape != (1, 4, n) or len(frame_ids) < n:
        raise ValueError("Camera count / selected frame count mismatch")
    frame_ids = np.asarray(frame_ids[:n], dtype=int)
    if len(frame_ids) == 0 or np.any(np.diff(frame_ids) <= 0):
        raise ValueError("Frame IDs must be nonempty, unique, and increasing")
    if frame_ids[0] < 0 or frame_ids[-1] >= len(raw_c2w):
        raise ValueError("Frame IDs outside pose.txt")
    gt_c2w = np.linalg.inv(raw_c2w[frame_ids[0]]) @ raw_c2w[frame_ids]
    gt_c2w = validate_poses(gt_c2w, "relative GT c2w")
    if "gt_w2c_all_frames" in params:
        saved = np.asarray(params["gt_w2c_all_frames"])
        if saved.shape != gt_c2w.shape or not np.allclose(
                saved, np.linalg.inv(gt_c2w), atol=2e-3, rtol=2e-4):
            raise ValueError("GT poses do not match params.npz. Check split/start/end/stride, "
                             "pose layout, and --frame-ids; evaluation stopped to avoid mispairing.")
    q = quat[0].T
    if not np.isfinite(q).all() or np.any(np.linalg.norm(q, axis=1) < 1e-12):
        raise ValueError("Invalid camera quaternion")
    est_w2c = np.tile(np.eye(4), (n, 1, 1))
    # EndoGMap stores scalar-first (w,x,y,z), scipy expects (x,y,z,w).
    est_w2c[:, :3, :3] = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    est_w2c[:, :3, 3] = trans[0].T
    est_c2w = np.linalg.inv(validate_poses(est_w2c, "estimated w2c"))
    gt_c2w[:, :3, 3] *= unit_mm
    est_c2w[:, :3, 3] *= unit_mm
    return frame_ids, gt_c2w, est_c2w


def rigid_alignment(est_c2w, gt_c2w, mode="first"):
    """One rigid transform for the WHOLE map; never fit scale or local ICP."""
    if mode == "none":
        return np.eye(4)
    if mode == "first":
        return gt_c2w[0] @ np.linalg.inv(est_c2w[0])
    source, target = est_c2w[:, :3, 3], gt_c2w[:, :3, 3]
    src, dst = source - source.mean(0), target - target.mean(0)
    if np.linalg.matrix_rank(src, tol=1e-6) < 2 or np.linalg.matrix_rank(dst, tol=1e-6) < 2:
        raise ValueError("SE3 center alignment is degenerate; use --alignment first")
    u, _, vt = np.linalg.svd(src.T @ dst)
    rotation = vt.T @ np.diag([1, 1, np.linalg.det(vt.T @ u.T)]) @ u.T
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = target.mean(0) - rotation @ source.mean(0)
    return out


def depth_to_cloud(depth_mm, intrinsics, c2w_mm, pixel_stride=2, max_depth_mm=100.,
                   normal_edge_relative=0.05):
    """Backproject z-depth. Invalid normals never remove otherwise valid points."""
    depth = np.asarray(depth_mm, dtype=np.float64)
    h, w = depth.shape
    yy, xx = np.indices((h, w))
    xyz = np.stack(((xx - intrinsics[0, 2]) / intrinsics[0, 0] * depth,
                    (yy - intrinsics[1, 2]) / intrinsics[1, 1] * depth, depth), -1)
    valid = np.isfinite(depth) & (depth > 0) & (depth < max_depth_mm)
    normals = np.zeros_like(xyz)
    dx = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    dy = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
    cross = np.cross(dx, dy)
    norm = np.linalg.norm(cross, axis=-1)
    center = depth[1:-1, 1:-1]
    normal_valid = valid[1:-1, 1:-1].copy()
    for region in (valid[1:-1, 2:], valid[1:-1, :-2], valid[2:, 1:-1], valid[:-2, 1:-1]):
        normal_valid &= region
    for neighbor in (depth[1:-1, 2:], depth[1:-1, :-2], depth[2:, 1:-1], depth[:-2, 1:-1]):
        normal_valid &= np.abs(neighbor - center) <= normal_edge_relative * center
    normal_valid &= norm > 1e-12
    cross[normal_valid] /= norm[normal_valid, None]
    cross[~normal_valid] = 0
    # Orient toward camera, then transform by c2w rotation only.
    cross[np.sum(cross * xyz[1:-1, 1:-1], axis=-1) > 0] *= -1
    normals[1:-1, 1:-1] = cross
    sample = (slice(None, None, pixel_stride), slice(None, None, pixel_stride))
    keep = valid[sample]
    points = transform_points(xyz[sample][keep], c2w_mm)
    return points, normals[sample][keep] @ c2w_mm[:3, :3].T


class VoxelFusion:
    """Incremental centroid fusion, avoiding storage of every frame's point cloud."""
    def __init__(self, voxel_mm):
        if voxel_mm <= 0:
            raise ValueError("voxel_mm must be positive")
        self.voxel_mm = voxel_mm
        self.keys = np.empty((0, 3), dtype=np.int64)
        self.sums = np.empty((0, 3), dtype=float)
        self.normal_sums = np.empty((0, 3), dtype=float)
        self.counts = np.empty(0, dtype=float)

    def add(self, points, normals):
        if not len(points):
            return
        keys = np.floor(points / self.voxel_mm).astype(np.int64)
        keys = np.concatenate((self.keys, keys))
        unique, inv = np.unique(keys, axis=0, return_inverse=True)
        count = len(unique)
        sums = np.concatenate((self.sums, points))
        nsums = np.concatenate((self.normal_sums, normals))
        self.sums = np.column_stack([np.bincount(inv, weights=sums[:, i], minlength=count) for i in range(3)])
        self.normal_sums = np.column_stack([np.bincount(inv, weights=nsums[:, i], minlength=count) for i in range(3)])
        self.counts = np.bincount(inv, weights=np.concatenate((self.counts, np.ones(len(points)))), minlength=count)
        self.keys = unique

    def finish(self, max_points, seed=0):
        points = self.sums / self.counts[:, None]
        normals = self.normal_sums.copy()
        norm = np.linalg.norm(normals, axis=1)
        normals /= np.maximum(norm[:, None], 1e-12)
        if len(points) > max_points:
            ids = np.sort(np.random.default_rng(seed).choice(len(points), max_points, replace=False))
            points, normals = points[ids], normals[ids]
        return points, normals


def sample_obj_surface(path, count, seed=0, observed_only=False):
    """Area-weighted triangle samples; C3VD vt index 1 denotes observed faces.

    Triangulates polygons by a fan. Does not sample mesh vertices (density biased).
    """
    vertices, faces = [], []
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(x) for x in fields[1:4]])
            elif fields[0] == "f":
                items = [item.split("/") for item in fields[1:]]
                indices = [int(item[0]) - 1 if int(item[0]) > 0 else len(vertices) + int(item[0]) for item in items]
                covered = all(len(item) > 1 and item[1] == "1" for item in items)
                if not observed_only or covered:
                    faces.extend([[indices[0], indices[i], indices[i + 1]] for i in range(1, len(indices) - 1)])
    if not faces:
        raise ValueError(f"{path}: no usable faces (for C3VD observed scope require f v/1 entries)")
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    if np.any(faces < 0) or np.any(faces >= len(vertices)) or not np.isfinite(vertices).all():
        raise ValueError(f"{path}: invalid vertices or face indices")
    triangles = vertices[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    keep = double_area > 1e-12
    triangles, cross, double_area = triangles[keep], cross[keep], double_area[keep]
    if not len(triangles):
        raise ValueError(f"{path}: all triangles have zero area")
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(triangles), size=count, p=double_area / double_area.sum())
    uv = rng.random((count, 2))
    uv[uv.sum(1) > 1] = 1 - uv[uv.sum(1) > 1]
    tri = triangles[ids]
    points = tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
    normals = cross[ids] / double_area[ids, None]
    metadata = {"triangles": len(triangles), "surface_area_mesh_units_squared": float(double_area.sum() / 2),
                "scope": "observed_vt1" if observed_only else "full", "sample_count": count}
    return points, normals, metadata


def _validate_cloud(points, normals, name):
    if points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape:
        raise ValueError(f"{name}: expected points/normals shape N x 3")
    if not len(points) or not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise ValueError(f"{name}: empty or nonfinite cloud")


def surface_metrics(pred, gt, pred_normals, gt_normals, thresholds_mm=(1., 2., 5.)):
    """Symmetric point-sampled distances. L1 is the HALF-SUM of directed means."""
    _validate_cloud(pred, pred_normals, "pred")
    _validate_cloud(gt, gt_normals, "gt")
    dp, ip = cKDTree(gt).query(pred, workers=-1)
    dg, ig = cKDTree(pred).query(gt, workers=-1)
    result = {"pred_points": len(pred), "gt_points": len(gt),
              "accuracy_mm": float(dp.mean()), "completeness_mm": float(dg.mean()),
              "chamfer_l1_mm": float((dp.mean() + dg.mean()) / 2),
              "chamfer_l2_mm2": float((np.mean(dp ** 2) + np.mean(dg ** 2)) / 2),
              "accuracy_p95_mm": float(np.percentile(dp, 95)),
              "completeness_p95_mm": float(np.percentile(dg, 95))}
    pnorm, gnorm = np.linalg.norm(pred_normals, axis=1), np.linalg.norm(gt_normals, axis=1)
    pn = pred_normals / np.maximum(pnorm[:, None], 1e-12)
    gn = gt_normals / np.maximum(gnorm[:, None], 1e-12)
    pvalid = (pnorm > 1e-8) & (gnorm[ip] > 1e-8)
    gvalid = (gnorm > 1e-8) & (pnorm[ig] > 1e-8)
    pdot = np.clip(np.abs(np.sum(pn * gn[ip], 1)), 0, 1)
    gdot = np.clip(np.abs(np.sum(gn * pn[ig], 1)), 0, 1)

    def normal_stats(pm, gm):
        # Both directions must have valid normals; report coverage separately.
        if not pm.any() or not gm.any():
            return None
        return float((pdot[pm].mean() + gdot[gm].mean()) / 2)

    result["normal_consistency_abs"] = normal_stats(pvalid, gvalid)
    result["pred_valid_normal_fraction"] = float((pnorm > 1e-8).mean())
    result["gt_valid_normal_fraction"] = float((gnorm > 1e-8).mean())
    result["thresholds"] = {}
    for threshold in thresholds_mm:
        precision, recall = float((dp <= threshold).mean()), float((dg <= threshold).mean())
        pm, gm = pvalid & (dp <= threshold), gvalid & (dg <= threshold)
        result["thresholds"][f"{threshold:g}mm"] = {
            "accuracy_ratio_precision": precision, "completeness_ratio_recall": recall,
            "coverage_pct": 100.0 * recall, "uncovered_pct": 100.0 * (1.0 - recall),
            "covered_gt_points": int(np.count_nonzero(dg <= threshold)),
            "uncovered_gt_points": int(np.count_nonzero(dg > threshold)),
            "fscore": 2 * precision * recall / (precision + recall) if precision + recall else 0.,
            "normal_consistency_abs_inliers": normal_stats(pm, gm),
            "pred_normal_inlier_fraction": float(pm.mean()), "gt_normal_inlier_fraction": float(gm.mean())}
    return result


def trajectory_metrics(est_c2w, gt_c2w, frame_ids, window=30, step=10,
                       min_motion_mm=1.0):
    """Scale drift uses raw camera centers; rigid alignment cannot change lengths.

    Local scale = sum(est step lengths) / sum(GT step lengths) in each window.
    This is a path-length scale proxy, sensitive to jitter; never rescale trajectories.
    """
    if window < 2 or step < 1 or min_motion_mm <= 0:
        raise ValueError("Require window >= 2, step >= 1, min_motion_mm > 0")
    est, gt = est_c2w[:, :3, 3], gt_c2w[:, :3, 3]
    glen, elen = np.linalg.norm(np.diff(gt, axis=0), axis=1), np.linalg.norm(np.diff(est, axis=0), axis=1)
    rows = []
    for start in range(0, len(est) - window + 1, step):
        stop = start + window - 1
        g, e = float(glen[start:stop].sum()), float(elen[start:stop].sum())
        gc, ec = float(np.linalg.norm(gt[stop] - gt[start])), float(np.linalg.norm(est[stop] - est[start]))
        valid = g >= min_motion_mm
        # A separate local similarity-scale diagnostic suppresses path-length
        # inflation from jitter. Its fitted transform is NEVER applied to the map.
        x = gt[start:stop + 1] - gt[start:stop + 1].mean(0)
        y = est[start:stop + 1] - est[start:stop + 1].mean(0)
        variance = float(np.sum(x * x))
        local_scale = None
        if valid and variance >= min_motion_mm ** 2:
            u, singular, vt = np.linalg.svd(x.T @ y)
            correction = np.linalg.det(vt.T @ u.T)
            local_scale = float((singular[0] + singular[1] + correction * singular[2]) / variance)
        rows.append({"start_frame": int(frame_ids[start]), "end_frame": int(frame_ids[stop]),
                     "gt_path_mm": g, "est_path_mm": e, "valid": valid,
                     "path_scale_ratio": e / g if valid else None,
                     "path_scale_error_pct": 100 * (e / g - 1) if valid else None,
                     "chord_scale_ratio": ec / gc if gc >= min_motion_mm else None,
                     "local_similarity_scale_est_over_gt": local_scale})
    ratios = [row["path_scale_ratio"] for row in rows if row["valid"]]
    similarity_scales = [row["local_similarity_scale_est_over_gt"] for row in rows
                         if row["local_similarity_scale_est_over_gt"] is not None]
    gtotal, etotal = float(glen.sum()), float(elen.sum())
    result = {"gt_path_mm": gtotal, "est_path_mm": etotal,
              "global_path_scale_ratio": etotal / gtotal if gtotal >= min_motion_mm else None,
              "window_poses": window, "window_step_poses": step, "valid_windows": len(ratios),
              "total_windows": len(rows), "min_gt_motion_mm": min_motion_mm,
              "local_scale_abs_error_mean_pct": float(np.mean(np.abs(np.asarray(ratios) - 1)) * 100) if ratios else None,
              "local_scale_std_pct": float(np.std(ratios) * 100) if ratios else None,
              "local_similarity_scale_valid_windows": len(similarity_scales),
              "local_similarity_scale_abs_error_mean_pct":
              float(np.mean(np.abs(np.asarray(similarity_scales) - 1)) * 100) if similarity_scales else None,
              "local_similarity_scale_std_pct": float(np.std(similarity_scales) * 100) if similarity_scales else None,
              "local_similarity_first_to_last_change_pct":
              float((similarity_scales[-1] / similarity_scales[0] - 1) * 100)
              if len(similarity_scales) >= 2 and similarity_scales[0] > 1e-12 else None,
              "first_to_last_window_scale_change_pct": float((ratios[-1] / ratios[0] - 1) * 100)
              if len(ratios) >= 2 and ratios[0] > 1e-12 else None}
    return result, rows


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        Path(path).write_text("", encoding="utf-8")
