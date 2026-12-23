"""Independent motion and appearance metrics. NumPy/SciPy/OpenCV, no SLAM imports."""
import numpy as np
from scipy.spatial.transform import Rotation
from utils.geometry_metrics import validate_poses, transform_points


def camera_pairs(frame_ids, gap, mode="original"):
    """Pairs at an exact original-frame gap, or at a retained-camera index gap."""
    ids = np.asarray(frame_ids, dtype=int)
    if gap < 1 or len(ids) == 0 or np.any(np.diff(ids) <= 0):
        raise ValueError("Require positive gap and increasing nonempty frame IDs")
    if mode == "retained":
        return [(i, i + gap) for i in range(max(0, len(ids) - gap))]
    if mode != "original":
        raise ValueError("Unknown pair mode")
    lookup = {int(fid): i for i, fid in enumerate(ids)}
    return [(i, lookup[int(fid) + gap]) for i, fid in enumerate(ids) if int(fid) + gap in lookup]


def relative_pose_errors(gt, est, pairs):
    """TUM convention: E = inv(inv(G_i) G_j) (inv(P_i) P_j), c2w in mm."""
    gt, est = validate_poses(gt, "GT c2w"), validate_poses(est, "estimated c2w")
    if gt.shape != est.shape or not pairs:
        raise ValueError("RPE requires equal trajectories and at least one camera pair")
    ii, jj = np.asarray(pairs, dtype=int).T
    delta_gt = np.linalg.inv(gt[ii]) @ gt[jj]
    delta_est = np.linalg.inv(est[ii]) @ est[jj]
    error = np.linalg.inv(delta_gt) @ delta_est
    trans = np.linalg.norm(error[:, :3, 3], axis=1)
    angle = np.rad2deg(Rotation.from_matrix(error[:, :3, :3]).magnitude())
    return trans, angle


def project(points, intrinsics):
    xyz = points @ intrinsics.T
    uv = np.full((len(points), 2), np.nan)
    good = np.isfinite(points).all(1) & (points[:, 2] > 1e-8)
    uv[good] = xyz[good, :2] / xyz[good, 2, None]
    return uv, good


def reprojection_errors(depth_i, depth_j, intrinsics, gt_j_from_i, est_j_from_i,
                        pixel_stride=16, max_depth_mm=100., visibility_abs_mm=0.75,
                        visibility_rel=0.02):
    """Evaluate a fixed GT-only grid. GT target-depth agreement tests visibility.

    Prediction behind camera/out of image/nonfinite gets at least image-diagonal
    error; it stays in the denominator. Valid finite errors are never clipped.
    Returns per-GT-visible-point errors and prediction-failure flags.
    """
    depth_i, depth_j = np.asarray(depth_i), np.asarray(depth_j)
    if depth_i.shape != depth_j.shape or depth_i.ndim != 2 or pixel_stride < 1:
        raise ValueError("Require equal depth image shapes and positive sampling stride")
    h, w = depth_i.shape
    yy, xx = np.mgrid[0:h:pixel_stride, 0:w:pixel_stride]
    z = depth_i[yy, xx].ravel()
    pixels = np.column_stack((xx.ravel(), yy.ravel(), np.ones(z.size)))
    keep = np.isfinite(z) & (z > 0) & (z < max_depth_mm)
    points = (pixels[keep] @ np.linalg.inv(intrinsics).T) * z[keep, None]
    gt_points = transform_points(points, gt_j_from_i)
    uv, positive = project(gt_points, intrinsics)
    inside = positive & (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    indices = np.flatnonzero(inside)
    target_uv = np.rint(uv[indices]).astype(int)
    target_z = depth_j[target_uv[:, 1], target_uv[:, 0]]
    visible = (np.isfinite(target_z) & (target_z > 0) & (target_z < max_depth_mm) &
               (np.abs(target_z - gt_points[indices, 2]) <=
                visibility_abs_mm + visibility_rel * target_z))
    indices = indices[visible]
    if not len(indices):
        return np.empty(0), np.empty(0, dtype=bool)
    predicted, positive = project(transform_points(points[indices], est_j_from_i), intrinsics)
    finite = np.isfinite(predicted).all(1)
    failures = ~(positive & finite & (predicted[:, 0] >= 0) & (predicted[:, 0] <= w - 1) &
                 (predicted[:, 1] >= 0) & (predicted[:, 1] <= h - 1))
    penalty = float(np.hypot(w, h))
    errors = np.full(len(indices), penalty)
    errors[finite] = np.linalg.norm(predicted[finite] - uv[indices][finite], axis=1)
    errors[failures] = np.maximum(errors[failures], penalty)
    return errors, failures


def scalar_stats(values):
    values = np.asarray(values, dtype=float)
    if not values.size or not np.isfinite(values).all():
        raise ValueError("Statistics require nonempty finite values")
    return {"mean": float(values.mean()), "rmse": float(np.sqrt(np.mean(values ** 2))),
            "p95": float(np.percentile(values, 95))}


def image_detail_metrics(gt_rgb, pred_rgb, detail_fraction=0.2, black_threshold=0.):
    """RGB float [0,1]. Sobel/8 grayscale derivatives. GT-only detail mask.

    PSNR uses MSE floor 1e-12 (120 dB for an exact match). Detail pixels have
    positive GT gradient >= the (1-detail_fraction) quantile; ties are retained.
    """
    import cv2
    gt, pred = np.asarray(gt_rgb, dtype=float), np.asarray(pred_rgb, dtype=float)
    if gt.shape != pred.shape or gt.ndim != 3 or gt.shape[2] != 3 or min(gt.shape[:2]) < 3:
        raise ValueError("RGB image shapes must match and be at least 3 x 3")
    if not (np.isfinite(gt).all() and np.isfinite(pred).all()) or min(gt.min(), pred.min()) < 0 or max(gt.max(), pred.max()) > 1:
        raise ValueError("RGB values must be finite in [0,1]")
    if not 0 < detail_fraction <= 1:
        raise ValueError("detail_fraction must be in (0,1]")
    valid = gt.max(2) > black_threshold
    if not valid.any():
        raise ValueError("No valid GT RGB pixels")
    support = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                        borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if not support.any():
        raise ValueError("No valid 3x3 GT RGB gradient support")
    weights = np.array([0.299, 0.587, 0.114])
    derivatives = []
    for image in (gt, pred):
        gray = image @ weights
        derivatives.append(np.stack((cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, scale=1/8),
                                     cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3, scale=1/8)), axis=-1))
    magnitude = np.linalg.norm(derivatives[0], axis=-1)
    threshold = float(np.quantile(magnitude[support], 1 - detail_fraction))
    detail = support & (magnitude >= threshold) & (magnitude > 1e-10)
    squared = np.mean((gt - pred) ** 2, axis=-1)
    grad_error = np.mean(np.abs(derivatives[0] - derivatives[1]), axis=-1)
    def psnr(mask):
        return float(-10 * np.log10(max(float(squared[mask].mean()), 1e-12))) if mask.any() else None
    metrics = {"psnr_full_db": psnr(valid), "psnr_detail_db": psnr(detail),
               "gradient_mae": float(grad_error[support].mean()),
               "gradient_detail_mae": float(grad_error[detail].mean()) if detail.any() else None}
    info = {"valid_pixels": int(valid.sum()), "gradient_pixels": int(support.sum()),
            "detail_pixels": int(detail.sum()), "detail_fraction_actual": float(detail.sum() / support.sum()),
            "detail_gradient_threshold": threshold}
    return metrics, info


def paired_bootstrap(current, baseline, samples=10000, seed=0):
    """Sequence-level paired delta=current-baseline; percentile CI of mean delta."""
    delta = np.asarray(current, dtype=float) - np.asarray(baseline, dtype=float)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all() or samples < 1:
        raise ValueError("Paired comparison requires finite nonempty sequence values")
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(0, len(delta), size=(samples, len(delta)))].mean(1)
    return {"mean_delta": float(delta.mean()), "std_delta": float(delta.std()),
            "ci95_low": float(np.percentile(boot, 2.5)), "ci95_high": float(np.percentile(boot, 97.5)),
            "n_sequences": int(len(delta)), "ci_informative": bool(len(delta) > 1)}
