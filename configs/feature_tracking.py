"""Feature pose ablations built directly on the existing baseline config."""

from copy import deepcopy
import os


def feature_experiment(base):
    config = deepcopy(base)
    stage = os.environ.get('POSE_STAGE', 'guarded')
    if stage not in ('baseline', 'pnp', 'guarded'):
        raise ValueError('POSE_STAGE must be baseline, pnp or guarded')
    config['workdir'] = './experiments/' + os.environ.get('OUTPUT_NAME', 'endogmap_c3vd_feature_' + stage)
    if os.environ.get('DATA_ROOT'):
        config['data']['basedir'] = os.environ['DATA_ROOT']
    tracking = config['tracking']
    tracking['num_iters'] = int(os.environ.get('TRACKING_ITERS', tracking['num_iters']))
    if tracking['num_iters'] < 1:
        raise ValueError('TRACKING_ITERS must be positive')
    # Preserve baseline rendering weights, depth units, forward propagation,
    # mapping loss, keyframe policy and the number of Adam steps.
    tracking['feature_pose'] = dict(
        enabled=stage != 'baseline',
        use_reprojection_loss=stage == 'guarded',
        gate_candidates=stage == 'guarded',
        weight=0.1,
        pixel_sigma=1.0,
        max_reprojection_degradation=0.5,
        max_references=3,
        min_reference_gap=3,
        max_reference_age=32,
        max_corners_per_reference=600,
        max_matches_per_reference=400,
        fb_threshold=1.0,
        dedup_pixel_radius=2.0,
        min_inliers=30,
        min_inlier_ratio=0.5,
        ransac_reprojection_error=2.0,
        ransac_iterations=150,
        min_spatial_cells=6,
        grid_rows=4,
        grid_cols=6,
        min_hessian_eigenvalue=1e-5,
        max_hessian_condition=1e6,
        max_depth_relative_error=0.1,
        max_rotation_correction_deg=15.0,
        max_translation_correction_ratio=0.2,
    )
    return config
