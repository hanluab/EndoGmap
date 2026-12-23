import os

DEFAULT_DATA_ROOT = "/root/workspace/endo/EndoGSLAM/data/EndoSLAM_split"
DATA_ROOT = os.environ.get("DATA_ROOT", DEFAULT_DATA_ROOT)


def _discover_scenes(root):
    """Scene folders below the data root that already contain a Frames folder."""
    try:
        names = sorted(
            name for name in os.listdir(root)
            if os.path.isdir(os.path.join(root, name, "Frames"))
        )
    except OSError:
        names = []
    return names


# Discovered from DATA_ROOT so SCENE_NUM indexes what actually exists on the
# machine; the fallback list is used only when the data root is not present yet.
scenes = _discover_scenes(DATA_ROOT) or ["Colon"]

_scene_num = os.environ.get("SCENE_NUM")
try:
    scene_index = 0 if _scene_num is None else int(_scene_num)
except ValueError:
    raise SystemExit(
        "SCENE_NUM must be an integer, got {!r}".format(_scene_num)
    )
if not 0 <= scene_index < len(scenes):
    raise SystemExit(
        "SCENE_NUM={} is out of range: {} scene(s) {} under DATA_ROOT={!r}. Run "
        "without SCENE_NUM for the first scene, or set DATA_ROOT (and SCENE_NUM "
        "below {}) to the actual dataset root".format(
            scene_index, len(scenes), scenes, DATA_ROOT, len(scenes)
        )
    )
scene_name = scenes[scene_index]

primary_device = "cuda:0"
seed = 0

map_every = 1
keyframe_every = 8
tracking_iters = 15
mapping_iters = 25

group_name = os.environ.get("OUTPUT_NAME", "EndoSLAM_base")
run_name = scene_name

config = dict(
    workdir=f"./experiments/{group_name}",
    run_name=run_name,
    seed=seed,
    primary_device=primary_device,
    map_every=map_every,  # Mapping every nth frame
    keyframe_every=keyframe_every,  # Keyframe every nth frame
    distance_keyframe_selection=False,  # Use Naive Keyframe Selection
    distance_current_frame_prob=0.1,
    mapping_window_size=-1,
    report_global_progress_every=2000,
    scene_radius_depth_ratio=3,
    mean_sq_dist_method="projective",
    report_iter_progress=False,
    load_checkpoint=False,
    checkpoint_time_idx=0,
    save_checkpoints=False,
    checkpoint_interval=int(1e10),
    data=dict(
        basedir=DATA_ROOT,
        gradslam_data_cfg="./configs/data/endoslam.yaml",
        sequence=scene_name,
        desired_image_height=320,
        desired_image_width=320,
        start=0,
        end=-1,
        stride=1,
        num_frames=-1,
        train_or_test="train",
        use_train_split=True,
    ),
    tracking=dict(
        use_gt_poses=False,  # Use GT Poses for Tracking
        forward_prop=True,
        num_iters=tracking_iters,
        use_sil_for_loss=True,
        sil_thres=0.99,
        use_l1=True,
        ignore_outlier_depth_loss=False,
        loss_weights=dict(
            im=0.5,
            depth=4.0,
            warp=0.4,
            flow=2.0,
        ),
        lrs=dict(
            means3D=0.0,
            rgb_colors=0.0,
            unnorm_rotations=0.0,
            logit_opacities=0.0,
            log_scales=0.0,
            cam_unnorm_rots=0.002,
            cam_trans=0.005,
        ),
    ),
    mapping=dict(
        num_iters=mapping_iters,
        add_new_gaussians=True,
        sil_thres=0.5,  # For Addition of new Gaussians
        use_l1=True,
        use_sil_for_loss=False,
        ignore_outlier_depth_loss=False,
        loss_weights=dict(
            im=1.0,
            depth=0.1,
            warp=0.4,
            flow=0.0,
        ),
        lrs=dict(
            means3D=0.0001,
            rgb_colors=0.0025,
            unnorm_rotations=0.001,
            logit_opacities=0.05,
            log_scales=0.001,
            cam_unnorm_rots=0.000,
            cam_trans=0.000,
        ),
        prune_gaussians=True,
        pruning_dict=dict(
            start_after=0,
            remove_big_after=0,
            stop_after=20,
            prune_every=20,
            removal_opacity_threshold=0.005,
            final_removal_opacity_threshold=0.005,
            reset_opacities=False,
            reset_opacities_every=int(1e10),
        ),
        use_gaussian_splatting_densification=False,
        densify_dict=dict(
            start_after=500,
            remove_big_after=3000,
            stop_after=5000,
            densify_every=100,
            grad_thresh=0.0002,
            num_to_split_into=2,
            removal_opacity_threshold=0.005,
            final_removal_opacity_threshold=0.005,
            reset_opacities_every=3000,
        ),
    ),
    viz=dict(
        render_mode='color',
        offset_first_viz_cam=True,
        show_sil=False,
        visualize_cams=False,
        viz_w=320, viz_h=320,
        viz_near=0.01, viz_far=100.0,
        view_scale=2,
        viz_fps=30,
        enter_interactive_post_online=True,
        gaussian_simplification=False,
    ),
)
