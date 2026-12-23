import argparse
import json
import os
import random
import shutil
import sys
import time
from importlib.machinery import SourceFileLoader
from pprint import pformat

_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, _BASE_DIR)

print("System Paths:")
for p in sys.path:
    print(p)

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from datasets.gradslam_datasets import (
    load_dataset_config,
    EndoSLAMDataset,
    C3VDDataset
)
from utils.common_utils import seed_everything, save_params_ckpt, save_params, save_means3D
from utils.eval_helpers import report_progress, eval_save
from utils.keyframe_selection import keyframe_selection_overlap, keyframe_selection_distance
from utils.recon_helpers import setup_camera, energy_mask
from utils.slam_helpers import (
    transformed_params2rendervar, transformed_params2depthplussilhouette,
    transform_to_frame, l1_loss_v1, matrix_to_quaternion
)
from utils.slam_external import calc_ssim, build_rotation, prune_gaussians, densify
from utils.vis_utils import plot_video
from utils.time_helper import Timer
from utils.loss_helpers import scale_invariant_depth_loss,depth_gradient_loss,pearson_depth_loss,warp_and_flow,get_depth_smoothness_loss,ScaleAndShiftInvariantLoss
from utils.geometry_tracking import prepare_geometry_reference, geometry_tracking_loss, valid_observation_mask
from utils.reprojection_tracking import (
    feature_reprojection_loss, feature_pose_supported, prepare_feature_constraints,
)
from diff_gaussian_rasterization import GaussianRasterizer as Renderer


DEFAULT_DEPTH_LOSS_PARAMS = {
    "lambda_si": 1.0,
    "lambda_grad": 0.02,
    "lambda_pearson": 0.5,
}


def get_dataset(config_dict, basedir, sequence, **kwargs):
    if config_dict["dataset_name"].lower() in ["endoslam"]:
        return EndoSLAMDataset(config_dict, basedir, sequence, **kwargs)
    elif config_dict["dataset_name"].lower() in ["c3vd"]:
        return C3VDDataset(config_dict, basedir, sequence, **kwargs)
    elif config_dict["dataset_name"].lower() in ["stereomis"]:
        return C3VDDataset(config_dict, basedir, sequence, **kwargs)
    else:
        raise ValueError(f"Unknown dataset name {config_dict['dataset_name']}")


def get_pointcloud(color, depth, intrinsics, w2c, transform_pts=True, 
                   mask=None, compute_mean_sq_dist=False, mean_sq_dist_method="projective"):
    width, height = color.shape[2], color.shape[1]
    CX = intrinsics[0][2]
    CY = intrinsics[1][2]
    FX = intrinsics[0][0]
    FY = intrinsics[1][1]

    # Compute indices of pixels
    x_grid, y_grid = torch.meshgrid(torch.arange(width).cuda().float(),
                                    torch.arange(height).cuda().float(),
                                    indexing='xy')
    xx = (x_grid - CX)/FX
    yy = (y_grid - CY)/FY
    xx = xx.reshape(-1)
    yy = yy.reshape(-1)
    depth_z = depth[0].reshape(-1)

    # Initialize point cloud
    pts_cam = torch.stack((xx * depth_z, yy * depth_z, depth_z), dim=-1)
    if transform_pts:
        pix_ones = torch.ones(height * width, 1).cuda().float()
        pts4 = torch.cat((pts_cam, pix_ones), dim=1)
        c2w = torch.inverse(w2c)
        pts = (c2w @ pts4.T).T[:, :3]
    else:
        pts = pts_cam

    # Compute mean squared distance for initializing the scale of the Gaussians
    if compute_mean_sq_dist:
        if mean_sq_dist_method == "projective":
            # Projective Geometry (this is fast, farther -> larger radius)
            scale_gaussian = depth_z / ((FX + FY)/2)
            mean3_sq_dist = scale_gaussian**2
        else:
            raise ValueError(f"Unknown mean_sq_dist_method {mean_sq_dist_method}")
    
    # Colorize point cloud
    cols = torch.permute(color, (1, 2, 0)).reshape(-1, 3) # (C, H, W) -> (H, W, C) -> (H * W, C)
    point_cld = torch.cat((pts, cols), -1)
    # Image.fromarray(np.uint8((torch.permute(color, (1, 2, 0)) * mask.reshape(320, 320, 1)).detach().cpu().numpy()*255), 'RGB').save('gaussian.png')

    # Select points based on mask
    if mask is not None:
        point_cld = point_cld[mask]
        if compute_mean_sq_dist:
            mean3_sq_dist = mean3_sq_dist[mask]

    if compute_mean_sq_dist:
        return point_cld, mean3_sq_dist
    else:
        return point_cld


def initialize_params(init_pt_cld, num_frames, mean3_sq_dist, use_simplification=True):
    num_pts = init_pt_cld.shape[0]
    means3D = init_pt_cld[:, :3] # [num_gaussians, 3]
    unnorm_rots = np.tile([1, 0, 0, 0], (num_pts, 1)) # [num_gaussians, 3]
    logit_opacities = torch.zeros((num_pts, 1), dtype=torch.float, device="cuda")
    params = {
        'means3D': means3D,
        'rgb_colors': init_pt_cld[:, 3:6],
        'unnorm_rotations': unnorm_rots,
        'logit_opacities': logit_opacities,
        'log_scales': torch.tile(torch.log(torch.sqrt(mean3_sq_dist))[..., None], (1, 1 if use_simplification else 3)),
    }
    if not use_simplification:
        params['feature_rest'] = torch.zeros(num_pts, 45) # set SH degree 3 fixed

    # Initialize a single gaussian trajectory to model the camera poses relative to the first frame
    cam_rots = np.tile([1, 0, 0, 0], (1, 1))
    cam_rots = np.tile(cam_rots[:, :, None], (1, 1, num_frames))
    params['cam_unnorm_rots'] = cam_rots
    params['cam_trans'] = np.zeros((1, 3, num_frames))

    for k, v in params.items():
        # Check if value is already a torch tensor
        if not isinstance(v, torch.Tensor):
            params[k] = torch.nn.Parameter(torch.tensor(v).cuda().float().contiguous().requires_grad_(True))
        else:
            params[k] = torch.nn.Parameter(v.cuda().float().contiguous().requires_grad_(True))

    variables = {'max_2D_radius': torch.zeros(params['means3D'].shape[0]).cuda().float(),
                 'means2D_gradient_accum': torch.zeros(params['means3D'].shape[0]).cuda().float(),
                 'denom': torch.zeros(params['means3D'].shape[0]).cuda().float(),
                 'timestep': torch.zeros(params['means3D'].shape[0]).cuda().float()}

    return params, variables


def initialize_optimizer(params, lrs_dict):
    lrs = lrs_dict
    param_groups = [{'params': [v], 'name': k, 'lr': lrs[k]} for k, v in params.items() if k != 'feature_rest']
    if 'feature_rest' in params:
        param_groups.append({'params': [params['feature_rest']], 'name': 'feature_rest', 'lr': lrs['rgb_colors'] / 20.0})
    return torch.optim.Adam(param_groups, lr=0.0, eps=1e-15)


def initialize_first_timestep(dataset, num_frames, scene_radius_depth_ratio, mean_sq_dist_method, densify_dataset=None, use_simplification=True):
    # Get RGB-D Data & Camera Parameters
    color, depth, flow, intrinsics, pose = dataset[0]

    # Process RGB-D Data
    color = color.permute(2, 0, 1) / 255 # (H, W, C) -> (C, H, W)
    depth = depth.permute(2, 0, 1) # (H, W, C) -> (C, H, W)
    
    # Process Camera Parameters
    intrinsics = intrinsics[:3, :3]
    w2c = torch.linalg.inv(pose)

    # Setup Camera
    cam = setup_camera(color.shape[2], color.shape[1], intrinsics.cpu().numpy(), w2c.detach().cpu().numpy(), use_simplification=use_simplification)

    if densify_dataset is not None:
        # Get Densification RGB-D Data & Camera Parameters
        color, depth, _, densify_intrinsics, _ = densify_dataset[0]
        color = color.permute(2, 0, 1) / 255 # (H, W, C) -> (C, H, W)
        depth = depth.permute(2, 0, 1) # (H, W, C) -> (C, H, W)
        densify_intrinsics = densify_intrinsics[:3, :3]
        densify_cam = setup_camera(color.shape[2], color.shape[1], densify_intrinsics.cpu().numpy(), w2c.detach().cpu().numpy())
    else:
        densify_intrinsics = intrinsics

    # Get Initial Point Cloud (PyTorch CUDA Tensor)

    mask = (depth > 0) & energy_mask(color) # Mask out invalid depth values
    # Image.fromarray(np.uint8(mask[0].detach().cpu().numpy()*255), 'L').save('mask.png')
    mask = mask.reshape(-1)
    init_pt_cld, mean3_sq_dist = get_pointcloud(color, depth, densify_intrinsics, w2c, 
                                                mask=mask, compute_mean_sq_dist=True, 
                                                mean_sq_dist_method=mean_sq_dist_method)

    # Initialize Parameters
    params, variables = initialize_params(init_pt_cld, num_frames, mean3_sq_dist, use_simplification)

    # Initialize an estimate of scene radius for Gaussian-Splatting Densification
    variables['scene_radius'] = torch.max(depth)/scene_radius_depth_ratio # NOTE: change_here

    if densify_dataset is not None:
        return params, variables, intrinsics, w2c, cam, densify_intrinsics, densify_cam
    else:
        return params, variables, intrinsics, w2c, cam


def get_loss(params, curr_data, variables, iter_time_idx, loss_weights, use_sil_for_loss, 
             sil_thres, use_l1,ignore_outlier_depth_loss, tracking=False, 
             mapping=False, do_ba=False, plot_dir=None, visualize_tracking_loss=False,
             tracking_iteration=None, depth_loss_params=None, tracking_config=None,
             rgb_loss_weights=(0.8, 0.2)):
    global w2cs, w2ci
    # Initialize Loss Dictionary
    losses = {}
    tracking_config = tracking_config or {}
    normalize_tracking = tracking and tracking_config.get('normalize_losses', False)
    if tracking:
        variables['feature_stats'] = {}

    if tracking:
        # Get current frame Gaussians, where only the camera pose gets gradient
        transformed_pts = transform_to_frame(params, iter_time_idx, 
                                             gaussians_grad=False,
                                             camera_grad=True)
    elif mapping:
        if do_ba: # Bundle Adjustment
            # Get current frame Gaussians, where both camera pose and Gaussians get gradient
            transformed_pts = transform_to_frame(params, iter_time_idx,
                                                 gaussians_grad=True,
                                                 camera_grad=True)
        else:
            # Get current frame Gaussians, where only the Gaussians get gradient
            transformed_pts = transform_to_frame(params, iter_time_idx,
                                                 gaussians_grad=True,
                                                 camera_grad=False)
    else:
        # Get current frame Gaussians, where only the Gaussians get gradient
        transformed_pts = transform_to_frame(params, iter_time_idx,
                                             gaussians_grad=True,
                                             camera_grad=False)

    # Initialize Render Variables
    rendervar = transformed_params2rendervar(params, transformed_pts)
    depth_sil_rendervar = transformed_params2depthplussilhouette(params, curr_data['w2c'],
                                                                 transformed_pts)
    
    # Visualize the Rendered Images
    # online_render(curr_data, iter_time_idx, rendervar, dev_use_controller=False)
        
    # RGB Rendering
    rendervar['means2D'].retain_grad()
    im, radius, _ = Renderer(raster_settings=curr_data['cam'])(**rendervar)
    variables['means2D'] = rendervar['means2D'] # Gradient only accum from colour render for densification


    # Depth & Silhouette Rendering
    depth_sil, _, _ = Renderer(raster_settings=curr_data['cam'])(**depth_sil_rendervar)
    depth = depth_sil[0, :, :].unsqueeze(0)
    silhouette = depth_sil[1, :, :]
    presence_sil_mask = (silhouette > sil_thres)
    depth_sq = depth_sil[2, :, :].unsqueeze(0)
    uncertainty = depth_sq - depth**2
    uncertainty = uncertainty.detach()

    # Mask with valid depth values (accounts for outlier depth values)
    nan_mask = torch.isfinite(depth) & torch.isfinite(uncertainty)
    bg_mask = energy_mask(curr_data['im'])
    if ignore_outlier_depth_loss:
        valid_depth = torch.isfinite(curr_data['depth']) & (curr_data['depth'] > 0) & nan_mask
        depth_error = torch.abs(curr_data['depth'] - depth)
        errors = depth_error[valid_depth]
        mean_error = errors.sum() / max(errors.numel(), 1)
        mask = valid_depth & (depth_error <= (20 * mean_error).clamp_min(1e-6))
    else:
        mask = (curr_data['depth'] > 0)
    mask = mask & nan_mask & bg_mask & torch.isfinite(curr_data['depth'])
    if normalize_tracking:
        mask = mask & valid_observation_mask(curr_data['depth'], curr_data['im'],
                                             tracking_config.get('geometry', {}))
    # Mask with presence silhouette mask (accounts for empty space)
    if tracking and use_sil_for_loss:
        mask = mask & presence_sil_mask
    if tracking:
        variables['tracking_valid_pixels'] = int(mask.sum().item())

    # Depth loss
    if use_l1:
        if depth_loss_params is None:
            depth_loss_params = DEFAULT_DEPTH_LOSS_PARAMS
        mask = mask.detach()
        l1_depth = torch.abs(curr_data['depth'] - depth)[mask]
        if normalize_tracking:
            valid_depth = curr_data['depth'][torch.isfinite(curr_data['depth']) & (curr_data['depth'] > 0)]
            depth_scale = valid_depth.median().detach().clamp_min(1e-6) if valid_depth.numel() else depth.new_tensor(1.0)
            residual = (depth - curr_data['depth'])[mask] / depth_scale
            l1_depth = F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=0.02, reduction='sum') / max(residual.numel(), 1)
        elif tracking:
            l1_depth = l1_depth.sum()
        else:
            l1_depth = l1_depth.sum() / max(l1_depth.numel(), 1)
        if mapping:
            si_depth = scale_invariant_depth_loss(
                depth, curr_data['depth'], mask, lambda_si=depth_loss_params['lambda_si'])
            grad_depth = depth_gradient_loss(depth, curr_data['depth'], mask)
            pearson = pearson_depth_loss(depth, curr_data['depth'], mask)
            losses['depth'] = (
                si_depth
                + depth_loss_params['lambda_grad'] * grad_depth
                + depth_loss_params['lambda_pearson'] * pearson
            )
        else:
            losses['depth'] = l1_depth
    # RGB Loss
    if normalize_tracking:
        color_error = torch.abs(curr_data['im'] - im)[mask.expand_as(im)]
        losses['im'] = color_error.sum() / max(color_error.numel(), 1)
    elif tracking and (use_sil_for_loss or ignore_outlier_depth_loss):
        color_mask = torch.tile(mask, (3, 1, 1))
        color_mask = color_mask.detach()
        losses['im'] = torch.abs(curr_data['im'] - im)[color_mask].sum()
    elif tracking:
        losses['im'] = torch.abs(curr_data['im'] - im).sum()
    else:
        l1_weight, ssim_weight = rgb_loss_weights
        losses['im'] = (l1_weight * l1_loss_v1(im, curr_data['im'])
                        + ssim_weight * (1.0 - calc_ssim(im, curr_data['im'])))

    curr_cam_rot = F.normalize(params['cam_unnorm_rots'][..., iter_time_idx])
    curr_cam_tran = params['cam_trans'][..., iter_time_idx]
    w2c_curr = torch.eye(4, device=depth.device)
    w2c_curr[:3, :3] = build_rotation(curr_cam_rot)
    w2c_curr[:3, 3] = curr_cam_tran
    c2w_curr = torch.inverse(w2c_curr)
    geometry_config = tracking_config.get('geometry', {})
    if tracking and geometry_config.get('enabled', False):
        geometry_loss, geometry_stats = geometry_tracking_loss(
            curr_data['depth'], curr_data['im'], curr_data['intrinsics'], w2c_curr,
            curr_data.get('geometry_references', []), geometry_config)
        losses['geometry'] = geometry_loss
        variables['geometry_stats'] = geometry_stats
    feature_config = tracking_config.get('feature_pose', {})
    feature_constraints = curr_data.get('feature_constraints')
    if tracking and feature_config.get('enabled', False) and feature_constraints is not None:
        feature_loss, feature_stats = feature_reprojection_loss(w2c_curr, feature_constraints, feature_config)
        variables['feature_stats'] = feature_stats
        if feature_config.get('use_reprojection_loss', True):
            # Match the scale of the baseline SUM losses using a count frozen at
            # initialization. A shrinking render mask must not weaken this term.
            render_scale = feature_constraints.setdefault('render_scale', max(int(mask.sum().item()), 1))
            losses['feature'] = feature_loss * (1.0 if normalize_tracking else render_scale)
    if 'flow' in curr_data and iter_time_idx > 0 and (loss_weights.get('flow', 0) > 0 or loss_weights.get('warp', 0) > 0):
        induced_flow, grid, proj_mask = warp_and_flow(
            depth_src=depth, 
            c2w_src=c2w_curr,                      
            index=iter_time_idx,
            params=params,
            intrinsics_tgt=curr_data['intrinsics']
        )
        proj_mask = proj_mask.unsqueeze(0)
        valid_warp_mask = mask & proj_mask

        if loss_weights.get('flow', 0) > 0:
            gt_flow = curr_data['flow'].to(depth.device)
            flow_valid = valid_warp_mask.repeat(2, 1, 1)
            flow_error = torch.abs(induced_flow - gt_flow)[flow_valid]
            losses['flow'] = flow_error.sum() / max(flow_error.numel(), 1)
            #print(f"Flow Loss: {losses['flow'].item()}")


        if loss_weights.get('warp', 0)> 0:
            gt_prev_im = curr_data['prev_im'].to(depth.device).unsqueeze(0)
            warped_im = F.grid_sample(gt_prev_im, grid, align_corners=True, padding_mode='zeros').squeeze(0)
            warp_color_mask = valid_warp_mask.repeat(3, 1, 1)
            warp_error = torch.abs(warped_im - im)[warp_color_mask]
            losses['warp'] = warp_error.sum() / max(warp_error.numel(), 1)
            #print(f"Warp Loss: {losses['warp'].item()}")

    auxiliary_weights = {'geometry': geometry_config.get('weight', 1.0),
                         'feature': feature_config.get('weight', 0.1)}
    weighted_losses = {k: v * (auxiliary_weights[k] if k in auxiliary_weights else loss_weights[k])
                       for k, v in losses.items()}
    loss = sum(weighted_losses.values())

    seen = radius > 0
    variables['max_2D_radius'][seen] = torch.max(radius[seen], variables['max_2D_radius'][seen])
    variables['seen'] = seen
    weighted_losses['loss'] = loss

    return loss, variables, weighted_losses


def initialize_new_params(new_pt_cld, mean3_sq_dist, use_simplification):
    num_pts = new_pt_cld.shape[0]
    means3D = new_pt_cld[:, :3] # [num_gaussians, 3]
    unnorm_rots = np.tile([1, 0, 0, 0], (num_pts, 1)) # [num_gaussians, 3]
    logit_opacities = torch.ones((num_pts, 1), dtype=torch.float, device="cuda") * 0.5
    params = {
        'means3D': means3D,
        'rgb_colors': new_pt_cld[:, 3:6],
        'unnorm_rotations': unnorm_rots,
        'logit_opacities': logit_opacities,
        'log_scales': torch.tile(torch.log(torch.sqrt(mean3_sq_dist))[..., None], (1, 1 if use_simplification else 3)),
    }
    if not use_simplification:
        params['feature_rest'] = torch.zeros(num_pts, 45) # set SH degree 3 fixed
    for k, v in params.items():
        # Check if value is already a torch tensor
        if not isinstance(v, torch.Tensor):
            params[k] = torch.nn.Parameter(torch.tensor(v).cuda().float().contiguous().requires_grad_(True))
        else:
            params[k] = torch.nn.Parameter(v.cuda().float().contiguous().requires_grad_(True))

    return params


def add_new_gaussians(params, variables, curr_data, sil_thres, time_idx,
                      mean_sq_dist_method, use_simplification=True,
                      info_gain_vis_dir=None, depth_error_multiplier=20):
    transformed_pts = transform_to_frame(
        params, time_idx, gaussians_grad=False, camera_grad=False
    )
    depth_sil_rendervar = transformed_params2depthplussilhouette(
        params, curr_data['w2c'], transformed_pts
    )
    depth_sil, _, _ = Renderer(raster_settings=curr_data['cam'])(**depth_sil_rendervar)

    silhouette = depth_sil[1, :, :]
    non_presence_sil_mask = silhouette < sil_thres

    gt_depth = curr_data['depth'][0, :, :]
    render_depth = depth_sil[0, :, :]
    depth_error = torch.abs(gt_depth - render_depth) * (gt_depth > 0)
    non_presence_depth_mask = (render_depth > gt_depth) & (depth_error > depth_error_multiplier * depth_error.mean())

    raw_non_presence_mask = (non_presence_sil_mask | non_presence_depth_mask).reshape(-1)

    valid_depth_mask = (gt_depth > 0) & (gt_depth < 1e10)
    valid_color_mask = energy_mask(curr_data['im']).squeeze()

    info_gain_mask = (
        raw_non_presence_mask
        & valid_depth_mask.reshape(-1)
        & valid_color_mask.reshape(-1)
    )

    info_gain = int(torch.sum(info_gain_mask).item())
    valid_pixels = int(torch.sum(valid_depth_mask & valid_color_mask).item())
    variables["last_info_gain_ratio"] = info_gain / max(valid_pixels, 1)

    if info_gain > 0:
        curr_cam_rot = torch.nn.functional.normalize(
            params['cam_unnorm_rots'][..., time_idx].detach()
        )
        curr_cam_tran = params['cam_trans'][..., time_idx].detach()

        curr_w2c = torch.eye(4).cuda().float()
        curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
        curr_w2c[:3, 3] = curr_cam_tran

        new_pt_cld, mean3_sq_dist = get_pointcloud(
            curr_data['im'],
            curr_data['depth'],
            curr_data['intrinsics'],
            curr_w2c,
            mask=info_gain_mask,
            compute_mean_sq_dist=True,
            mean_sq_dist_method=mean_sq_dist_method,
        )

        new_params = initialize_new_params(
            new_pt_cld,
            mean3_sq_dist,
            use_simplification,
        )

        for k, v in new_params.items():
            params[k] = torch.nn.Parameter(
                torch.cat((params[k], v), dim=0).requires_grad_(True)
            )

        num_pts = params['means3D'].shape[0]
        variables['means2D_gradient_accum'] = torch.zeros(num_pts, device="cuda").float()
        variables['denom'] = torch.zeros(num_pts, device="cuda").float()
        variables['max_2D_radius'] = torch.zeros(num_pts, device="cuda").float()

        new_timestep = time_idx * torch.ones(new_pt_cld.shape[0], device="cuda").float()
        variables['timestep'] = torch.cat((variables['timestep'], new_timestep), dim=0)

    return params, variables, info_gain


def estimated_w2c(params, time_idx):
    """Estimated world-to-camera pose; never reads evaluation poses."""
    pose = torch.eye(4, device=params['cam_trans'].device, dtype=params['cam_trans'].dtype)
    pose[:3, :3] = build_rotation(F.normalize(params['cam_unnorm_rots'][..., time_idx]))[0]
    pose[:3, 3] = params['cam_trans'][0, :, time_idx]
    return pose


def initialize_feature_pose(params, time_idx, curr_data, reference_dataset, keyframes,
                            tracker, observation_cache, feature_config):
    """Match actual retained RGB-D frames and initialize only the current pose."""
    reference_ids = [time_idx - 1]
    max_references = max(1, int(feature_config.get('max_references', 3)))
    min_gap = int(feature_config.get('min_reference_gap', 3))
    max_age = int(feature_config.get('max_reference_age', 32))
    for keyframe in reversed(keyframes):
        if len(reference_ids) >= max_references:
            break
        idx = keyframe['id']
        if 0 < time_idx - idx <= max_age and all(abs(idx - other) >= min_gap for other in reference_ids):
            reference_ids.append(idx)
    observation_cache = {idx: item for idx, item in observation_cache.items() if idx in reference_ids}
    references = []
    for idx in reference_ids:
        if idx not in observation_cache:
            ref_color, ref_depth, _, ref_intrinsics, _ = reference_dataset[idx]
            observation_cache[idx] = dict(
                id=idx, color=ref_color.detach().cpu().numpy() / 255.0,
                depth=ref_depth[..., 0].detach().cpu().numpy(),
                intrinsics=ref_intrinsics[:3, :3].detach().cpu().numpy())
        reference = dict(observation_cache[idx])
        reference['w2c'] = estimated_w2c(params, idx).detach().cpu().numpy()
        references.append(reference)
    result = tracker.track(
        curr_data['im'].permute(1, 2, 0).detach().cpu().numpy(),
        curr_data['depth'][0].detach().cpu().numpy(),
        curr_data['intrinsics'].detach().cpu().numpy(),
        estimated_w2c(params, time_idx).detach().cpu().numpy(), references)
    constraints = prepare_feature_constraints(
        result, curr_data['intrinsics'], curr_data['depth'].shape[-2:], feature_config)
    if result['accepted'] and constraints is not None:
        pose = torch.as_tensor(result['w2c'], device=params['cam_trans'].device,
                               dtype=params['cam_trans'].dtype)
        with torch.no_grad():
            params['cam_unnorm_rots'][..., time_idx] = matrix_to_quaternion(pose[:3, :3]).unsqueeze(0)
            params['cam_trans'][..., time_idx] = pose[:3, 3]
        curr_data['feature_constraints'] = constraints
    elif result['accepted']:
        result['accepted'] = False
        result['stats']['reason'] = 'invalid_fixed_correspondences'
    result['stats']['requested_reference_ids'] = reference_ids
    return result, observation_cache


def feature_candidate_supported(variables, curr_data, feature_config):
    constraints = curr_data.get('feature_constraints')
    if constraints is None or not feature_config.get('gate_candidates', True):
        return True
    return feature_pose_supported(variables.get('feature_stats', {}), constraints)


def tracking_support_ok(variables, tracking_config, initial_support):
    """Do not reward candidates that lower loss by losing correspondences."""
    rendered = variables.get('tracking_valid_pixels', 0)
    geometric = variables.get('geometry_stats', {}).get('valid_correspondences', 0)
    active = variables.get('geometry_stats', {}).get('active_references', 0)
    minimum = tracking_config.get('min_valid_pixels', 32)
    if rendered < minimum and active == 0:
        return False
    if not tracking_config.get('normalize_losses', False):
        return True
    retention = tracking_config.get('min_support_retention', 0.5)
    return (rendered >= retention * initial_support['rendered']
            and geometric >= retention * initial_support['geometric'])


def initialize_camera_pose(params, curr_time_idx, forward_prop, se3_forward_prop=False):
    with torch.no_grad():
        if curr_time_idx > 1 and forward_prop and se3_forward_prop:
            previous = estimated_w2c(params, curr_time_idx - 1)
            before_previous = estimated_w2c(params, curr_time_idx - 2)
            predicted = previous @ torch.linalg.inv(before_previous) @ previous
            params['cam_unnorm_rots'][..., curr_time_idx] = matrix_to_quaternion(predicted[:3, :3]).unsqueeze(0)
            params['cam_trans'][..., curr_time_idx] = predicted[:3, 3]
        elif curr_time_idx > 1 and forward_prop:
            # Initialize the camera pose for the current frame based on a constant velocity model
            # Rotation
            prev_rot1 = F.normalize(params['cam_unnorm_rots'][..., curr_time_idx-1].detach())
            prev_rot2 = F.normalize(params['cam_unnorm_rots'][..., curr_time_idx-2].detach())
            new_rot = F.normalize(prev_rot1 + (prev_rot1 - prev_rot2))
            params['cam_unnorm_rots'][..., curr_time_idx] = new_rot.detach()
            # Translation
            prev_tran1 = params['cam_trans'][..., curr_time_idx-1].detach()
            prev_tran2 = params['cam_trans'][..., curr_time_idx-2].detach()
            new_tran = prev_tran1 + (prev_tran1 - prev_tran2)
            params['cam_trans'][..., curr_time_idx] = new_tran.detach()
        else:
            # Initialize the camera pose for the current frame
            params['cam_unnorm_rots'][..., curr_time_idx] = params['cam_unnorm_rots'][..., curr_time_idx-1].detach()
            params['cam_trans'][..., curr_time_idx] = params['cam_trans'][..., curr_time_idx-1].detach()
    
    return params


def convert_params_to_store(params):
    params_to_store = {}
    for k, v in params.items():
        if isinstance(v, torch.Tensor):
            params_to_store[k] = v.detach().clone()
        else:
            params_to_store[k] = v
    return params_to_store


def rgbd_slam(config: dict):
    # timer = Timer()
    # timer.start()
    
    # Print Config
    print("Loaded Config:")
    if "use_depth_loss_thres" not in config['tracking']:
        config['tracking']['use_depth_loss_thres'] = False
        config['tracking']['depth_loss_thres'] = 100000
    if "visualize_tracking_loss" not in config['tracking']:
        config['tracking']['visualize_tracking_loss'] = False
    rgb_loss_weights = tuple(float(weight) for weight in
                             config['mapping'].get('rgb_loss_weights', (0.8, 0.2)))
    if (len(rgb_loss_weights) != 2 or not all(0 <= weight <= 1 for weight in rgb_loss_weights)
            or abs(sum(rgb_loss_weights) - 1.0) > 1e-9):
        raise ValueError("mapping.rgb_loss_weights must contain L1 and SSIM weights summing to 1")
    depth_loss_params = config['mapping'].setdefault('depth_loss_params', {})
    for name, default_value in DEFAULT_DEPTH_LOSS_PARAMS.items():
        depth_loss_params.setdefault(name, default_value)
    print(f"{config}")

    # Create Output Directories
    output_dir = os.path.join(config["workdir"], config["run_name"])
    eval_dir = os.path.join(output_dir, "eval")
    os.makedirs(eval_dir, exist_ok=True)

    # Get Device
    device = torch.device(config["primary_device"])

    # Load Dataset
    print("Loading Dataset ...")
    dataset_config = config["data"]
    if 'distance_keyframe_selection' not in config:
        config['distance_keyframe_selection'] = False
    if config['distance_keyframe_selection']:
        print("Using CDF Keyframe Selection. Note that \'mapping window size\' is useless.")
        if 'distance_current_frame_prob' not in config:
            config['distance_current_frame_prob'] = 0.5
    if 'gaussian_simplification' not in config:
        config['gaussian_simplification'] = True # simplified in paper
    if not config['gaussian_simplification']:
        print("Using Full Gaussian Representation, which may cause unstable optimization if not fully optimized.")
    if "gradslam_data_cfg" not in dataset_config:
        gradslam_data_cfg = {}
        gradslam_data_cfg["dataset_name"] = dataset_config["dataset_name"]
    else:
        gradslam_data_cfg = load_dataset_config(dataset_config["gradslam_data_cfg"])
    if "train_or_test" not in dataset_config:
        dataset_config["train_or_test"] = 'all'
    if "preload" not in dataset_config:
        dataset_config["preload"] = False
    if "ignore_bad" not in dataset_config:
        dataset_config["ignore_bad"] = False
    if "use_train_split" not in dataset_config:
        dataset_config["use_train_split"] = True
    if "densification_image_height" not in dataset_config:
        dataset_config["densification_image_height"] = dataset_config["desired_image_height"]
        dataset_config["densification_image_width"] = dataset_config["desired_image_width"]
        seperate_densification_res = False
    else:
        if dataset_config["densification_image_height"] != dataset_config["desired_image_height"] or \
            dataset_config["densification_image_width"] != dataset_config["desired_image_width"]:
            seperate_densification_res = True
        else:
            seperate_densification_res = False
    if "tracking_image_height" not in dataset_config:
        dataset_config["tracking_image_height"] = dataset_config["desired_image_height"]
        dataset_config["tracking_image_width"] = dataset_config["desired_image_width"]
        seperate_tracking_res = False
    else:
        if dataset_config["tracking_image_height"] != dataset_config["desired_image_height"] or \
            dataset_config["tracking_image_width"] != dataset_config["desired_image_width"]:
            seperate_tracking_res = True
        else:
            seperate_tracking_res = False
    # Poses are relative to the first frame
    dataset = get_dataset(
        config_dict=gradslam_data_cfg,
        basedir=dataset_config["basedir"],
        sequence=os.path.basename(dataset_config["sequence"]),
        start=dataset_config["start"],
        end=dataset_config["end"],
        stride=dataset_config["stride"],
        desired_height=dataset_config["desired_image_height"],
        desired_width=dataset_config["desired_image_width"],
        device=device,
        relative_pose=True,
        ignore_bad=dataset_config["ignore_bad"],
        use_train_split=dataset_config["use_train_split"],
        train_or_test=dataset_config["train_or_test"]
    )
    num_frames = dataset_config["num_frames"]
    if num_frames == -1:
        num_frames = len(dataset)

    if dataset_config["train_or_test"] == 'train': # kind of ill implementation here. train_or_test should be 'all' or 'train'. If 'test', you view test set as full dataset.
        eval_dataset = get_dataset(
            config_dict=gradslam_data_cfg,
            basedir=dataset_config["basedir"],
            sequence=os.path.basename(dataset_config["sequence"]),
            start=dataset_config["start"],
            end=dataset_config["end"],
            stride=dataset_config["stride"],
            desired_height=dataset_config["desired_image_height"], # if you eval, you should keep reso as raw image.
            desired_width=dataset_config["desired_image_width"],
            device=device,
            relative_pose=True,
            ignore_bad=dataset_config["ignore_bad"],
            use_train_split=dataset_config["use_train_split"],
            train_or_test='test'
        )
    # Init seperate dataloader for densification if required
    if seperate_densification_res:
        densify_dataset = get_dataset(
            config_dict=gradslam_data_cfg,
            basedir=dataset_config["basedir"],
            sequence=os.path.basename(dataset_config["sequence"]),
            start=dataset_config["start"],
            end=dataset_config["end"],
            stride=dataset_config["stride"],
            desired_height=dataset_config["densification_image_height"],
            desired_width=dataset_config["densification_image_width"],
            device=device,
            relative_pose=True,
            preload = dataset_config["preload"],
            ignore_bad=dataset_config["ignore_bad"],
            use_train_split=dataset_config["use_train_split"],
            train_or_test=dataset_config["train_or_test"]
        )
        # Initialize Parameters, Canonical & Densification Camera parameters
        params, variables, intrinsics, first_frame_w2c, cam, \
            densify_intrinsics, densify_cam = initialize_first_timestep(dataset, num_frames,
                                                                        config['scene_radius_depth_ratio'],
                                                                        config['mean_sq_dist_method'],
                                                                        densify_dataset=densify_dataset, 
                                                                        use_simplification=config['gaussian_simplification'])                                                                                                                  
    else:
        # Initialize Parameters & Canoncial Camera parameters
        params, variables, intrinsics, first_frame_w2c, cam = initialize_first_timestep(dataset, num_frames, 
                                                                                        config['scene_radius_depth_ratio'],
                                                                                        config['mean_sq_dist_method'], 
                                                                                        use_simplification=config['gaussian_simplification'])
    
    # Init seperate dataloader for tracking if required
    if seperate_tracking_res:
        tracking_dataset = get_dataset(
            config_dict=gradslam_data_cfg,
            basedir=dataset_config["basedir"],
            sequence=os.path.basename(dataset_config["sequence"]),
            start=dataset_config["start"],
            end=dataset_config["end"],
            stride=dataset_config["stride"],
            desired_height=dataset_config["tracking_image_height"],
            desired_width=dataset_config["tracking_image_width"],
            device=device,
            relative_pose=True,
            preload = dataset_config["preload"],
            ignore_bad=dataset_config["ignore_bad"],
            use_train_split=dataset_config["use_train_split"],
            train_or_test=dataset_config["train_or_test"]
        )
        tracking_color, _, _, tracking_intrinsics, _ = tracking_dataset[0]
        tracking_color = tracking_color.permute(2, 0, 1) / 255 # (H, W, C) -> (C, H, W)
        tracking_intrinsics = tracking_intrinsics[:3, :3]
        tracking_cam = setup_camera(tracking_color.shape[2], tracking_color.shape[1], 
                                    tracking_intrinsics.cpu().numpy(), first_frame_w2c.detach().cpu().numpy(), 
                                    use_simplification=config['gaussian_simplification'])
    
    # Initialize list to keep track of Keyframes
    keyframe_list = []
    keyframe_time_indices = []
    geometry_config = config['tracking'].get('geometry', {})
    geometry_cache = {}
    feature_config = config['tracking'].get('feature_pose', {})
    feature_observation_cache = {}
    feature_tracker = None
    if feature_config.get('enabled', False):
        from utils.feature_pose import FeaturePoseTracker
        feature_tracker = FeaturePoseTracker(feature_config)
    
    # Init Variables to keep track of ground truth poses and runtimes
    gt_w2c_all_frames = []
    tracking_iter_time_sum = 0
    tracking_iter_time_count = 0
    mapping_iter_time_sum = 0
    mapping_iter_time_count = 0
    tracking_frame_time_sum = 0
    tracking_frame_time_count = 0
    mapping_frame_time_sum = 0
    mapping_frame_time_count = 0

    # Load Checkpoint
    if config['load_checkpoint']:
        checkpoint_time_idx = config['checkpoint_time_idx']
        print(f"Loading Checkpoint for Frame {checkpoint_time_idx}")
        ckpt_path = os.path.join(config['workdir'], config['run_name'], f"params{checkpoint_time_idx}.npz")
        params = dict(np.load(ckpt_path, allow_pickle=True))
        params = {k: torch.tensor(params[k]).cuda().float().requires_grad_(True) for k in params.keys()}
        variables['max_2D_radius'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        variables['means2D_gradient_accum'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        variables['denom'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        variables['timestep'] = torch.zeros(params['means3D'].shape[0]).cuda().float()
        # Load the keyframe time idx list
        keyframe_time_indices = np.load(os.path.join(config['workdir'], config['run_name'], f"keyframe_time_indices{checkpoint_time_idx}.npy"))
        keyframe_time_indices = keyframe_time_indices.tolist()
        # Update the ground truth poses list
        for time_idx in range(checkpoint_time_idx):
            # Load RGBD frames incrementally instead of all frames
            color, depth,flow, _, gt_pose = dataset[time_idx]
            # Process poses
            gt_w2c = torch.linalg.inv(gt_pose)
            gt_w2c_all_frames.append(gt_w2c)
            # Initialize Keyframe List
            if time_idx in keyframe_time_indices:
                # Get the estimated rotation & translation
                curr_cam_rot = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
                curr_cam_tran = params['cam_trans'][..., time_idx].detach()
                curr_w2c = torch.eye(4).cuda().float()
                curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
                curr_w2c[:3, 3] = curr_cam_tran
                # Initialize Keyframe Info
                color = color.permute(2, 0, 1) / 255
                depth = depth.permute(2, 0, 1)
                flow = flow.permute(2, 0, 1)
                curr_keyframe = {'id': time_idx, 'est_w2c': curr_w2c, 'color': color, 'depth': depth,'flow': flow, 'prev_im': dataset[time_idx-1][0].permute(2, 0, 1) / 255 if time_idx > 0 else color}
                # Add to keyframe list
                keyframe_list.append(curr_keyframe)
    else:
        checkpoint_time_idx = 0
    
    # timer.lap("all the config")
    
    last_kf_time = keyframe_time_indices[-1] if keyframe_time_indices else 0
    # Iterate over Scan
    for time_idx in tqdm(range(checkpoint_time_idx, num_frames)):
        
        # timer.lap("iterating over frame "+str(time_idx), 0)
        
        print() # always show global iteration
        # Load RGBD frames incrementally instead of all frames
        color, depth,flow, _, gt_pose = dataset[time_idx]
        # Process poses
        gt_w2c = torch.linalg.inv(gt_pose)
        # Process RGB-D Data
        color = color.permute(2, 0, 1) / 255
        depth = depth.permute(2, 0, 1)
        flow = flow.permute(2, 0, 1)
        gt_w2c_all_frames.append(gt_w2c)
        curr_gt_w2c = gt_w2c_all_frames
        # Optimize only current time step for tracking
        iter_time_idx = time_idx
        # Initialize Mapping Data for selected frame
        
        curr_data = {'cam': cam, 'im': color, 'depth': depth,  'flow': flow, 'id': iter_time_idx, 'intrinsics': intrinsics, 
                     'w2c': first_frame_w2c, 'iter_gt_w2c_list': curr_gt_w2c}
        if time_idx == 0:
            curr_data['prev_im'] = color       
        else:
            curr_data['prev_im'] = dataset[time_idx-1][0].permute(2, 0, 1) / 255


        # Initialize Data for Tracking
        if seperate_tracking_res:
            tracking_color, tracking_depth, tracking_flow, _, _ = tracking_dataset[time_idx]
            tracking_color = tracking_color.permute(2, 0, 1) / 255
            tracking_depth = tracking_depth.permute(2, 0, 1)
            tracking_curr_data = {'cam': tracking_cam, 'im': tracking_color, 'depth': tracking_depth, 'id': iter_time_idx,
                                  'flow': tracking_flow.permute(2, 0, 1),
                                  'prev_im': tracking_dataset[time_idx - 1][0].permute(2, 0, 1) / 255 if time_idx > 0 else tracking_color,
                                  'intrinsics': tracking_intrinsics, 'w2c': first_frame_w2c, 'iter_gt_w2c_list': curr_gt_w2c}
        else:
            tracking_curr_data = curr_data

        tracking_start_time = time.time()
        if geometry_config.get('enabled', False) and time_idx > 0:
            # Previous observation plus recent keyframes anchor the current pose.
            # The cache is bounded by max_references, independent of sequence length.
            reference_ids = [time_idx - 1]
            max_references = max(1, int(geometry_config.get('max_references', 2)))
            for keyframe in reversed(keyframe_list):
                if len(reference_ids) >= max_references:
                    break
                if keyframe['id'] not in reference_ids:
                    reference_ids.append(keyframe['id'])
            reference_dataset = tracking_dataset if seperate_tracking_res else dataset
            geometry_cache = {idx: ref for idx, ref in geometry_cache.items() if idx in reference_ids}
            for reference_id in reference_ids:
                reference_pose = estimated_w2c(params, reference_id).detach()
                if reference_id not in geometry_cache:
                    reference_color, reference_depth, _, _, _ = reference_dataset[reference_id]
                    geometry_cache[reference_id] = prepare_geometry_reference(
                        reference_depth.permute(2, 0, 1), reference_color.permute(2, 0, 1) / 255,
                        tracking_curr_data['intrinsics'], reference_pose, geometry_config)
                else:
                    geometry_cache[reference_id]['w2c'] = reference_pose
            tracking_curr_data['geometry_references'] = [geometry_cache[idx] for idx in reference_ids]

        # Optimization Iterations
        num_iters_mapping = config['mapping']['num_iters']
        
        # Initialize the camera pose for the current frame
        if time_idx > 0:
            params = initialize_camera_pose(params, time_idx, forward_prop=config['tracking']['forward_prop'],
                                            se3_forward_prop=config['tracking'].get('se3_forward_prop', False))

        feature_result = None
        if time_idx > 0 and not config['tracking']['use_gt_poses'] and feature_tracker is not None:
            feature_result, feature_observation_cache = initialize_feature_pose(
                params, time_idx, tracking_curr_data, tracking_dataset if seperate_tracking_res else dataset,
                keyframe_list, feature_tracker, feature_observation_cache, feature_config)

        # timer.lap("initialized data", 1)
        current_min_loss = 0.0
        current_keyframe_loss = 0.0
        current_info_gain = 0.0
        # Tracking
        if time_idx > 0 and not config['tracking']['use_gt_poses']:
            # Reset Optimizer & Learning Rates for tracking
            optimizer = initialize_optimizer(params, config['tracking']['lrs'])
            # Keep Track of Best Candidate Rotation & Translation
            candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()
            candidate_cam_tran = params['cam_trans'][..., time_idx].detach().clone()
            current_min_loss = float(1e20)
            current_keyframe_loss = float(1e20)
            best_geometry_stats = {}
            best_feature_stats = {}
            best_valid_pixels = 0
            initial_support = None
            # Tracking Optimization
            iter = 0
            do_continue_slam = False
            num_iters_tracking = config['tracking']['num_iters']
            progress_bar = tqdm(range(num_iters_tracking), desc=f"Tracking Time Step: {time_idx}")
            while True:
                iter_start_time = time.time()
                # Loss for current frame
                loss, variables, losses = get_loss(params, tracking_curr_data, variables, iter_time_idx, config['tracking']['loss_weights'],
                                                   config['tracking']['use_sil_for_loss'], config['tracking']['sil_thres'],
                                                   config['tracking']['use_l1'], config['tracking']['ignore_outlier_depth_loss'], tracking=True, 
                                                   plot_dir=eval_dir, visualize_tracking_loss=config['tracking']['visualize_tracking_loss'],
                                                   tracking_iteration=iter, tracking_config=config['tracking'])
                # Save the pose that actually produced this score, before Adam changes it.
                score = float(loss.detach())
                if initial_support is None:
                    initial_support = dict(rendered=variables.get('tracking_valid_pixels', 0),
                                           geometric=variables.get('geometry_stats', {}).get('valid_correspondences', 0))
                supported = tracking_support_ok(variables, config['tracking'], initial_support)
                feature_supported = feature_candidate_supported(variables, tracking_curr_data, feature_config)
                if supported and feature_supported and np.isfinite(score) and score < current_min_loss:
                    current_min_loss = score
                    current_keyframe_loss = float((loss - losses.get('feature', 0.0)).detach())
                    candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()
                    candidate_cam_tran = params['cam_trans'][..., time_idx].detach().clone()
                    best_geometry_stats = dict(variables.get('geometry_stats', {}))
                    best_feature_stats = dict(variables.get('feature_stats', {}))
                    best_valid_pixels = variables.get('tracking_valid_pixels', 0)
                if not np.isfinite(score) or not supported:
                    break
                # Backprop
                loss.backward()
                if any(not torch.isfinite(params[name].grad[..., time_idx]).all()
                       for name in ('cam_unnorm_rots', 'cam_trans') if params[name].grad is not None):
                    optimizer.zero_grad(set_to_none=True)
                    break
                # Optimizer Update
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    # Report Progress
                    if config['report_iter_progress']:
                        report_progress(params, tracking_curr_data, iter+1, progress_bar, iter_time_idx, sil_thres=config['tracking']['sil_thres'], tracking=True)
                    else:
                        progress_bar.update(1)
                # Update the runtime numbers
                iter_end_time = time.time()
                tracking_iter_time_sum += iter_end_time - iter_start_time
                tracking_iter_time_count += 1
                # Check if we should stop tracking
                iter += 1
                if iter >= num_iters_tracking:
                    if losses['depth'] < config['tracking']['depth_loss_thres'] and config['tracking']['use_depth_loss_thres']:
                        break
                    elif config['tracking']['use_depth_loss_thres'] and not do_continue_slam:
                        do_continue_slam = True
                        progress_bar = tqdm(range(num_iters_tracking), desc=f"Tracking Time Step: {time_idx}")
                        num_iters_tracking = 2*num_iters_tracking
                    else:
                        break

            progress_bar.close()
            # Score the final Adam update as well; its pre-update score cannot
            # be reused to select this different pose.
            final_loss, variables, final_losses = get_loss(
                params, tracking_curr_data, variables, time_idx, config['tracking']['loss_weights'],
                config['tracking']['use_sil_for_loss'], config['tracking']['sil_thres'],
                config['tracking']['use_l1'], config['tracking']['ignore_outlier_depth_loss'],
                tracking=True, tracking_config=config['tracking'])
            final_score = float(final_loss.detach())
            final_supported = tracking_support_ok(variables, config['tracking'], initial_support)
            final_feature_supported = feature_candidate_supported(variables, tracking_curr_data, feature_config)
            if final_supported and final_feature_supported and np.isfinite(final_score) and final_score < current_min_loss:
                current_min_loss = final_score
                current_keyframe_loss = float((final_loss - final_losses.get('feature', 0.0)).detach())
                candidate_cam_unnorm_rot = params['cam_unnorm_rots'][..., time_idx].detach().clone()
                candidate_cam_tran = params['cam_trans'][..., time_idx].detach().clone()
                best_geometry_stats = dict(variables.get('geometry_stats', {}))
                best_feature_stats = dict(variables.get('feature_stats', {}))
                best_valid_pixels = variables.get('tracking_valid_pixels', 0)
            del final_loss
            # Copy over the best candidate rotation & translation
            with torch.no_grad():
                params['cam_unnorm_rots'][..., time_idx] = candidate_cam_unnorm_rot
                params['cam_trans'][..., time_idx] = candidate_cam_tran
            if geometry_config.get('enabled', False):
                record = dict(frame=time_idx, loss=current_min_loss if current_min_loss < 1e20 else None,
                              accepted=current_min_loss < 1e20, valid_render_pixels=best_valid_pixels,
                              reference_ids=reference_ids, **best_geometry_stats)
                with open(os.path.join(output_dir, 'tracking_geometry.jsonl'), 'a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
            if feature_result is not None:
                constraints = tracking_curr_data.get('feature_constraints')
                record = dict(frame=time_idx, pnp_accepted=feature_result['accepted'],
                              renderer_candidate_accepted=current_min_loss < 1e20,
                              pnp=feature_result['stats'], selected_reprojection=best_feature_stats,
                              keyframe_loss=current_keyframe_loss if current_keyframe_loss < 1e20 else None,
                              max_reprojection_rmse=constraints['max_rmse'] if constraints else None)
                with open(os.path.join(output_dir, 'tracking_features.jsonl'), 'a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
        elif time_idx > 0 and config['tracking']['use_gt_poses']:
            with torch.no_grad():
                # Get the ground truth pose relative to frame 0
                rel_w2c = curr_gt_w2c[-1]
                rel_w2c_rot = rel_w2c[:3, :3].unsqueeze(0).detach()
                rel_w2c_rot_quat = matrix_to_quaternion(rel_w2c_rot)
                rel_w2c_tran = rel_w2c[:3, 3].detach()
                # Update the camera parameters
                params['cam_unnorm_rots'][..., time_idx] = rel_w2c_rot_quat
                params['cam_trans'][..., time_idx] = rel_w2c_tran
        # Update the runtime numbers
        tracking_end_time = time.time()
        tracking_frame_time_sum += tracking_end_time - tracking_start_time
        tracking_frame_time_count += 1

        # timer.lap("tracking done", 2)

        # Information gain belongs to the current frame, including frames without mapping.
        current_info_gain = 0
        # Densification & KeyFrame-based Mapping
        if time_idx == 0 or (time_idx+1) % config['map_every'] == 0:
            # Densification
            if config['mapping']['add_new_gaussians'] and time_idx > 0:
                # Setup Data for Densification
                if seperate_densification_res:
                    # Load RGBD frames incrementally instead of all frames
                    densify_color, densify_depth, _, _, _ = densify_dataset[time_idx]
                    densify_color = densify_color.permute(2, 0, 1) / 255
                    densify_depth = densify_depth.permute(2, 0, 1)
                    densify_curr_data = {'cam': densify_cam, 'im': densify_color, 'depth': densify_depth, 'id': time_idx, 
                                 'intrinsics': densify_intrinsics, 'w2c': first_frame_w2c, 'iter_gt_w2c_list': curr_gt_w2c}
                else:
                    densify_curr_data = curr_data

                # delete floating gaussians
                # params, variables = remove_floating_gaussians(params, variables, densify_curr_data, time_idx)
                
                # Add new Gaussians to the scene based on the Silhouette
                params, variables , current_info_gain= add_new_gaussians(params, variables, densify_curr_data, 
                                                      config['mapping']['sil_thres'], time_idx,
                                                      config['mean_sq_dist_method'], 
                                                      config['gaussian_simplification'],
                                                      depth_error_multiplier=config['mapping'].get('add_depth_error_multiplier', 20))
            else:
                current_info_gain = 0
            if not config['distance_keyframe_selection']:
                with torch.no_grad():
                    # Get the current estimated rotation & translation
                    curr_cam_rot = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
                    curr_cam_tran = params['cam_trans'][..., time_idx].detach()
                    curr_w2c = torch.eye(4).cuda().float()
                    curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
                    curr_w2c[:3, 3] = curr_cam_tran
                    # Select Keyframes for Mapping
                    num_keyframes = config['mapping_window_size']-2
                    selection_config = config.get('keyframe_selection', {})
                    selected_keyframes = keyframe_selection_overlap(
                        depth, curr_w2c, intrinsics, keyframe_list[:-1], num_keyframes,
                        pixels=selection_config.get('pixels', 1600),
                        edge_pixels=selection_config.get('edge_pixels', 20),
                        min_overlap=selection_config.get('min_overlap', 0.0))
                    selected_time_idx = [keyframe_list[frame_idx]['id'] for frame_idx in selected_keyframes]
                    if len(keyframe_list) > 0:
                        # Add last keyframe to the selected keyframes
                        selected_time_idx.append(keyframe_list[-1]['id'])
                        selected_keyframes.append(len(keyframe_list)-1)
                    # Add current frame to the selected keyframes
                    selected_time_idx.append(time_idx)
                    selected_keyframes.append(-1)
                    # Print the selected keyframes
                    print(f"\nSelected Keyframes at Frame {time_idx}: {selected_time_idx}")

            # Reset Optimizer & Learning Rates for Full Map Optimization
            optimizer = initialize_optimizer(params, config['mapping']['lrs']) 

            # timer.lap("Densification Done at frame "+str(time_idx), 3)

            # Mapping
            mapping_start_time = time.time()
            if num_iters_mapping > 0:
                progress_bar = tqdm(range(num_iters_mapping), desc=f"Mapping Time Step: {time_idx}")
                
            actural_keyframe_ids = []
            for iter in range(num_iters_mapping):
                iter_start_time = time.time()
                if not config['distance_keyframe_selection']:
                    # Randomly select a frame until current time step amongst keyframes
                    rand_idx = np.random.randint(0, len(selected_keyframes))
                    selected_rand_keyframe_idx = selected_keyframes[rand_idx]
                    actural_keyframe_ids.append(selected_rand_keyframe_idx)
                    if selected_rand_keyframe_idx == -1:
                        # Use Current Frame Data
                        iter_time_idx = time_idx
                        iter_color = color
                        iter_depth = depth
                        iter_flow = flow
                        iter_prev_im = curr_data['prev_im']
                    else:
                        # Use Keyframe Data
                        iter_time_idx = keyframe_list[selected_rand_keyframe_idx]['id']
                        iter_color = keyframe_list[selected_rand_keyframe_idx]['color']
                        iter_depth = keyframe_list[selected_rand_keyframe_idx]['depth']
                        iter_flow = keyframe_list[selected_rand_keyframe_idx]['flow']
                        iter_prev_im = keyframe_list[selected_rand_keyframe_idx]['prev_im']
                else:
                    if len(actural_keyframe_ids) == 0:
                        if len(keyframe_list) > 0:
                            curr_position = params['cam_trans'][..., time_idx].detach().cpu()
                            actural_keyframe_ids = keyframe_selection_distance(time_idx, curr_position, keyframe_list, config['distance_current_frame_prob'], num_iters_mapping)
                        else:
                            actural_keyframe_ids = [0] * num_iters_mapping
                        print(f"\nUsed Frames for mapping at Frame {time_idx}: {[keyframe_list[i]['id'] if i != len(keyframe_list) else 'curr' for i in actural_keyframe_ids]}")

                    selected_keyframe_ids = actural_keyframe_ids[iter]

                    if selected_keyframe_ids == len(keyframe_list):
                        # Use Current Frame Data
                        iter_time_idx = time_idx
                        iter_color = color
                        iter_depth = depth
                        iter_flow = flow
                        iter_prev_im = curr_data['prev_im']                         
                    else:
                        # Use Keyframe Data
                        iter_time_idx = keyframe_list[selected_keyframe_ids]['id']
                        iter_color = keyframe_list[selected_keyframe_ids]['color']
                        iter_depth = keyframe_list[selected_keyframe_ids]['depth']
                        iter_flow = keyframe_list[selected_keyframe_ids]['flow']
                        iter_prev_im = keyframe_list[selected_keyframe_ids]['prev_im']
                    
                iter_gt_w2c = gt_w2c_all_frames[:iter_time_idx+1]
                iter_data = {'cam': cam, 'im': iter_color, 'depth': iter_depth, 'flow': iter_flow, 'id': iter_time_idx, 'prev_im': iter_prev_im,
                             'intrinsics': intrinsics, 'w2c': first_frame_w2c, 'iter_gt_w2c_list': iter_gt_w2c}
                # Loss for current frame
                loss, variables, losses = get_loss(params, iter_data, variables, iter_time_idx, config['mapping']['loss_weights'],
                                                config['mapping']['use_sil_for_loss'], config['mapping']['sil_thres'],
                                                config['mapping']['use_l1'], config['mapping']['ignore_outlier_depth_loss'], mapping=True,
                                                depth_loss_params=config['mapping']['depth_loss_params'],
                                                rgb_loss_weights=rgb_loss_weights)
                # Backprop
                loss.backward()
                with torch.no_grad():
                    # Prune Gaussians
                    if config['mapping']['prune_gaussians']:
                        params, variables = prune_gaussians(params, variables, optimizer, iter, config['mapping']['pruning_dict'])
                    # Gaussian-Splatting's Gradient-based Densification
                    if config['mapping']['use_gaussian_splatting_densification']:
                        params, variables = densify(params, variables, optimizer, iter, config['mapping']['densify_dict'])
                    # Optimizer Update
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    # Report Progress
                    if config['report_iter_progress']:
                        report_progress(params, iter_data, iter+1, progress_bar, iter_time_idx, sil_thres=config['mapping']['sil_thres'], 
                                        mapping=True, online_time_idx=time_idx)
                    else:
                        progress_bar.update(1)
                # Update the runtime numbers
                iter_end_time = time.time()
                mapping_iter_time_sum += iter_end_time - iter_start_time
                mapping_iter_time_count += 1
            if num_iters_mapping > 0:
                progress_bar.close()
            # Update the runtime numbers
            mapping_end_time = time.time()
            mapping_frame_time_sum += mapping_end_time - mapping_start_time
            mapping_frame_time_count += 1

            if time_idx == 0 or (time_idx+1) % config['report_global_progress_every'] == 0:
                try:
                    # Report Mapping Progress
                    progress_bar = tqdm(range(1), desc=f"Mapping Result Time Step: {time_idx}")
                    with torch.no_grad():
                        report_progress(params, curr_data, 1, progress_bar, time_idx, sil_thres=config['mapping']['sil_thres'], 
                                        mapping=True, online_time_idx=time_idx)
                    progress_bar.close()
                except:
                    ckpt_output_dir = os.path.join(config["workdir"], config["run_name"])
                    save_params_ckpt(params, ckpt_output_dir, time_idx)
                    print('Failed to evaluate trajectory.')
        
        if time_idx == 0:
            last_kf_time = 0
            
        time_since_last_kf = time_idx - last_kf_time

        insertion_config = config.get('keyframe_insertion', {})
        is_high_info_gain = current_info_gain > insertion_config.get('info_threshold', 500)
        is_tracking_struggling = current_keyframe_loss > config['tracking'].get('keyframe_loss_threshold', 0.5)

        if (
            time_idx == 0
            or (config['tracking'].get('normalize_losses', False) and time_since_last_kf >= config['keyframe_every'])
            or (is_high_info_gain and time_since_last_kf > insertion_config.get('info_gap', 3))
            or (is_tracking_struggling and time_since_last_kf > insertion_config.get('loss_gap', 5))
            or (time_idx == num_frames - 2)
        ):
            if (not torch.isinf(curr_gt_w2c[-1]).any()) and (not torch.isnan(curr_gt_w2c[-1]).any()):
                with torch.no_grad():
                    curr_cam_rot = F.normalize(params['cam_unnorm_rots'][..., time_idx].detach())
                    curr_cam_tran = params['cam_trans'][..., time_idx].detach()

                    curr_w2c = torch.eye(4).cuda().float()
                    curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
                    curr_w2c[:3, 3] = curr_cam_tran

                    curr_keyframe = {
                        'id': time_idx,
                        'est_w2c': curr_w2c,
                        'color': color,
                        'depth': depth,
                        'flow': flow,
                        'prev_im': curr_data['prev_im'],
                    }
                    keyframe_list.append(curr_keyframe)
                    keyframe_time_indices.append(time_idx)

                last_kf_time = time_idx
        
        # Checkpoint every iteration
        if time_idx % config["checkpoint_interval"] == 0 and config['save_checkpoints']:
            ckpt_output_dir = os.path.join(config["workdir"], config["run_name"])
            save_params_ckpt(params, ckpt_output_dir, time_idx)
            np.save(os.path.join(ckpt_output_dir, f"keyframe_time_indices{time_idx}.npy"), np.array(keyframe_time_indices))
        

        torch.cuda.empty_cache()

    # timer.end()

    print("\nStarting Global Color Refinement...")
    print(len(keyframe_list))
    
    refine_lrs = {'rgb_colors': 0.001} 
    if 'feature_rest' in params:
        refine_lrs['feature_rest'] = 0.001 / 20.0
    
    
    color_param_groups = [{'params': [params['rgb_colors']], 'name': 'rgb_colors', 'lr': refine_lrs['rgb_colors']}]
    if 'feature_rest' in params:
        color_param_groups.append({'params': [params['feature_rest']], 'name': 'feature_rest', 'lr': refine_lrs['feature_rest']})
    
    refine_optimizer = torch.optim.Adam(color_param_groups, lr=0.0, eps=1e-15)
    
    
    if len(keyframe_list) > 0:
        iteration_total = 10000  
        progress_bar = tqdm(range(iteration_total), desc="Color Refinement")
        
        for iteration in range(iteration_total):
            
            rand_idx = random.randint(0, len(keyframe_list) - 1)
            selected_kf = keyframe_list[rand_idx]
            
            iter_time_idx = selected_kf['id']
            iter_color = selected_kf['color']
            iter_depth = selected_kf['depth']
            
            
            iter_gt_w2c = gt_w2c_all_frames[:iter_time_idx+1]
            iter_data = {'cam': cam, 'im': iter_color, 'depth': iter_depth, 'id': iter_time_idx, 
                         'intrinsics': intrinsics, 'w2c': first_frame_w2c, 'iter_gt_w2c_list': iter_gt_w2c}
            

            
            refine_loss_weights = config['mapping']['loss_weights'].copy()
            refine_loss_weights['depth'] = 0.0 
            refine_loss_weights['im'] = 1.0    
            
            loss, variables, _ = get_loss(
                params, iter_data, variables, iter_time_idx, refine_loss_weights,
                use_sil_for_loss=False, 
                sil_thres=config['mapping']['sil_thres'],
                use_l1=config['mapping']['use_l1'], 
                ignore_outlier_depth_loss=False, 
                mapping=True, 
                do_ba=False   
            )
            
            loss.backward()
            
            with torch.no_grad():
                refine_optimizer.step()
                refine_optimizer.zero_grad(set_to_none=True)
                
            progress_bar.update(1)
            
        progress_bar.close()
        print("Map Color Refinement Done.")
    else:
        print("No keyframes available for refinement.")

    # Compute Average Runtimes
    if tracking_iter_time_count == 0:
        tracking_iter_time_count = 1
        tracking_frame_time_count = 1
    if mapping_iter_time_count == 0:
        mapping_iter_time_count = 1
        mapping_frame_time_count = 1
    tracking_iter_time_avg = tracking_iter_time_sum / tracking_iter_time_count
    tracking_frame_time_avg = tracking_frame_time_sum / tracking_frame_time_count
    mapping_iter_time_avg = mapping_iter_time_sum / mapping_iter_time_count
    mapping_frame_time_avg = mapping_frame_time_sum / mapping_frame_time_count
    print(f"\nAverage Tracking/Iteration Time: {tracking_iter_time_avg*1000} ms")
    print(f"Average Tracking/Frame Time: {tracking_frame_time_avg} s")
    print(f"Average Mapping/Iteration Time: {mapping_iter_time_avg*1000} ms")
    print(f"Average Mapping/Frame Time: {mapping_frame_time_avg} s")
    with open(os.path.join(output_dir, "runtimes.txt"), "w") as f:
        f.write(f"Average Tracking/Iteration Time: {tracking_iter_time_avg*1000} ms\n")
        f.write(f"Average Tracking/Frame Time: {tracking_frame_time_avg} s\n")
        f.write(f"Average Mapping/Iteration Time: {mapping_iter_time_avg*1000} ms\n")
        f.write(f"Average Mapping/Frame Time: {mapping_frame_time_avg} s\n")
        f.write(f"Frame Time: {tracking_frame_time_avg + mapping_frame_time_avg} s\n")
    
    # Evaluate Final Parameters
    dataset = [dataset, eval_dataset, 'C3VD'] if dataset_config["train_or_test"] == 'train' else dataset
    with torch.no_grad():
        eval_save(dataset, params, eval_dir, sil_thres=config['mapping']['sil_thres'],
                mapping_iters=config['mapping']['num_iters'], add_new_gaussians=config['mapping']['add_new_gaussians'], dataset_name=gradslam_data_cfg["dataset_name"])

    # Add Camera Parameters to Save them
    params['timestep'] = variables['timestep']
    params['intrinsics'] = intrinsics.detach().cpu().numpy()
    params['w2c'] = first_frame_w2c.detach().cpu().numpy()
    params['org_width'] = dataset_config["desired_image_width"]
    params['org_height'] = dataset_config["desired_image_height"]
    params['gt_w2c_all_frames'] = []
    for gt_w2c_tensor in gt_w2c_all_frames:
        params['gt_w2c_all_frames'].append(gt_w2c_tensor.detach().cpu().numpy())
    params['gt_w2c_all_frames'] = np.stack(params['gt_w2c_all_frames'], axis=0)
    params['keyframe_time_indices'] = np.array(keyframe_time_indices)
    
    # Save Parameters
    save_params(params, output_dir)
    save_means3D(params['means3D'], output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("experiment", type=str, help="Path to experiment file")
    parser.add_argument("--lambda-si", type=float, default=None,
                        help="Scale-invariant depth loss parameter (default: 0.5)")
    parser.add_argument("--lambda-grad", type=float, default=None,
                        help="Depth gradient loss weight (default: 0.02)")
    parser.add_argument("--lambda-pearson", type=float, default=None,
                        help="Pearson depth loss weight (default: 0.1)")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Override config run_name; use a unique value for concurrent runs")
    # parser.add_argument("--online_vis", action="store_true", help="Visualize mapping renderings while running")

    args = parser.parse_args()

    experiment = SourceFileLoader(
        os.path.basename(args.experiment), args.experiment
    ).load_module()

    if args.run_name is not None:
        experiment.config['run_name'] = args.run_name

    depth_loss_params = experiment.config['mapping'].setdefault('depth_loss_params', {})
    cli_depth_loss_params = {
        'lambda_si': args.lambda_si,
        'lambda_grad': args.lambda_grad,
        'lambda_pearson': args.lambda_pearson,
    }
    for name, value in cli_depth_loss_params.items():
        if value is not None:
            depth_loss_params[name] = value
    for name, default_value in DEFAULT_DEPTH_LOSS_PARAMS.items():
        depth_loss_params.setdefault(name, default_value)

    # Prepare dir for visualization
    # if args.online_vis:
    #     vis_dir = './online_vis'
    #     os.makedirs(vis_dir, exist_ok=True)
    #     for filename in os.listdir(vis_dir):
    #         os.unlink(os.path.join(vis_dir, filename))

    # Set Experiment Seed
    seed_everything(seed=experiment.config['seed'])
    
    # Create Results Directory and Copy Config
    results_dir = os.path.join(
        experiment.config["workdir"], experiment.config["run_name"]
    )
    if not experiment.config['load_checkpoint']:
        os.makedirs(results_dir, exist_ok=True)
        shutil.copy(args.experiment, os.path.join(results_dir, "config.py"))
        with open(os.path.join(results_dir, "effective_config.txt"), "w", encoding="utf-8") as config_file:
            config_file.write(pformat(experiment.config, sort_dicts=False))

    rgbd_slam(experiment.config)
    
    plot_video(os.path.join(results_dir, 'eval', 'plots'), os.path.join(results_dir, 'keyframes'))
