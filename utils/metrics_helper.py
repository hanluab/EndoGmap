import torch
import lpips
import os
import glob
import cv2
import numpy as np
from pytorch_msssim import ms_ssim
from PIL import Image
from natsort import natsorted

lpips_model = lpips.LPIPS(net='alex')
    
def lsFile(folder_path, ext='png'):
    """
    bash like ls command to list files in a folder with a specific extension.
    """
    search_pattern = os.path.join(folder_path, '*.'+ext)
    files = glob.glob(search_pattern)
    sorted_files = natsorted(files)
    return sorted_files


def read_pose_file(pose_file):
    """
    Reads a pose file and extracts camera poses. Each pose is expected to be in a comma-separated format, representing a 4x4 transformation matrix.

    Args:
        pose_file: The file path to the pose file. The file should contain lines, each line representing a camera pose as 16 comma-separated floats that can be reshaped into a 4x4 matrix.

    Returns:
        poses: A list of 4x4 numpy arrays, each array representing a camera pose as extracted from the file.
    """
    
    with open(pose_file, 'r') as f:
        lines = f.readlines()
        poses = [np.array([float(x) for x in line.split(',')]).reshape(4, 4) for line in lines]
        if poses[-1][:3, 3].sum() == 0:
            poses = [pose.T for pose in poses]
            # for i in range(len(poses)):
            #     poses[i][:2, 3] *= -1 # this is for the niceslam coord
    return poses


def calculate_psnr(img1, img2):
    """Calculates the PSNR between two images.

    Args:
        img1: The first image: ndarray.
        img2: The second image: ndarray.

    Returns:
        The PSNR between the two images.
    """

    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')  # Avoid division by zero
    psnr = 10 * np.log10(255 ** 2 / mse)
    return psnr

def calculate_ssim(img1, img2):
    """
    Calculates the MS-SSIM between two images using PyTorch.

    Args:
        img1: The first image: ndarray.
        img2: The second image: ndarray.

    Returns:
        The MS-SSIM between the two images.
    """
    try:    
        down_scale = int(os.environ["DOWN_SCALE"])
    except KeyError:
        down_scale = 2
    if down_scale == 8:
        win_size=9
    else:
        win_size=9
    
    if np.max(img1) > 1:
        img1 = img1/255.0
        img2 = img2/255.0
    img1_tensor = torch.from_numpy(img1.transpose(2, 0, 1)).unsqueeze(0).float()
    img2_tensor = torch.from_numpy(img2.transpose(2, 0, 1)).unsqueeze(0).float()
    ms_ssim_value = ms_ssim(img1_tensor, img2_tensor, data_range=1.0, win_size=win_size)
    return ms_ssim_value.item()



def calculate_lpips(img1, img2):
    """Calculates the LPIPS between two images.

    Args:
        img1: The first image: ndarray.
        img2: The second image: ndarray.

    Returns:
        The LPIPS between the two images.
    """
    
    if np.max(img1) > 1:
        img1 = img1/255.0
        img2 = img2/255.0
        
    img1_tensor = torch.from_numpy(img1.transpose(2, 0, 1)).unsqueeze(0).float()
    img2_tensor = torch.from_numpy(img2.transpose(2, 0, 1)).unsqueeze(0).float()
    # LPIPS expects RGB inputs in [-1, 1].
    img1_tensor = img1_tensor * 2.0 - 1.0
    img2_tensor = img2_tensor * 2.0 - 1.0
    with torch.no_grad():
        lpips_distance = lpips_model(img1_tensor, img2_tensor)
    return lpips_distance.item()


def calculate_depth_rmse(depth1, depth2):
    """
    Calculates the RMSE (Root Mean Square Error) between two depth maps.

    Args:
        depth1: The first depth map as a NumPy array.
        depth2: The second depth map as a NumPy array.

    Returns:
        The RMSE value between the two depth maps.
    """
    
    valid = (
        np.isfinite(depth1)
        & np.isfinite(depth2)
        & (depth1 > 0)
        & (depth2 > 0)
    )
    if not np.any(valid):
        raise ValueError("No valid pixels for depth RMSE")
    mse = np.mean((depth1[valid] - depth2[valid]) ** 2)
    rmse = np.sqrt(mse)
    return rmse


def align(model, data):
    """Align two trajectories using the method of Horn (closed-form).

    Args:
        model -- first trajectory (3xn)
        data -- second trajectory (3xn)

    Returns:
        rot -- rotation matrix (3x3)
        trans -- translation vector (3x1)
        trans_error -- translational error per point (1xn)
    """
    
    np.set_printoptions(precision=3, suppress=True)
    model_zerocentered = model - model.mean(1).reshape((3,-1))
    data_zerocentered = data - data.mean(1).reshape((3,-1))

    W = np.zeros((3, 3))
    for column in range(model.shape[1]):
        W += np.outer(model_zerocentered[:,
                         column], data_zerocentered[:, column])
    U, d, Vh = np.linalg.linalg.svd(W.transpose())
    S = np.matrix(np.identity(3))
    if (np.linalg.det(U) * np.linalg.det(Vh) < 0):
        S[2, 2] = -1
    rot = U*S*Vh
    trans = data.mean(1).reshape((3,-1)) - rot * model.mean(1).reshape((3,-1))

    model_aligned = rot * model + trans
    alignment_error = model_aligned - data

    trans_error = np.sqrt(np.sum(np.multiply(
        alignment_error, alignment_error), 0)).A[0]

    return model_aligned, trans_error


def evaluate_ate(gt_traj, est_traj):
    """
    Input : 
        gt_traj: list of 4x4 matrices 
        est_traj: list of 4x4 matrices
        len(gt_traj) == len(est_traj)
    """
    
    if len(gt_traj) != len(est_traj):
        raise ValueError(
            f"Trajectory length mismatch: GT={len(gt_traj)}, EST={len(est_traj)}"
        )

    gt_traj_pts = [gt_traj[idx][:3,3] for idx in range(len(gt_traj))]
    est_traj_pts = [est_traj[idx][:3,3] for idx in range(len(est_traj))]

    gt_traj_pts  = np.array(gt_traj_pts).T
    est_traj_pts = np.array(est_traj_pts).T

    est_aligned, trans_error = align(est_traj_pts, gt_traj_pts)

    avg_trans_error = trans_error.mean()

    return avg_trans_error, gt_traj_pts, np.asarray(est_aligned)


def _select_test_files(all_gt_files, render_files, label):
    if not all_gt_files:
        raise FileNotFoundError(f"No ground-truth {label} files found")
    if not render_files:
        raise FileNotFoundError(f"No rendered {label} files found")

    test_gt_files = all_gt_files[7::8]
    if len(render_files) == len(all_gt_files):
        render_files = render_files[7::8]
    elif len(render_files) != len(test_gt_files):
        raise ValueError(
            f"{label} count mismatch: GT test={len(test_gt_files)}, "
            f"render={len(render_files)}, all GT={len(all_gt_files)}"
        )

    return test_gt_files, render_files


def _read_color(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to read RGB image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)


def _read_endoslam_depth(
    path,
    encoding,
    png_depth_scale,
    near,
    far,
    buffer_max,
):
    raw = np.asarray(Image.open(path))
    if raw.ndim == 3:
        if raw.shape[-1] not in (1, 3, 4):
            raise ValueError(f"Unsupported depth shape {raw.shape}: {path}")
        raw = raw[..., 0]
    if raw.ndim != 2:
        raise ValueError(f"Depth must be 2D after channel selection: {path}")

    raw = raw.astype(np.float32)
    if encoding == "scaled":
        if png_depth_scale <= 0:
            raise ValueError("png_depth_scale must be positive")
        return raw / png_depth_scale

    if encoding != "reversed_z":
        raise ValueError(f"Unsupported depth encoding: {encoding!r}")
    if near is None or far is None or not (0.0 < near < far):
        raise ValueError(
            "reversed_z requires valid near/far values with 0 < near < far"
        )
    if buffer_max <= 0:
        raise ValueError("depth_buffer_max must be positive")

    d = np.clip(raw / buffer_max, 0.0, 1.0)
    return (near * far) / (near + d * (far - near))


def _read_render_depth(path):
    # eval_helpers.py stores depth_m * 655.35 as uint16 TIFF.
    return np.asarray(Image.open(path), dtype=np.float32) / 655.35
        
        
def rgb_metrics(gt, render):
    """
    Calculates the Peak Signal-to-Noise Ratio (PSNR), Multi-Scale Structural Similarity Index (MS-SSIM), and Learned Perceptual Image Patch Similarity (LPIPS) metrics for RGB images between the ground truth and rendered images.

    Args:
        gt: The base directory containing 'color' subfolder for ground truth RGB images.
        render: The comparison directory containing 'color' subfolder for rendered RGB images.

    Returns:
        mean_psnr: The mean PSNR value across all compared RGB image pairs.
        mean_ssim: The mean MS-SSIM value across all compared RGB image pairs.
        mean_lpips: The mean LPIPS value across all compared RGB image pairs.
        psnr_list: A list of PSNR values for each pair of compared RGB images.
        ssim_list: A list of MS-SSIM values for each pair of compared RGB images.
        lpips_list: A list of LPIPS values for each pair of compared RGB images.
    """

    color_gt = os.path.join(gt, 'Frames')
    color_render = os.path.join(render, 'color')
    color_files1, color_files2 = _select_test_files(
        lsFile(color_gt),
        lsFile(color_render),
        "RGB",
    )

    psnr_list = []
    ssim_list = []
    lpips_list = []
    for gt_path, render_path in zip(color_files1, color_files2):
        gt_image = _read_color(gt_path)
        render_image = _read_color(render_path)
        if gt_image.shape[:2] != render_image.shape[:2]:
            gt_image = cv2.resize(
                gt_image,
                (render_image.shape[1], render_image.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
        psnr_list.append(calculate_psnr(gt_image, render_image))
        ssim_list.append(calculate_ssim(gt_image, render_image))
        lpips_list.append(calculate_lpips(gt_image, render_image))
    mean_psnr = np.mean(psnr_list)
    mean_ssim = np.mean(ssim_list)
    mean_lpips = np.mean(lpips_list)  

    return mean_psnr, mean_ssim, mean_lpips, psnr_list, ssim_list, lpips_list
    
def depth_metrics(
    gt,
    render,
    depth_encoding=None,
    png_depth_scale=None,
    depth_near=None,
    depth_far=None,
    depth_buffer_max=None,
):
    """
    Calculates the Root Mean Square Error (RMSE) for depth maps between the ground truth and rendered images.

    Args:
        gt: The base directory containing 'depth' subfolder for ground truth depth maps.
        render: The comparison directory containing 'depth' subfolder for rendered depth maps.

    Returns:
        mean_rmse: The mean RMSE value across all compared depth maps.
        rmse_list: A list of RMSE values for each pair of compared depth maps.
    """

    depth_gt = os.path.join(gt, 'Pixelwise Depths')
    depth_render = os.path.join(render, 'depth')
    depth_encoding = depth_encoding or os.getenv(
        "ENDOSLAM_DEPTH_ENCODING", "scaled"
    )
    if png_depth_scale is None:
        png_depth_scale = float(os.getenv("ENDOSLAM_PNG_DEPTH_SCALE", "100"))
    if depth_near is None and os.getenv("ENDOSLAM_DEPTH_NEAR") is not None:
        depth_near = float(os.environ["ENDOSLAM_DEPTH_NEAR"])
    if depth_far is None and os.getenv("ENDOSLAM_DEPTH_FAR") is not None:
        depth_far = float(os.environ["ENDOSLAM_DEPTH_FAR"])
    if depth_buffer_max is None:
        depth_buffer_max = float(os.getenv("ENDOSLAM_DEPTH_BUFFER_MAX", "255"))

    depth_files1, depth_files2 = _select_test_files(
        lsFile(depth_gt, 'png'),
        lsFile(depth_render, 'tiff'),
        "depth",
    )

    rmse_list = []
    for gt_path, render_path in zip(depth_files1, depth_files2):
        gt_depth = _read_endoslam_depth(
            gt_path,
            depth_encoding,
            float(png_depth_scale),
            depth_near,
            depth_far,
            float(depth_buffer_max),
        )
        render_depth = _read_render_depth(render_path)
        if gt_depth.shape != render_depth.shape:
            gt_depth = cv2.resize(
                gt_depth,
                (render_depth.shape[1], render_depth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        try:
            rmse_list.append(calculate_depth_rmse(gt_depth, render_depth))
        except ValueError:
            print("\nGT file:", gt_path, flush=True)
            print("Render file:", render_path, flush=True)

            for name, array in [
                ("GT decoded", gt_depth),
                ("Render decoded", render_depth),
                ("GT raw", np.asarray(Image.open(gt_path))),
                ("Render raw", np.asarray(Image.open(render_path))),
            ]:
                finite = np.isfinite(array)
                values = array[finite]
                print(
                    name,
                    "shape=", array.shape,
                    "dtype=", array.dtype,
                    "min=", values.min() if values.size else None,
                    "max=", values.max() if values.size else None,
                    "positive=", int((finite & (array > 0)).sum()),
                    flush=True,
                )
            raise
    mean_rmse = np.mean(rmse_list)
    
    return mean_rmse, rmse_list

def pose_metrics(gt_w2c_path, est_w2c_path, align_gt_path=None):
    """
    Calculates the Average Trajectory Error (ATE) between ground truth and estimated camera poses.

    Args:
        gt_w2c_path: File path to the ground truth camera poses. Each pose is expected to be in the format of a 4x4 matrix.
        est_w2c_path: File path to the estimated camera poses. Format is the same as for ground truth poses.

    Returns:
        ate: The average translational error (ATE) between the ground truth and estimated poses.
    """
    
    gt_w2c = read_pose_file(gt_w2c_path)
    est_w2c = read_pose_file(est_w2c_path)
    
    if align_gt_path is not None:
        gt_w2c = read_pose_file(align_gt_path)
        
    ate, gt, est = evaluate_ate(gt_w2c, est_w2c)

    return ate, np.array(gt), np.array(est)
