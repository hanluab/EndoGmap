import torch
from utils.slam_external import  build_rotation
def scale_invariant_depth_loss(pred, gt, mask, lambda_si=0.5, eps=1e-6):
    """
    pred, gt: [1, H, W]
    mask: [1, H, W] or [H, W]
    """
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    pred = pred[mask]
    gt = gt[mask]

    pred = torch.clamp(pred, min=eps)
    gt = torch.clamp(gt, min=eps)

    log_diff = torch.log(pred) - torch.log(gt)

    n = log_diff.numel()
    if n == 0:
        return torch.tensor(0.0, device=pred.device)

    loss = (
        log_diff.pow(2).mean()
        - lambda_si * log_diff.mean().pow(2)
    )
    return loss

def depth_gradient_loss(pred, gt, mask, eps=1e-6):
    """
    pred, gt: [1, H, W]
    mask: [1, H, W] or [H, W]
    """
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    pred = pred * mask
    gt = gt * mask

    # x gradient
    grad_pred_x = torch.abs(pred[:, :, 1:] - pred[:, :, :-1])
    grad_gt_x   = torch.abs(gt[:, :, 1:] - gt[:, :, :-1])
    mask_x = mask[:, :, 1:] & mask[:, :, :-1]

    # y gradient
    grad_pred_y = torch.abs(pred[:, 1:, :] - pred[:, :-1, :])
    grad_gt_y   = torch.abs(gt[:, 1:, :] - gt[:, :-1, :])
    mask_y = mask[:, 1:, :] & mask[:, :-1, :]

    loss_x = torch.abs(grad_pred_x - grad_gt_x)[mask_x].mean()
    loss_y = torch.abs(grad_pred_y - grad_gt_y)[mask_y].mean()

    return loss_x + loss_y

def pearson_depth_loss(pred, gt, mask, eps=1e-6):
    """
    Pearson correlation loss for depth
    loss = 1 - corr(pred, gt)

    pred, gt: [1, H, W]
    mask: [1, H, W] or [H, W]
    """
    if mask.dim() == 2:
        mask = mask.unsqueeze(0)

    pred = pred[mask]
    gt = gt[mask]

    if pred.numel() < 10:
        return torch.tensor(0.0, device=pred.device)

    pred_mean = pred.mean()
    gt_mean = gt.mean()

    pred_centered = pred - pred_mean
    gt_centered = gt - gt_mean

    numerator = torch.sum(pred_centered * gt_centered)
    denominator = (
        torch.sqrt(torch.sum(pred_centered ** 2) + eps) *
        torch.sqrt(torch.sum(gt_centered ** 2) + eps)
    )

    corr = numerator / denominator
    loss = 1.0 - corr
    return loss

def build_w2c_from_params(params, t):
    """
    Build world-to-camera matrix from your pose parameters.
    """
    curr_cam_rot = torch.nn.functional.normalize(params['cam_unnorm_rots'][..., t].detach())
    curr_cam_tran = params['cam_trans'][..., t].detach()
    curr_w2c = torch.eye(4).cuda().float()
    curr_w2c[:3, :3] = build_rotation(curr_cam_rot)
    curr_w2c[:3, 3] = curr_cam_tran
    return curr_w2c

def warp_and_flow(depth_src, c2w_src, params, index, intrinsics_tgt):

    _, H, W = depth_src.shape
    fx, fy = intrinsics_tgt[0, 0], intrinsics_tgt[1, 1]
    cx, cy = intrinsics_tgt[0, 2], intrinsics_tgt[1, 2]

    y, x = torch.meshgrid(torch.arange(H, device=depth_src.device), torch.arange(W, device=depth_src.device), indexing='ij')
    x_cam = (x - cx) * depth_src[0] / fx
    y_cam = (y - cy) * depth_src[0] / fy
    z_cam = depth_src[0]
    pts_cam_src = torch.stack([x_cam, y_cam, z_cam, torch.ones_like(z_cam)], dim=0).reshape(4, -1)
    pose_tgt_w2c= build_w2c_from_params(params, index - 1).detach().float().cuda()

    rel_pose = pose_tgt_w2c @ c2w_src 
    pts_cam_tgt = rel_pose @ pts_cam_src 

    z_tgt = pts_cam_tgt[2, :] + 1e-6
    x_proj = (pts_cam_tgt[0, :] * fx) / z_tgt + cx
    y_proj = (pts_cam_tgt[1, :] * fy) / z_tgt + cy

    x_proj = x_proj.reshape(H, W)
    y_proj = y_proj.reshape(H, W)

    induced_flow = torch.stack([x - x_proj, y - y_proj], dim=0)

    norm_x = (x_proj / (W - 1)) * 2 - 1
    norm_y = (y_proj / (H - 1)) * 2 - 1
    grid = torch.stack([norm_x, norm_y], dim=-1).unsqueeze(0)

    valid_mask = (x_proj >= 0) & (x_proj < W) & (y_proj >= 0) & (y_proj < H) & (z_tgt.reshape(H, W) > 0)
    return induced_flow, grid, valid_mask


def get_depth_smoothness_loss(depth, image):

    # depth: [1, H, W], image: [3, H, W]
    grad_depth_x = torch.abs(depth[:, :, :-1] - depth[:, :, 1:])
    grad_depth_y = torch.abs(depth[:, :-1, :] - depth[:, 1:, :])

    grad_img_x = torch.mean(torch.abs(image[:, :, :-1] - image[:, :, 1:]), dim=0, keepdim=True)
    grad_img_y = torch.mean(torch.abs(image[:, :-1, :] - image[:, 1:, :]), dim=0, keepdim=True)

    weight_x = torch.exp(-grad_img_x)
    weight_y = torch.exp(-grad_img_y)

    loss_x = grad_depth_x * weight_x
    loss_y = grad_depth_y * weight_y

    return loss_x.mean() + loss_y.mean()


# adapted from MiDaS
import torch
from torch import nn


def compute_scale_and_shift(prediction, target, mask):
    # system matrix: A = [[a_00, a_01], [a_10, a_11]]
    a_00 = torch.sum(mask * prediction * prediction, (1, 2))
    a_01 = torch.sum(mask * prediction, (1, 2))
    a_11 = torch.sum(mask, (1, 2))

    # right hand side: b = [b_0, b_1]
    b_0 = torch.sum(mask * prediction * target, (1, 2))
    b_1 = torch.sum(mask * target, (1, 2))

    # solution: x = A^-1 . b = [[a_11, -a_01], [-a_10, a_00]] / (a_00 * a_11 - a_01 * a_10) . b
    x_0 = torch.zeros_like(b_0)
    x_1 = torch.zeros_like(b_1)

    det = a_00 * a_11 - a_01 * a_01
    valid = det.nonzero()

    x_0[valid] = (a_11[valid] * b_0[valid] - a_01[valid] * b_1[valid]) / det[valid]
    x_1[valid] = (-a_01[valid] * b_0[valid] + a_00[valid] * b_1[valid]) / det[valid]

    return x_0, x_1


def reduction_batch_based(image_loss, M):
    # average of all valid pixels of the batch

    # avoid division by 0 (if sum(M) = sum(sum(mask)) = 0: sum(image_loss) = 0)
    divisor = torch.sum(M)

    if divisor == 0:
        return 0
    else:
        return torch.sum(image_loss) / divisor


def reduction_image_based(image_loss, M):
    # mean of average of valid pixels of an image

    # avoid division by 0 (if M = sum(mask) = 0: image_loss = 0)
    valid = M.nonzero()

    image_loss[valid] = image_loss[valid] / M[valid]

    return torch.mean(image_loss)


def mse_loss(prediction, target, mask, reduction=reduction_batch_based):

    M = torch.sum(mask, (1, 2))
    res = prediction - target
    image_loss = torch.sum(mask * res * res, (1, 2))

    return reduction(image_loss, 2 * M)


def gradient_loss(prediction, target, mask, reduction=reduction_batch_based):

    M = torch.sum(mask, (1, 2))

    diff = prediction - target
    diff = torch.mul(mask, diff)

    grad_x = torch.abs(diff[:, :, 1:] - diff[:, :, :-1])
    mask_x = torch.mul(mask[:, :, 1:], mask[:, :, :-1])
    grad_x = torch.mul(mask_x, grad_x)

    grad_y = torch.abs(diff[:, 1:, :] - diff[:, :-1, :])
    mask_y = torch.mul(mask[:, 1:, :], mask[:, :-1, :])
    grad_y = torch.mul(mask_y, grad_y)

    image_loss = torch.sum(grad_x, (1, 2)) + torch.sum(grad_y, (1, 2))

    return reduction(image_loss, M)


class MSELoss(nn.Module):
    def __init__(self, reduction="batch-based"):
        super().__init__()

        if reduction == "batch-based":
            self.__reduction = reduction_batch_based
        else:
            self.__reduction = reduction_image_based

    def forward(self, prediction, target, mask):
        return mse_loss(prediction, target, mask, reduction=self.__reduction)


class GradientLoss(nn.Module):
    def __init__(self, scales=4, reduction="batch-based"):
        super().__init__()

        if reduction == "batch-based":
            self.__reduction = reduction_batch_based
        else:
            self.__reduction = reduction_image_based

        self.__scales = scales

    def forward(self, prediction, target, mask):
        total = 0

        for scale in range(self.__scales):
            step = pow(2, scale)

            total += gradient_loss(
                prediction[:, ::step, ::step],
                target[:, ::step, ::step],
                mask[:, ::step, ::step],
                reduction=self.__reduction,
            )

        return total


class ScaleAndShiftInvariantLoss(nn.Module):
    def __init__(self, alpha=0.5, scales=4, reduction="batch-based"):
        super().__init__()
        self.__data_loss = MSELoss(reduction=reduction)
        self.__regularization_loss = GradientLoss(scales=scales, reduction=reduction)
        self.__alpha = alpha

        self.__prediction_ssi = None

    def forward(self, prediction, target, mask, keyframe_list=None):
        scale, shift = compute_scale_and_shift(prediction, target, mask)

        scale = scale.detach()
        shift = shift.detach()
        self.__prediction_ssi = scale.view(-1, 1, 1) * prediction + shift.view(-1, 1, 1)
        total = self.__data_loss(self.__prediction_ssi, target, mask)

        if self.__alpha > 0:
            total += self.__alpha * self.__regularization_loss(self.__prediction_ssi, target, mask)
        return total

    def __get_prediction_ssi(self):
        return self.__prediction_ssi

    prediction_ssi = property(__get_prediction_ssi)