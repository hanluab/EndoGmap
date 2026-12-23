"""Floating-point surface depth from 3D Gaussian maps and native 2D surfel maps."""
import importlib
import numpy as np
from scipy.spatial.transform import Rotation


def prepare_gaussian_parameters(params, backend='auto'):
    """Validate on CPU before selecting CUDA modules; never pad 2D disks to 3D."""
    keys = ('means3D', 'unnorm_rotations', 'log_scales', 'logit_opacities')
    missing = [key for key in keys if key not in params]
    if missing:
        raise ValueError(f'Missing Gaussian parameters: {missing}')
    values = {key: np.asarray(params[key], dtype=np.float32) for key in keys}
    shapes = ', '.join(f'{key}={value.shape}' for key, value in values.items())

    def fail(message):
        raise ValueError(f'{message}. Parameter shapes: {shapes}')

    means = values['means3D']
    if means.ndim != 2 or means.shape[1] != 3 or not len(means):
        fail('Expected nonempty means3D with shape (N,3)')
    count = len(means)
    rotations = values['unnorm_rotations']
    if rotations.shape != (count, 4):
        fail('Expected unnorm_rotations with shape (N,4), scalar-first quaternions')
    norms = np.linalg.norm(rotations.astype(np.float64), axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        fail('Zero Gaussian quaternion')
    log_scales = values['log_scales']
    if log_scales.ndim == 1 and len(log_scales) == count:
        log_scales = log_scales[:, None]
    if log_scales.ndim != 2 or log_scales.shape[0] != count or log_scales.shape[1] not in (1, 2, 3):
        fail('Expected log_scales with shape (N,1), (N,2), or (N,3)')
    if backend not in ('auto', '2d', '3d'):
        fail(f'Unknown rasterizer backend {backend!r}')
    selected = ('2d' if log_scales.shape[1] == 2 else '3d') if backend == 'auto' else backend
    dimensions = 2 if selected == '2d' else 3
    if log_scales.shape[1] not in (1, dimensions):
        fail(f'{selected} rasterizer requires {dimensions} scales per Gaussian; use --renderer-backend auto or the matching backend')
    if log_scales.shape[1] == 1:
        log_scales = np.repeat(log_scales, dimensions, axis=1)
    opacities = values['logit_opacities']
    if opacities.ndim == 1 and len(opacities) == count:
        opacities = opacities[:, None]
    if opacities.shape != (count, 1):
        fail('Expected logit_opacities with shape (N,1)')
    if not all(np.isfinite(value).all() for value in values.values()):
        fail('Nonfinite Gaussian parameters')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        scales = np.exp(log_scales)
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        fail('Gaussian scales overflowed or underflowed during exp(log_scales)')
    return selected, {
        'means': np.ascontiguousarray(means),
        'rotations': np.ascontiguousarray(rotations / norms, dtype=np.float32),
        'scales': np.ascontiguousarray(scales),
        'opacity_logits': np.ascontiguousarray(opacities),
    }


def load_rasterizer_module(backend):
    name = 'diff_surfel_rasterization' if backend == '2d' else 'diff_gaussian_rasterization'
    try:
        return importlib.import_module(name)
    except ImportError as error:
        raise RuntimeError(f'{backend} geometry evaluation requires {name}; run in the matching method CUDA environment. Import error: {error}') from error


def depth_alpha_channels(output, backend):
    """2D native output is (RGB,radii,allmap); 3D encodes depth/alpha in RGB."""
    position = 2 if backend == '2d' else 0
    if not isinstance(output, (tuple, list)) or len(output) <= position:
        raise ValueError(f'Unexpected {backend} rasterizer return structure')
    maps = output[position]
    if getattr(maps, 'ndim', None) != 3 or maps.shape[0] < 2:
        shape = getattr(maps, 'shape', None)
        raise ValueError(f'{backend} depth/alpha map must be channels-first (C,H,W), C>=2; got {shape}')
    return maps[0], maps[1]


class GaussianDepthRenderer:
    def __init__(self, params, intrinsics, height, width, unit_mm=1., device='cuda:0',
                 max_depth_mm=100., backend='auto'):
        self.backend, prepared = prepare_gaussian_parameters(params, backend)
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Gaussian rendering needs the matching method CUDA rasterizer environment')
        module = load_rasterizer_module(self.backend)
        self.torch, self.renderer = torch, module.GaussianRasterizer
        self.device, self.unit_mm = device, unit_mm
        self.means = torch.as_tensor(prepared['means'], dtype=torch.float32, device=device)
        self.rotations = torch.as_tensor(prepared['rotations'], dtype=torch.float32, device=device)
        self.scales = torch.as_tensor(prepared['scales'], dtype=torch.float32, device=device)
        self.opacities = torch.sigmoid(torch.as_tensor(prepared['opacity_logits'], dtype=torch.float32, device=device))
        fx, fy, cx, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2]
        near, far = 0.01 / unit_mm, max_depth_mm * 10 / unit_mm
        projection = torch.tensor([
            [2 * fx / width, 0, -(width - 2 * cx) / width, 0],
            [0, 2 * fy / height, -(height - 2 * cy) / height, 0],
            [0, 0, far / (far - near), -(far * near) / (far - near)],
            [0, 0, 1, 0]], dtype=torch.float32, device=device).T.contiguous()
        camera_args = dict(
            image_height=height, image_width=width, tanfovx=float(width / (2 * fx)),
            tanfovy=float(height / (2 * fy)), bg=torch.zeros(3, device=device),
            scale_modifier=1., viewmatrix=torch.eye(4, device=device), projmatrix=projection,
            sh_degree=0, campos=torch.zeros(3, device=device), prefiltered=False)
        # Native 2DGS and newer 3DGS NamedTuple APIs require debug=False.
        if 'debug' in getattr(module.GaussianRasterizationSettings, '_fields', ()):
            camera_args['debug'] = False
        self.camera = module.GaussianRasterizationSettings(**camera_args)

    def render(self, c2w_mm, silhouette_threshold=0.5):
        torch = self.torch
        w2c = np.linalg.inv(c2w_mm.copy())
        w2c[:3, 3] /= self.unit_mm
        rotation = torch.as_tensor(w2c[:3, :3], dtype=torch.float32, device=self.device)
        translation = torch.as_tensor(w2c[:3, 3], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            # Transform both means and disk/ellipsoid orientations to camera space.
            means = self.means @ rotation.T + translation
            view_q = Rotation.from_matrix(w2c[:3, :3]).as_quat()[[3, 0, 1, 2]]
            a = torch.as_tensor(view_q, dtype=torch.float32, device=self.device).expand_as(self.rotations)
            b = self.rotations
            rotations = torch.cat((a[:, :1] * b[:, :1] - (a[:, 1:] * b[:, 1:]).sum(1, keepdim=True),
                                   a[:, :1] * b[:, 1:] + b[:, :1] * a[:, 1:] +
                                   torch.cross(a[:, 1:], b[:, 1:], dim=1)), dim=1)
            if self.backend == '2d':
                # Native allmap computes ray-plane depth; color is irrelevant.
                colors = torch.zeros_like(means)
            else:
                z = means[:, 2]
                colors = torch.stack((z, torch.ones_like(z), z.square()), dim=1)
            output = self.renderer(raster_settings=self.camera)(
                means3D=means, means2D=torch.zeros_like(means), colors_precomp=colors,
                rotations=rotations, opacities=self.opacities, scales=self.scales)
            accumulated_depth, alpha = depth_alpha_channels(output, self.backend)
            # Both native 2D allmap and 3D depth colors store alpha-weighted sums.
            depth = accumulated_depth / alpha.clamp_min(1e-8) * self.unit_mm
            depth[alpha < silhouette_threshold] = float('nan')
            return depth.cpu().numpy()
