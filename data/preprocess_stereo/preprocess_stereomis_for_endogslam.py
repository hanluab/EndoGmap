#!/usr/bin/env python3
"""Convert a vertically stacked StereoMIS video to an EndoGSLAM/C3VD-style dataset.

The generated data are compatible with the existing reader described by the user:

* color: rectified left image, uint8 PNG
* depth: metric depth in 0.1 mm units, uint16 TIFF; set png_depth_scale=10.0
* flow: direct float32 pixel displacement (u, v, u), RGB TIFF
        No uint16 decoding is required in _preprocess_flow().
* pose: transposed c2w matrix text, because C3VDDataset.load_poses() transposes it

The raw StereoMIS video is assumed to contain the left image in the upper half and
the right image in the lower half. The official groundtruth.txt is assumed to use
TUM/Freiburg rows:

    frame_id tx ty tz qx qy qz qw

Example:

    python preprocess_stereomis_for_endogslam.py \
        --video IFBS_ENDOSCOPE-part0001.mp4 \
        --calib StereoCalibration.ini \
        --groundtruth groundtruth.txt \
        --output /root/workspace/endo/EndoGSLAM/data/StereoMIS \
        --seq-len 300 --width 675 --height 540 --drop-last

Dependencies:

    pip install numpy opencv-python tifffile tqdm
"""

import argparse
import configparser
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import tifffile
from tqdm import tqdm


def load_stereo_calibration(path):
    cfg = configparser.ConfigParser()
    loaded = cfg.read(str(path))
    if not loaded:
        raise FileNotFoundError("Cannot read calibration file: {}".format(path))

    for section in ("StereoLeft", "StereoRight"):
        if section not in cfg:
            raise KeyError("Missing [{}] in {}".format(section, path))

    def read_camera(section):
        k = np.array(
            [
                [cfg.getfloat(section, "fc_x"), 0.0, cfg.getfloat(section, "cc_x")],
                [0.0, cfg.getfloat(section, "fc_y"), cfg.getfloat(section, "cc_y")],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        d = np.array(
            [cfg.getfloat(section, "kc_{}".format(i), fallback=0.0) for i in range(8)],
            dtype=np.float64,
        )
        size = (cfg.getint(section, "res_x"), cfg.getint(section, "res_y"))
        return k, d, size

    k1, d1, size1 = read_camera("StereoLeft")
    k2, d2, size2 = read_camera("StereoRight")
    if size1 != size2:
        raise ValueError("Left/right calibration resolutions differ: {} vs {}".format(size1, size2))

    r = np.array(
        [cfg.getfloat("StereoRight", "R_{}".format(i)) for i in range(9)],
        dtype=np.float64,
    ).reshape(3, 3)
    t = np.array(
        [cfg.getfloat("StereoRight", "T_{}".format(i)) for i in range(3)],
        dtype=np.float64,
    ).reshape(3, 1)

    if not np.allclose(r @ r.T, np.eye(3), atol=1e-4):
        raise ValueError("Stereo R is not a valid rotation matrix")
    if float(np.linalg.norm(t)) <= 0.0:
        raise ValueError("Stereo baseline is zero")

    return k1, d1, k2, d2, r, t, size1


def scale_intrinsics(k, src_size, dst_size):
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    if abs(sx - sy) > 1e-6:
        raise ValueError(
            "Non-uniform resize would distort StereoMIS images: sx={}, sy={}".format(sx, sy)
        )

    out = k.copy()
    out[0, 0] *= sx
    out[0, 2] *= sx
    out[1, 1] *= sy
    out[1, 2] *= sy
    return out


class StereoProcessor:
    def __init__(
        self,
        calib_path,
        output_size,
        num_disparities,
        block_size,
        min_depth_mm,
        max_depth_mm,
        lr_threshold,
    ):
        self.output_size = output_size
        self.min_depth_mm = float(min_depth_mm)
        self.max_depth_mm = float(max_depth_mm)
        self.lr_threshold = float(lr_threshold)

        k1, d1, k2, d2, r, t, self.calib_size = load_stereo_calibration(calib_path)
        k1s = scale_intrinsics(k1, self.calib_size, output_size)
        k2s = scale_intrinsics(k2, self.calib_size, output_size)

        width, height = output_size
        r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
            k1s,
            d1,
            k2s,
            d2,
            (width, height),
            r,
            t,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0,
        )
        self.p1 = p1
        self.p2 = p2
        self.q = q
        self.fx = float(p1[0, 0])
        self.fy = float(p1[1, 1])
        self.cx = float(p1[0, 2])
        self.cy = float(p1[1, 2])
        self.baseline_mm = abs(float(p2[0, 3] / p2[0, 0]))

        # The supplied StereoCalibration.ini stores T in millimetres (about 4.16 mm).
        # Reject a clearly incompatible unit instead of silently producing bad depth.
        if not (1.0 <= self.baseline_mm <= 20.0):
            raise ValueError(
                "Unexpected StereoMIS baseline {:.6f}. Expected millimetres (roughly 4.16)."
                .format(self.baseline_mm)
            )

        self.map1x, self.map1y = cv2.initUndistortRectifyMap(
            k1s, d1, r1, p1, (width, height), cv2.CV_32FC1
        )
        self.map2x, self.map2y = cv2.initUndistortRectifyMap(
            k2s, d2, r2, p2, (width, height), cv2.CV_32FC1
        )

        self.rect_valid = (
            (self.map1x >= 0.0)
            & (self.map1x <= width - 1)
            & (self.map1y >= 0.0)
            & (self.map1y <= height - 1)
            & (self.map2x >= 0.0)
            & (self.map2x <= width - 1)
            & (self.map2y >= 0.0)
            & (self.map2y <= height - 1)
        )

        num_disparities = int(math.ceil(num_disparities / 16.0) * 16)
        if num_disparities <= 0 or num_disparities >= width:
            raise ValueError("num_disparities must be > 0 and < image width")
        if block_size < 3 or block_size % 2 == 0:
            raise ValueError("block_size must be an odd integer >= 3")

        common = dict(
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * block_size * block_size,
            P2=32 * block_size * block_size,
            disp12MaxDiff=1,
            uniquenessRatio=8,
            speckleWindowSize=100,
            speckleRange=2,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        self.left_matcher = cv2.StereoSGBM_create(minDisparity=0, **common)
        self.right_matcher = cv2.StereoSGBM_create(
            minDisparity=-num_disparities, **common
        )

    def split_resize_rectify(self, stacked_bgr):
        h, w = stacked_bgr.shape[:2]
        if h % 2 != 0:
            raise ValueError("Stacked stereo frame height must be even, got {}".format(h))

        left = stacked_bgr[: h // 2]
        right = stacked_bgr[h // 2 :]
        if left.shape != right.shape:
            raise ValueError("Upper/lower stereo images have different shapes")

        expected_w, expected_h = self.calib_size
        if (left.shape[1], left.shape[0]) != (expected_w, expected_h):
            raise ValueError(
                "Raw per-eye video size is {}x{}, calibration expects {}x{}"
                .format(left.shape[1], left.shape[0], expected_w, expected_h)
            )

        width, height = self.output_size
        left = cv2.resize(left, (width, height), interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, (width, height), interpolation=cv2.INTER_AREA)
        left_rect = cv2.remap(
            left, self.map1x, self.map1y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        right_rect = cv2.remap(
            right, self.map2x, self.map2y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        return left_rect, right_rect

    def compute_depth_mm(self, left_rect, right_rect):
        left_gray = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)

        disp_l = self.left_matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        disp_r = self.right_matcher.compute(right_gray, left_gray).astype(np.float32) / 16.0

        height, width = disp_l.shape
        xx = np.broadcast_to(np.arange(width, dtype=np.float32), (height, width))
        xr = np.rint(xx - disp_l).astype(np.int32)
        in_bounds = (xr >= 0) & (xr < width)
        xr_safe = np.clip(xr, 0, width - 1)
        sampled_r = np.take_along_axis(disp_r, xr_safe, axis=1)
        lr_ok = in_bounds & (np.abs(disp_l + sampled_r) <= self.lr_threshold)

        valid = self.rect_valid & (disp_l > 0.0) & (sampled_r < 0.0) & lr_ok
        depth = np.zeros_like(disp_l, dtype=np.float32)
        depth[valid] = self.fx * self.baseline_mm / disp_l[valid]
        valid &= (
            np.isfinite(depth)
            & (depth >= self.min_depth_mm)
            & (depth <= self.max_depth_mm)
        )
        depth[~valid] = 0.0
        return depth


def encode_depth_0p1mm(depth_mm):
    encoded = np.zeros(depth_mm.shape, dtype=np.uint16)
    valid = np.isfinite(depth_mm) & (depth_mm > 0.0)
    encoded[valid] = np.clip(
        np.rint(depth_mm[valid] * 10.0), 1, np.iinfo(np.uint16).max
    ).astype(np.uint16)
    return encoded


def compute_flow_current_to_previous(current_bgr, previous_bgr, method):
    current_gray = cv2.cvtColor(current_bgr, cv2.COLOR_BGR2GRAY)
    previous_gray = cv2.cvtColor(previous_bgr, cv2.COLOR_BGR2GRAY)

    if method == "dis":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setUseSpatialPropagation(True)
        flow = dis.calc(current_gray, previous_gray, None)
    else:
        flow = cv2.calcOpticalFlowFarneback(
            current_gray,
            previous_gray,
            None,
            pyr_scale=0.5,
            levels=5,
            winsize=21,
            iterations=5,
            poly_n=7,
            poly_sigma=1.5,
            flags=0,
        )
    return flow.astype(np.float32)


def save_direct_float_flow(path, flow_uv):
    """Save the exact input expected by the unchanged _preprocess_flow()."""
    if flow_uv.ndim != 3 or flow_uv.shape[2] != 2:
        raise ValueError("Expected flow HxWx2, got {}".format(flow_uv.shape))
    rgb = np.zeros((flow_uv.shape[0], flow_uv.shape[1], 3), dtype=np.float32)
    rgb[..., 0] = flow_uv[..., 0]  # R / first array channel = u
    rgb[..., 1] = flow_uv[..., 1]  # G / second array channel = v
    # Duplicate u into B. imageio/tifffile then yields [u, v, u], while an
    # accidental OpenCV BGR read also yields [u, v, u]. Thus the unchanged
    # flow[..., :2] remains correct with either channel convention.
    rgb[..., 2] = flow_uv[..., 0]
    tifffile.imwrite(str(path), rgb, photometric="rgb", compression="zlib")


def quaternion_to_rotation(qx, qy, qz, qw):
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Zero quaternion")
    x, y, z, w = q / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def load_groundtruth(path, pose_scale, pose_convention):
    poses = {}
    ordered = []
    with open(str(path), "r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) != 8:
                raise ValueError(
                    "{}:{} expected 8 columns, got {}".format(path, line_no, len(parts))
                )

            token = float(parts[0])
            frame_id = int(round(token))
            if abs(token - frame_id) > 1e-6:
                raise ValueError(
                    "First column must be an integer video frame id; got {} at line {}"
                    .format(parts[0], line_no)
                )
            tx, ty, tz = [float(v) * pose_scale for v in parts[1:4]]
            qx, qy, qz, qw = [float(v) for v in parts[4:8]]
            r = quaternion_to_rotation(qx, qy, qz, qw)
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = r
            pose[:3, 3] = [tx, ty, tz]

            if pose_convention == "w2c":
                pose = np.linalg.inv(pose)

            if frame_id in poses:
                raise ValueError("Duplicate frame id {} in {}".format(frame_id, path))
            poses[frame_id] = pose
            ordered.append((frame_id, pose))

    if not poses:
        raise ValueError("No poses loaded from {}".format(path))
    return poses, ordered


def c3vd_pose_line(c2w):
    # Existing C3VDDataset.load_poses() applies .reshape(4,4).transpose(0,1).
    # Save c2w.T so the matrix seen by EndoGSLAM is exactly c2w.
    return ",".join("{:.12g}".format(v) for v in c2w.T.reshape(-1))


def prepare_output_root(output, expected_seq_count, overwrite):
    output.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in output.glob("seq_*") if p.is_dir())
    if existing and not overwrite:
        raise FileExistsError(
            "{} already contains seq_* directories. Use a new output path or --overwrite."
            .format(output)
        )
    unexpected = [p.name for p in existing if int(p.name.split("_")[-1]) >= expected_seq_count]
    if unexpected:
        raise RuntimeError(
            "Output contains stale sequence directories not part of this run: {}. "
            "Use a clean output directory.".format(", ".join(unexpected))
        )


def write_yaml(output, processor, width, height):
    text = """dataset_name: 'c3vd'

camera_params:
  image_height: {height}
  image_width: {width}
  fx: {fx:.12g}
  fy: {fy:.12g}
  cx: {cx:.12g}
  cy: {cy:.12g}
  png_depth_scale: 10.0
  crop_edge: 0
""".format(
        height=height,
        width=width,
        fx=processor.fx,
        fy=processor.fy,
        cx=processor.cx,
        cy=processor.cy,
    )
    with open(str(output / "stereomis.yaml"), "w", encoding="utf-8") as handle:
        handle.write(text)


def validate_generated(output, seq_count, expected_frames, width, height):
    total = 0
    for seq_idx in range(seq_count):
        seq = output / "seq_{:04d}".format(seq_idx)
        colors = sorted((seq / "color").glob("*_color.png"))
        depths = sorted((seq / "depth").glob("*_depth.tiff"))
        flows = sorted((seq / "flow").glob("*_flow.tiff"))
        pose_lines = [x for x in (seq / "pose.txt").read_text().splitlines() if x.strip()]
        frame_lines = [x for x in (seq / "frame_ids.txt").read_text().splitlines() if x.strip()]
        counts = (len(colors), len(depths), len(flows), len(pose_lines), len(frame_lines))
        if len(set(counts)) != 1:
            raise RuntimeError("Count mismatch in {}: {}".format(seq, counts))

        if colors:
            color = cv2.imread(str(colors[0]), cv2.IMREAD_COLOR)
            depth = cv2.imread(str(depths[0]), cv2.IMREAD_UNCHANGED)
            flow = tifffile.imread(str(flows[0]))
            if color is None or color.shape[:2] != (height, width):
                raise RuntimeError("Invalid color image in {}".format(seq))
            if depth is None or depth.shape != (height, width) or depth.dtype != np.uint16:
                raise RuntimeError("Depth must be HxW uint16 in {}".format(seq))
            if flow.shape != (height, width, 3) or flow.dtype != np.float32:
                raise RuntimeError("Flow must be HxWx3 float32 in {}".format(seq))
            if not np.allclose(flow[..., :2], 0.0, atol=1e-7):
                raise RuntimeError("The first flow in {} must be zero".format(seq))
        total += len(colors)

    if total != expected_frames:
        raise RuntimeError("Expected {} generated frames, found {}".format(expected_frames, total))


def process(args):
    video = Path(args.video)
    calib = Path(args.calib)
    groundtruth = Path(args.groundtruth)
    output = Path(args.output)
    for path in (video, calib, groundtruth):
        if not path.is_file():
            raise FileNotFoundError(str(path))

    if args.width <= 0 or args.height <= 0 or args.seq_len <= 0:
        raise ValueError("width, height, and seq-len must be positive")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("Cannot open video: {}".format(video))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if total_video_frames <= 0:
        raise RuntimeError("Video frame count is unavailable")

    poses, ordered_poses = load_groundtruth(
        groundtruth, args.pose_scale, args.pose_convention
    )
    stop = total_video_frames if args.end_frame < 0 else min(args.end_frame, total_video_frames)
    if not (0 <= args.start_frame < stop):
        raise ValueError("Invalid [start-frame, end-frame) range")
    frame_ids = list(range(args.start_frame, stop))
    if args.drop_last:
        frame_ids = frame_ids[: (len(frame_ids) // args.seq_len) * args.seq_len]
    if not frame_ids:
        raise ValueError("No frames remain after applying range/drop-last")

    missing = [frame_id for frame_id in frame_ids if frame_id not in poses]
    if missing:
        sample = ", ".join(str(v) for v in missing[:10])
        raise KeyError(
            "groundtruth.txt has no pose for video frame(s): {}{}. "
            "Do not fall back to row offsets; verify synchronization."
            .format(sample, " ..." if len(missing) > 10 else "")
        )

    seq_count = int(math.ceil(len(frame_ids) / float(args.seq_len)))
    prepare_output_root(output, seq_count, args.overwrite)

    processor = StereoProcessor(
        calib,
        (args.width, args.height),
        args.num_disparities,
        args.block_size,
        args.min_depth_mm,
        args.max_depth_mm,
        args.lr_threshold,
    )
    write_yaml(output, processor, args.width, args.height)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError("Cannot reopen video: {}".format(video))

    wanted = set(frame_ids)
    previous_rect = None
    pose_handles = {}
    frame_handles = {}
    try:
        for global_id in tqdm(range(stop), desc="StereoMIS frames"):
            ok, stacked = cap.read()
            if not ok:
                raise RuntimeError(
                    "Video ended at frame {}, expected at least {} frames".format(global_id, stop)
                )
            if global_id not in wanted:
                continue

            out_index = global_id - args.start_frame
            seq_idx = out_index // args.seq_len
            local_idx = out_index % args.seq_len
            seq_dir = output / "seq_{:04d}".format(seq_idx)
            color_dir = seq_dir / "color"
            depth_dir = seq_dir / "depth"
            flow_dir = seq_dir / "flow"
            color_dir.mkdir(parents=True, exist_ok=True)
            depth_dir.mkdir(parents=True, exist_ok=True)
            flow_dir.mkdir(parents=True, exist_ok=True)

            if seq_idx not in pose_handles:
                pose_handles[seq_idx] = open(str(seq_dir / "pose.txt"), "w", encoding="utf-8")
                frame_handles[seq_idx] = open(
                    str(seq_dir / "frame_ids.txt"), "w", encoding="utf-8"
                )

            left_rect, right_rect = processor.split_resize_rectify(stacked)
            depth_mm = processor.compute_depth_mm(left_rect, right_rect)
            depth_encoded = encode_depth_0p1mm(depth_mm)

            if local_idx == 0:
                flow = np.zeros((args.height, args.width, 2), dtype=np.float32)
            else:
                if previous_rect is None:
                    raise RuntimeError("Previous rectified frame is unexpectedly missing")
                flow = compute_flow_current_to_previous(
                    left_rect, previous_rect, args.flow_method
                )

            prefix = "{:04d}".format(local_idx)
            color_path = color_dir / (prefix + "_color.png")
            depth_path = depth_dir / (prefix + "_depth.tiff")
            flow_path = flow_dir / (prefix + "_flow.tiff")
            if not cv2.imwrite(str(color_path), left_rect):
                raise IOError("Failed to write {}".format(color_path))
            if not cv2.imwrite(str(depth_path), depth_encoded):
                raise IOError("Failed to write {}".format(depth_path))
            save_direct_float_flow(flow_path, flow)

            pose_handles[seq_idx].write(c3vd_pose_line(poses[global_id]) + "\n")
            frame_handles[seq_idx].write(str(global_id) + "\n")
            previous_rect = left_rect

            # Do not link optical flow across independently evaluated sequences.
            if local_idx == args.seq_len - 1:
                previous_rect = None
    finally:
        cap.release()
        for handle in pose_handles.values():
            handle.close()
        for handle in frame_handles.values():
            handle.close()

    validate_generated(
        output, seq_count, len(frame_ids), args.width, args.height
    )

    translations = np.stack([pose[:3, 3] for _, pose in ordered_poses], axis=0)
    trajectory_length = float(np.linalg.norm(np.diff(translations, axis=0), axis=1).sum())
    summary = {
        "video": str(video),
        "fps": fps,
        "video_frames": total_video_frames,
        "generated_frames": len(frame_ids),
        "sequences": seq_count,
        "sequence_length": args.seq_len,
        "resolution": [args.width, args.height],
        "depth_encoding": "uint16, 0.1 mm, zero invalid",
        "png_depth_scale": 10.0,
        "flow_encoding": "float32 RGB TIFF, channels [u, v, u], current_to_previous",
        "pose_convention_seen_by_EndoGSLAM": "camera_to_world",
        "pose_scale": args.pose_scale,
        "groundtruth_trajectory_length_after_scale": trajectory_length,
        "rectified_intrinsics": {
            "fx": processor.fx,
            "fy": processor.fy,
            "cx": processor.cx,
            "cy": processor.cy,
            "baseline_mm": processor.baseline_mm,
        },
    }
    with open(str(output / "preprocess_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    print("Done: {} frames in {} sequences".format(len(frame_ids), seq_count))
    print("Config: {}".format(output / "stereomis.yaml"))
    print(
        "Rectified K: fx={:.6f}, fy={:.6f}, cx={:.6f}, cy={:.6f}"
        .format(processor.fx, processor.fy, processor.cx, processor.cy)
    )
    print("Baseline: {:.6f} mm".format(processor.baseline_mm))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Prepare StereoMIS for an unchanged EndoGSLAM/C3VD-style reader"
    )
    parser.add_argument("--video", required=True, help="Vertically stacked StereoMIS MP4")
    parser.add_argument("--calib", required=True, help="StereoCalibration.ini")
    parser.add_argument("--groundtruth", required=True, help="Synchronized groundtruth.txt")
    parser.add_argument("--output", required=True, help="New/clean output dataset root")
    parser.add_argument("--seq-len", type=int, default=300)
    parser.add_argument("--width", type=int, default=675)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1, help="Exclusive; -1 means video end")
    parser.add_argument("--drop-last", action="store_true", help="Drop the final incomplete sequence")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite expected files only")
    parser.add_argument("--num-disparities", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--min-depth-mm", type=float, default=5.0)
    parser.add_argument("--max-depth-mm", type=float, default=300.0)
    parser.add_argument("--lr-threshold", type=float, default=1.5)
    parser.add_argument("--flow-method", choices=("dis", "farneback"), default="dis")
    parser.add_argument(
        "--pose-convention",
        choices=("c2w", "w2c"),
        default="c2w",
        help="Convention represented by groundtruth.txt; official TUM/Freiburg-style data are c2w",
    )
    parser.add_argument(
        "--pose-scale",
        type=float,
        default=1.0,
        help="Translation multiplier; official StereoMIS values/calibration use mm, so default is 1",
    )
    return parser


if __name__ == "__main__":
    try:
        process(build_parser().parse_args())
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        raise
