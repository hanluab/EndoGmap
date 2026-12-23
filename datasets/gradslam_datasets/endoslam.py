"""EndoSLAM (VR-Caps / Unity AOV) reader for EndoGMap.

Expected layout per sequence (produced by
data/preprocess_endoslam/generate_endoslam_flow.py):

    <basedir>/<sequence>/Frames/image_XXXX.png
    <basedir>/<sequence>/Pixelwise Depths/aov_image_XXXX.png
    <basedir>/<sequence>/Poses/<pose>.csv
    <basedir>/<sequence>/flow/flow_pairs.json (optional)
    <basedir>/<sequence>/flow/0000_flow.tiff (then 0001_flow.tiff, etc.)

Stored flow uses the StereoMIS convention: flow[y, x] = p_previous - p_current
on the current frame's pixel grid. _preprocess_flow() negates this displacement
to match induced_flow = p_current - p_previous in utils/loss_helpers.py::warp_and_flow().
When present, the manifest maps file numbers to original retained frame ids.
Without it, TIFF files and RGB frames are paired by natural sort order, as in
C3VD. Counts must match, and original adjacent-frame pairs are assumed.
Files are float32 RGB TIFF with channels [u, v, u]; _preprocess_flow() keeps
channels 0:2, resizes to the requested resolution and scales u by the width ratio
and v by the height ratio.

The optional manifest records the original frame pair of every flow map. To reproduce the
existing C3VD pipeline, train/test and stride selections only filter file paths;
flow is neither recomputed nor composed for the retained pairs. Pair mismatches
are reported through RuntimeWarning and flow_pair_mismatches, then loading
continues with the original files. Missing files and invalid storage still raise
errors; values are never replaced by zeros.
"""

import glob
import json
import os
import re
import warnings
from typing import Dict, List, Optional, Union

import numpy as np
import PIL.Image
import torch
import tifffile
from natsort import natsorted

from .basedataset import GradSLAMDataset


# Must stay identical to CONVENTION_NAME in
# data/preprocess_endoslam/generate_endoslam_flow.py (asserted by the tests).
ENDO_SLAM_FLOW_CONVENTION = "current_to_previous_lookup"
FLOW_MANIFEST_NAME = "flow_pairs.json"
FLOW_GENERATION_SCRIPT = "data/preprocess_endoslam/generate_endoslam_flow.py"


def quaternion_to_rotation_matrix(qx, qy, qz, qw):
    """
    Convert a quaternion into a rotation matrix.
    """
    # Compute values for convenience
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    xy = qx * qy
    xz = qx * qz
    yz = qy * qz
    wx = qw * qx
    wy = qw * qy
    wz = qw * qz

    # Create the rotation matrix
    rotation_matrix = np.array([[1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
                                [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
                                [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)]])

    return rotation_matrix

def create_transformation_matrix(tx, ty, tz, qx, qy, qz, qw):
    """
    Create a 4x4 homogeneous transformation matrix using a translation vector and a quaternion.
    """
    rotation_matrix = quaternion_to_rotation_matrix(qx, qy, qz, qw)
    transformation_matrix = np.zeros((4, 4))
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = [tx, ty, tz]
    transformation_matrix[3, 3] = 1
 
    z_axis_inversion_matrix = np.diag([1, 1, -1, 1])
    transformation_matrix = np.dot(transformation_matrix, z_axis_inversion_matrix)

    return transformation_matrix


def _frame_id(path):
    match = re.search(r"(\d+)$", os.path.splitext(os.path.basename(path))[0])
    if match is None:
        raise ValueError(
            "File {} has no trailing numeric frame id".format(path)
        )
    return int(match.group(1))


def _frame_ids(paths, what):
    ids = []
    seen = {}
    for path in paths:
        frame_id = _frame_id(path)
        if frame_id in seen:
            raise ValueError(
                "Duplicate {} frame id {}: {} and {}".format(
                    what, frame_id, seen[frame_id], path
                )
            )
        seen[frame_id] = path
        ids.append(frame_id)
    return ids


def _check_contiguous(ids, what):
    missing = sorted(set(range(ids[0], ids[0] + len(ids))) - set(ids))
    if missing:
        sample = ", ".join(str(value) for value in missing[:10])
        raise ValueError(
            "{} frame ids are not contiguous from {} to {}: missing {}{}".format(
                what, ids[0], ids[0] + len(ids) - 1, sample,
                " ..." if len(missing) > 10 else "",
            )
        )


class EndoSLAMDataset(GradSLAMDataset):
    def __init__(
        self,        
        config_dict,
        basedir,
        sequence,
        stride: Optional[int] = None,
        start: Optional[int] = 0,
        end: Optional[int] = -1,
        desired_height: Optional[int] = 320,
        desired_width: Optional[int] = 320,
        load_embeddings: Optional[bool] = False,
        embedding_dir: Optional[str] = "embeddings",
        embedding_dim: Optional[int] = 512,
        train_or_test: Optional[str] = 'all',
        use_train_split: Optional[bool] = False,
        **kwargs,
    ):
        self.input_folder = os.path.join(basedir, sequence)
        self.basedir = basedir
        self.sequence = sequence
        self.mode = train_or_test
        self.use_train_split = bool(use_train_split)
        if self.mode not in {"all", "train", "test"}:
            raise ValueError(
                "train_or_test must be 'all', 'train' or 'test', got "
                "{!r}".format(self.mode)
            )

        pose_files = natsorted(glob.glob(
            os.path.join(self.input_folder, "Poses", "*.csv")
        ))
        if not pose_files:
            raise FileNotFoundError(
                "No pose CSV found in {}".format(
                    os.path.join(self.input_folder, "Poses")
                )
            )
        if len(pose_files) > 1:
            raise ValueError(
                "Multiple pose CSVs found in {}: {}; keep exactly one".format(
                    os.path.join(self.input_folder, "Poses"),
                    ", ".join(os.path.basename(path) for path in pose_files),
                )
            )
        self.pose_path = pose_files[0]

        super().__init__(
            config_dict,
            stride=stride,
            start=start,
            end=end,
            desired_height=desired_height,
            desired_width=desired_width,
            load_embeddings=load_embeddings,
            embedding_dir=embedding_dir,
            embedding_dim=embedding_dim,
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    # flow helpers
    # ------------------------------------------------------------------ #
    def _flow_generation_hint(self):
        """Generate original adjacent-frame flow for C3VD-compatible selection."""
        root = "{}".format(self.basedir)
        common = "python {} --data-root {!r} --sequence {!r}".format(
            FLOW_GENERATION_SCRIPT, root, self.sequence
        )
        return common + " --split all"

    def _load_flow_by_order(self, color_paths):
        """Pair existing TIFFs with RGB by order when no manifest is available.

        Split sequences may retain global RGB ids but use local flow numbers.
        Their first flow may refer to a frame outside the chunk, so it is not
        required to be zero. No file is generated, renamed or modified here.
        """
        flow_paths = natsorted(glob.glob(os.path.join(self._flow_dir, "*.tiff")))
        if len(flow_paths) != len(color_paths):
            raise ValueError(
                "Flow file count ({}) does not match RGB frame count ({}) in {}. "
                "Without {}, naturally sorted TIFFs must correspond one-to-one "
                "with RGB frames.".format(
                    len(flow_paths), len(color_paths), self._flow_dir, FLOW_MANIFEST_NAME)
            )
        with PIL.Image.open(color_paths[0]) as image:
            width, height = image.size
        self._flow_manifest_size = (height, width)
        entries = {}
        for index, (frame_id, path) in enumerate(zip(self._frame_ids, flow_paths)):
            entries[frame_id] = {
                "file": os.path.basename(path),
                "prev_frame_id": self._frame_ids[index - 1] if index > 0 else None,
            }
        return entries, None

    def _load_flow_manifest(self, color_paths):
        """Use the optional manifest, falling back to C3VD file ordering."""
        self._flow_dir = os.path.join(self.input_folder, "flow")
        manifest_path = os.path.join(self._flow_dir, FLOW_MANIFEST_NAME)
        hint = self._flow_generation_hint()
        if not os.path.isdir(self._flow_dir):
            raise FileNotFoundError(
                "No flow directory for EndoSLAM sequence {!r}. Generate offline "
                "flow first:\n  {}".format(self.sequence, hint)
            )
        if not os.path.isfile(manifest_path):
            return self._load_flow_by_order(color_paths)

        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if manifest.get("version") != 1:
            raise ValueError(
                "Unsupported flow manifest version {} in {}".format(
                    manifest.get("version"), manifest_path
                )
            )
        convention = manifest.get("convention")
        if convention != ENDO_SLAM_FLOW_CONVENTION:
            raise ValueError(
                "Flow manifest {} uses convention {!r}, but this reader requires "
                "{!r} (the StereoMIS current-to-previous convention). "
                "Regenerate with:\n  {}".format(
                    manifest_path, convention, ENDO_SLAM_FLOW_CONVENTION, hint
                )
            )

        manifest_ids = manifest.get("frame_ids")
        if manifest_ids != self._frame_ids:
            raise ValueError(
                "Flow manifest {} was generated for a different frame set than is "
                "present in {}; regenerate it".format(
                    manifest_path, os.path.join(self.input_folder, "Frames")
                )
            )

        size = manifest.get("image_size")
        if (not isinstance(size, list) or len(size) != 2
                or not all(isinstance(v, int) and v > 0 for v in size)):
            raise ValueError(
                "Flow manifest {} has an invalid image_size {!r}".format(
                    manifest_path, size
                )
            )
        width, height = int(size[0]), int(size[1])
        frame_sizes = set()
        mismatched = None
        for path in color_paths:
            with PIL.Image.open(path) as image:
                frame_size = image.size
            if frame_sizes and frame_size not in frame_sizes and mismatched is None:
                mismatched = (path, frame_size)
            frame_sizes.add(frame_size)
        if mismatched is not None:
            raise ValueError(
                "RGB frames in {} have inconsistent resolutions: {} is {} while "
                "other frames are {}".format(
                    os.path.join(self.input_folder, "Frames"),
                    mismatched[0], mismatched[1], sorted(frame_sizes)[0]
                )
            )
        if next(iter(frame_sizes)) != (width, height):
            raise ValueError(
                "Flow manifest {} records {}x{} but the RGB frames are {}x{}; the "
                "flow does not belong to this data. Regenerate with:\n  {}".format(
                    manifest_path, width, height,
                    next(iter(frame_sizes))[0], next(iter(frame_sizes))[1], hint
                )
            )
        self._flow_manifest_size = (height, width)

        entries = {}
        for entry in manifest.get("entries", []):
            try:
                frame_id = int(entry["frame_id"])
                file_name = entry["file"]
                previous = entry["prev_frame_id"]
            except (KeyError, TypeError, ValueError):
                raise ValueError(
                    "Flow manifest {} contains an invalid entry {!r}".format(
                        manifest_path, entry
                    )
                )
            if frame_id in entries:
                raise ValueError(
                    "Flow manifest {} lists frame {} twice".format(
                        manifest_path, frame_id
                    )
                )
            if not isinstance(file_name, str) or os.path.basename(file_name) != file_name:
                raise ValueError(
                    "Flow manifest {} entry for frame {} has an invalid file "
                    "{!r}".format(manifest_path, frame_id, file_name)
                )
            entries[frame_id] = {
                "file": file_name,
                "prev_frame_id": None if previous is None else int(previous),
            }
        if not entries:
            raise ValueError(
                "Flow manifest {} does not contain any entry".format(manifest_path)
            )
        return entries, manifest

    def _verify_flow_pairs(self, selected_indices):
        """Require valid files; warn about pair mismatches as in the C3VD baseline."""
        retained_ids = [self._frame_ids[index] for index in selected_indices]
        problems = []
        self.flow_pair_mismatches = []
        for position, frame_id in enumerate(retained_ids):
            entry = self._flow_entries.get(frame_id)
            if entry is None:
                problems.append(
                    "frame {} has no entry in {}".format(
                        frame_id, FLOW_MANIFEST_NAME
                    )
                )
                continue
            path = os.path.join(self._flow_dir, entry["file"])
            if not os.path.isfile(path):
                problems.append(
                    "flow file {} of frame {} is missing".format(
                        entry["file"], frame_id
                    )
                )
                continue
            if position > 0:
                expected_previous = retained_ids[position - 1]
                if entry["prev_frame_id"] != expected_previous:
                    self.flow_pair_mismatches.append({
                        "frame_id": frame_id,
                        "expected_previous_frame_id": expected_previous,
                        "stored_previous_frame_id": entry["prev_frame_id"],
                        "file": entry["file"],
                    })
        if problems:
            hint = self._flow_generation_hint()
            raise ValueError(
                "Flow under {} does not match the selected EndoSLAM frame "
                "sequence ({} problem(s)):\n  {}{}\nRegenerate with:\n  "
                "{}".format(
                    self._flow_dir, len(problems), "\n  ".join(problems[:10]),
                    "\n  ..." if len(problems) > 10 else "", hint
                )
            )

        if self.flow_pair_mismatches:
            pair_description = (
                "stores previous frame" if self._flow_manifest is not None
                else "assumes previous frame from original file order"
            )
            examples = "; ".join(
                "frame {frame_id}: loss uses previous frame "
                "{expected_previous_frame_id}, {file} {pair_description} "
                "{stored_previous_frame_id}".format(pair_description=pair_description, **item)
                for item in self.flow_pair_mismatches[:3]
            )
            warnings.warn(
                "C3VD compatibility: {} flow pair mismatch(es) in EndoSLAM "
                "sequence {!r}, mode={!r}. Keeping original flow files after "
                "frame selection, without recomputing or composing flow. "
                "The flow loss may compare different frame pairs. {}".format(
                    len(self.flow_pair_mismatches), self.sequence, self.mode, examples),
                RuntimeWarning, stacklevel=3,
            )

        # Spot-check the file the loss always loads: geometry and the exact-zero
        # convention of the first retained frame (missing flow is never padded).
        first = self._flow_entries[retained_ids[0]]
        first_path = os.path.join(self._flow_dir, first["file"])
        with tifffile.TiffFile(first_path) as tif:
            page = tif.pages[0]
            shape = tuple(page.shape)
            dtype = page.dtype
        expected_shape = (
            self._flow_manifest_size[0], self._flow_manifest_size[1], 3
        )
        if shape != expected_shape or np.dtype(dtype) != np.float32:
            raise ValueError(
                "Flow file {} must be float32 RGB {}, got {} {}".format(
                    first_path, expected_shape, shape, dtype
                )
            )
        if self._flow_manifest is not None and first["prev_frame_id"] is None:
            sample = np.asarray(tifffile.imread(first_path))
            if not np.all(sample[..., :2] == 0.0):
                raise ValueError(
                    "Frame {} is the first frame of its pair sequence and must "
                    "have exactly zero flow, but {} is not zero".format(
                        retained_ids[0], first_path
                    )
                )

    # ------------------------------------------------------------------ #
    # GradSLAMDataset interface
    # ------------------------------------------------------------------ #
    def get_filepaths(self):
        frame_dir = os.path.join(self.input_folder, "Frames")
        depth_dir = os.path.join(self.input_folder, "Pixelwise Depths")
        color_paths = natsorted(glob.glob(os.path.join(frame_dir, "*.png")))
        depth_paths = natsorted(glob.glob(os.path.join(depth_dir, "*.png")))
        if not color_paths:
            raise FileNotFoundError("No frame PNGs found in {}".format(frame_dir))
        if not depth_paths:
            raise FileNotFoundError("No depth PNGs found in {}".format(depth_dir))

        color_ids = _frame_ids(color_paths, "RGB")
        depth_ids = _frame_ids(depth_paths, "depth")
        if color_ids != depth_ids:
            for color_path, color_id, depth_path, depth_id in zip(
                color_paths, color_ids, depth_paths, depth_ids
            ):
                if color_id != depth_id:
                    break
            raise ValueError(
                "RGB and depth frames do not pair by frame id: {} (id {}) vs "
                "{} (id {})".format(color_path, color_id, depth_path, depth_id)
            )
        if color_ids != sorted(color_ids):
            raise ValueError(
                "RGB frame names in {} do not sort consistently with their "
                "numeric ids; poses and flow are assigned by id order".format(
                    frame_dir
                )
            )
        _check_contiguous(color_ids, "RGB")
        self._frame_ids = color_ids

        # Pose rows must correspond to frames one-to-one before any flow is used.
        pose_rows = 0
        with open(self.pose_path, "r", encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    pose_rows += 1
        pose_rows -= 1  # header
        if pose_rows != len(color_ids):
            raise ValueError(
                "Pose file {} has {} data row(s) but the sequence has {} "
                "frame(s); every pose row must correspond to one frame in "
                "order".format(self.pose_path, pose_rows, len(color_ids))
            )

        self._flow_entries, self._flow_manifest = self._load_flow_manifest(
            color_paths
        )
        flow_paths = []
        for frame_id in color_ids:
            entry = self._flow_entries.get(frame_id)
            if entry is None:
                # Frames outside every generated pair set; the selection
                # verification below guarantees None is never loaded.
                flow_paths.append(None)
            else:
                flow_paths.append(os.path.join(self._flow_dir, entry["file"]))

        embedding_paths = None
        if self.load_embeddings:
            embedding_paths = natsorted(glob.glob(
                f"{self.input_folder}/{self.embedding_dir}/*.pt"
            ))
        return color_paths, depth_paths, flow_paths, embedding_paths

    def train_test_split(self, stride):
        """Select frames and their original flow files, matching C3VD behavior.

        - "all"  (default): positions start : end : stride, matching
          GradSLAMDataset.
        - "train"/"test" with use_train_split: the 7:1 layout expected by
          utils/eval_helpers.py (every 8th frame is a test frame), which requires
          start=0 and stride=1.
        Existing flow is retained when selections change the previous frame;
        mismatches produce a warning instead of blocking the baseline run.
        """
        stride = 1 if stride is None else stride
        if stride < 1:
            raise ValueError("stride must be positive, got {}".format(stride))

        end = min(self.end, self.num_imgs)
        all_indices = list(range(self.start, end))
        if self.use_train_split and self.mode in ("train", "test"):
            if self.start != 0:
                raise ValueError(
                    "The 7:1 EndoSLAM train/test split requires start=0, got "
                    "{}".format(self.start)
                )
            if stride != 1:
                raise ValueError(
                    "The 7:1 EndoSLAM train/test split requires stride=1, got "
                    "{}".format(stride)
                )
            if self.mode == "train":
                selected = [
                    index for index in all_indices if (index + 1) % 8 != 0
                ]
            else:
                selected = [
                    index for index in all_indices if (index + 1) % 8 == 0
                ]
        else:
            selected = all_indices[::stride]
        if not selected:
            raise ValueError(
                "No frames selected for mode={!r}, start={}, end={}, "
                "stride={}".format(self.mode, self.start, end, stride)
            )

        self.color_paths = [self.color_paths[index] for index in selected]
        self.depth_paths = [self.depth_paths[index] for index in selected]
        self.flow_paths = [self.flow_paths[index] for index in selected]
        if self.load_embeddings:
            self.embedding_paths = [
                self.embedding_paths[index] for index in selected
            ]
        self.poses = [self.poses[index] for index in selected]
        self.retained_inds = torch.tensor(selected, dtype=torch.long)

        self._verify_flow_pairs(selected)

    def load_poses(self):
        """Load the pose CSV; row k corresponds to the k-th RGB frame.

        The header is tX,tY,tZ,rX,rY,rZ,rW,time(s) and the trace is Unity world
        c2w (the unchanged create_transformation_matrix applies the axis fix).
        """
        with open(self.pose_path, "r", encoding="utf-8-sig") as handle:
            lines = [line for line in handle if line.strip()]
        if not lines:
            raise ValueError("Pose file {} is empty".format(self.pose_path))
        rows = lines[1:]
        if len(rows) != self.num_imgs:
            raise ValueError(
                "Pose file {} has {} data row(s) but the sequence has {} "
                "frame(s); every pose row must correspond to one frame in "
                "order".format(self.pose_path, len(rows), self.num_imgs)
            )

        poses = []
        previous_time = None
        for index, line in enumerate(rows):
            values = line.split(",")
            if len(values) != 8:
                raise ValueError(
                    "{}:{}: expected 8 comma-separated values, got {}".format(
                        self.pose_path, index + 2, len(values)
                    )
                )
            try:
                tx, ty, tz, rx, ry, rz, rw, timestamp = map(float, values)
            except ValueError:
                raise ValueError(
                    "{}:{}: non-numeric pose value {!r}".format(
                        self.pose_path, index + 2, line.strip()
                    )
                )
            if not np.all(np.isfinite(
                [tx, ty, tz, rx, ry, rz, rw, timestamp]
            )):
                raise ValueError(
                    "{}:{}: non-finite pose value".format(
                        self.pose_path, index + 2
                    )
                )
            if previous_time is not None and timestamp < previous_time:
                raise ValueError(
                    "{}:{}: timestamps must be non-decreasing ({:.6g} after "
                    "{:.6g}); the pose rows seem out of order".format(
                        self.pose_path, index + 2, timestamp, previous_time
                    )
                )
            previous_time = timestamp
            c2w = create_transformation_matrix(tx, ty, tz, rx, ry, rz, rw)
            poses.append(torch.from_numpy(c2w).float())
        return poses

    def _preprocess_flow(self, flow: np.ndarray):
        """Convert stored StereoMIS flow to the existing loss's displacement."""
        return -super()._preprocess_flow(flow)

    def _preprocess_depth(self, depth: np.ndarray):
        """Collapse EndoSLAM AOV depth layouts, then use the shared resize/scale.

        The Unity AOV depth PNGs are stored channel-last (RGBA with R=G=B, or
        grayscale). Depending on the GradSLAMDataset revision in use, a (H, W, 4)
        input may pass straight into the base's ``np.expand_dims(depth, -1)`` and
        become a 4-D (H, W, 4, 1) depth, which breaks ``depth.permute(2, 0, 1)``
        in initialize_first_timestep(). Canonicalizing to (H, W) here keeps the
        pipeline's (H, W, 1) / (1, H, W) contract independent of the base
        revision, without touching shared dataset code.
        """
        depth = np.asarray(depth)
        if depth.ndim == 3:
            if depth.shape[-1] not in (1, 3, 4):
                raise ValueError(
                    "Unsupported EndoSLAM depth shape: {}".format(depth.shape)
                )
            depth = depth[..., 0]
        elif depth.ndim != 2:
            raise ValueError(
                "EndoSLAM depth must be 2D or channel-last before preprocessing, "
                "got shape {}".format(depth.shape)
            )
        return super()._preprocess_depth(depth)

    def read_embedding_from_file(self, embedding_file_path):
        embedding = torch.load(embedding_file_path)
        return embedding.permute(0, 2, 3, 1)  # (1, H, W, embedding_dim)
