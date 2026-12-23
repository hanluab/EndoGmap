#!/usr/bin/env python3
"""Generate offline optical flow for EndoSLAM sequences consumed by EndoGMap.

Expected input layout (EndoSLAM / VR-Caps Unity AOV export), one directory per scene:

    <dataset-root>/<sequence>/Frames/image_XXXX.png
    <dataset-root>/<sequence>/Pixelwise Depths/aov_image_XXXX.png
    <dataset-root>/<sequence>/Poses/<pose>.csv

Everything is written next to the original data; RGB frames, depth maps and poses are
never modified:

    <dataset-root>/<sequence>/flow/flow_pairs.json       manifest (pairs + metadata)
    <dataset-root>/<sequence>/flow/0000_flow.tiff       first-frame zero placeholder
    <dataset-root>/<sequence>/flow/0001_flow.tiff       second generated frame, etc.

Storage encoding (identical to
data/preprocess_stereo/preprocess_stereomis_for_endogslam.py):
  * float32 RGB TIFF, channel 0 = u (R), channel 1 = v (G), channel 2 = u (B);
  * datasets/gradslam_datasets/basedataset.py::_preprocess_flow() keeps channels 0:2
    and expects raw pixel displacements, so no uint16 decoding and no renormalisation.

Direction / sign (identical to the StereoMIS reference script):
  * flow[y, x] = p_previous - p_current on the current frame's pixel grid.
  * Store calc(current, previous) directly, without negating the OpenCV result.
  * DIS uses PRESET_MEDIUM with spatial propagation; Farneback uses exactly the
    reference script's parameters.
  * EndoSLAMDataset converts this stored convention to p_current - p_previous
    for the existing utils/loss_helpers.py::warp_and_flow() loss.
  * File numbers start at 0000 for each sequence, independently of source frame
    ids and range/stride selection. The manifest preserves the original frame ids.

Frame pairing:
  * Default selection: positions start : end : stride of the sorted Frames list,
    exactly like GradSLAMDataset.train_test_split() slices the loader's file lists.
  * The first frame of every selection gets an exact zero flow and
    "prev_frame_id": null; flow is never computed across sequences.
  * --frames-file replaces the range selection with explicit frame-id lists (one
    list per file, repeatable). Consecutive ids inside one list define the pairs;
    --split train-test generates both lists of the standard 7:1 split directly,
    with every 8th source position reserved for testing. For reproducing the
    existing C3VD baseline, use the default --split all instead: the loader
    filters original flow files, warns about pair mismatches, and continues.
    Missing flow files still cause an error.

Error handling: missing frames, duplicate frame ids, non-contiguous ids, image read
failures, inconsistent resolutions, missing depth/pose files and untouched or stale
flow output all raise errors that name the offending file, so problems can be
located without inspecting the whole dataset.

Examples:

    # whole Colon sequence, one pair per adjacent frame (defaults to OpenCV DIS)
    python data/preprocess_endoslam/generate_endoslam_flow.py \
        --data-root /root/workspace/endo/EndoGSLAM/data/EndoSLAM --sequence Colon

    # every 2nd retained frame of a long sequence, Farneback
    python data/preprocess_endoslam/generate_endoslam_flow.py \
        --data-root /root/workspace/endo/EndoGSLAM/data/EndoSLAM --sequence Colon \
        --start 0 --end 4000 --stride 2 --method farneback

    # explicit train/test subsets of a 7:1 split in a single run
    python data/preprocess_endoslam/generate_endoslam_flow.py \
        --data-root /root/workspace/endo/EndoGSLAM/data/EndoSLAM --sequence Colon \
        --frames-file train_ids.txt --frames-file test_ids.txt

    # optional corrected pairs for 7:1 split (changes C3VD baseline behavior)
    python data/preprocess_endoslam/generate_endoslam_flow.py \
        --data-root /root/workspace/endo/EndoGSLAM/data/EndoSLAM --sequence Colon \
        --split train-test --overwrite

    # every sequence below the data root
    python data/preprocess_endoslam/generate_endoslam_flow.py \
        --data-root /root/workspace/endo/EndoGSLAM/data/EndoSLAM --all

Dependencies: numpy, opencv-python(-headless), tifffile, imageio, tqdm.
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import tifffile
from tqdm import tqdm


FRAME_DIR = "Frames"
DEPTH_DIR = "Pixelwise Depths"
POSE_DIR = "Poses"
FLOW_DIR = "flow"

FLOW_SUFFIX = "_flow.tiff"
MANIFEST_NAME = "flow_pairs.json"

# Keep in sync with datasets/gradslam_datasets/endoslam.py (asserted by the tests).
CONVENTION_NAME = "current_to_previous_lookup"
CONVENTION_DESCRIPTION = (
    "flow[y, x] = p_previous - p_current, where p_current = (x, y) is a pixel of the "
    "current retained frame and p_previous is the location in the previous retained "
    "frame of the same content; equals calcOpticalFlowX(current, previous), "
    "matching the StereoMIS preprocessing script. Sampling the previous frame at "
    "p_current + flow reproduces the current frame content. EndoSLAMDataset "
    "negates the stored displacement for the existing warp_and_flow loss."
)

SUPPORTED_METHODS = ("dis", "farneback")


# --------------------------------------------------------------------------- #
# frame id / file discovery helpers
# --------------------------------------------------------------------------- #
def read_frame_ids(paths, what):
    """Parse the trailing integer of every file name; detect duplicates."""
    ids = []
    seen = {}
    for path in paths:
        match = re.search(r"(\d+)$", Path(path).stem)
        if match is None:
            raise ValueError(
                "{} file {} has no numeric frame id suffix".format(what, path)
            )
        frame_id = int(match.group(1))
        if frame_id in seen:
            raise ValueError(
                "Duplicate {} frame id {}: {} and {}".format(
                    what, frame_id, seen[frame_id], path
                )
            )
        seen[frame_id] = path
        ids.append(frame_id)
    return ids


def sorted_frame_paths(directory, what):
    """List files and sort them by parsed frame id (loader-equivalent order)."""
    files = [Path(p) for p in directory.glob("*.png")]
    if not files:
        raise FileNotFoundError("No PNG files found in {}".format(directory))
    ids = read_frame_ids(files, what)
    order = np.argsort(ids, kind="stable")
    files = [files[i] for i in order]
    ids = [ids[i] for i in order]
    return ids, files


def check_contiguous(ids, what):
    if not ids:
        raise ValueError("No {} frames".format(what))
    expected_end = ids[0] + len(ids)
    missing = sorted(set(range(ids[0], expected_end)) - set(ids))
    if missing:
        sample = ", ".join(str(v) for v in missing[:10])
        raise ValueError(
            "{} frame ids are not contiguous from {} to {}: missing {}{}".format(
                what, ids[0], expected_end - 1, sample,
                " ..." if len(missing) > 10 else "",
            )
        )


def count_pose_rows(pose_path):
    """Number of pose data rows (header excluded) in an EndoSLAM pose CSV."""
    with open(str(pose_path), "r", encoding="utf-8-sig") as handle:
        lines = [line for line in handle if line.strip()]
    if not lines:
        raise ValueError("Pose file {} is empty".format(pose_path))
    return len(lines) - 1


# --------------------------------------------------------------------------- #
# image / flow helpers
# --------------------------------------------------------------------------- #
def read_frame_gray(path):
    """Read a frame exactly like the dataset loader sees it (RGB via imageio)."""
    try:
        image = np.asarray(imageio.imread(str(path)))
    except Exception as exc:  # imageio raises various decoder errors
        raise IOError("Cannot read image {}: {}".format(path, exc))
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3:
        if image.shape[2] < 3:
            raise ValueError(
                "Unsupported image with {} channels: {}".format(image.shape[2], path)
            )
        gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    else:
        raise ValueError("Unsupported image shape {} in {}".format(image.shape, path))
    if gray.dtype != np.uint8:
        raise ValueError(
            "Expected an 8-bit frame, got {} in {}; convert the frames first".format(
                gray.dtype, path
            )
        )
    return np.ascontiguousarray(gray)


class FlowComputer:
    """OpenCV estimator matching the StereoMIS current-to-previous flow."""

    def __init__(self, method):
        if method not in SUPPORTED_METHODS:
            raise ValueError(
                "Unsupported flow method {!r}; expected one of {}".format(
                    method, SUPPORTED_METHODS
                )
            )
        self.method = method

    def compute(self, current_gray, previous_gray):
        """Return float32 (H, W, 2) with flow = p_previous - p_current.

        Both inputs are uint8 grayscale frames of identical shape. See the module
        docstring for the stored direction, shared with StereoMIS.
        """
        if current_gray.shape != previous_gray.shape:
            raise ValueError(
                "Flow pair resolution mismatch: current {} vs previous {}".format(
                    current_gray.shape, previous_gray.shape
                )
            )
        if self.method == "dis":
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            dis.setUseSpatialPropagation(True)
            lookup = dis.calc(current_gray, previous_gray, None)
        else:
            lookup = cv2.calcOpticalFlowFarneback(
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
        return lookup.astype(np.float32)


def compute_flow_current_to_previous(current_gray, previous_gray, method="dis",
                                     computer=None):
    """Module-level convenience wrapper used by tests and small scripts."""
    if computer is None:
        computer = FlowComputer(method)
    return computer.compute(current_gray, previous_gray)


def save_direct_float_flow(path, flow_uv):
    """Save the exact input expected by the unchanged _preprocess_flow().

    Mirrors data/preprocess_stereo/preprocess_stereomis_for_endogslam.py: float32 RGB
    TIFF with channels [u, v, u] and compression, so both tifffile-style reads (take
    channels 0:2) and accidental OpenCV BGR reads keep flow[..., :2] correct.
    """
    if flow_uv.ndim != 3 or flow_uv.shape[2] != 2:
        raise ValueError("Expected flow HxWx2, got {}".format(flow_uv.shape))
    rgb = np.zeros((flow_uv.shape[0], flow_uv.shape[1], 3), dtype=np.float32)
    rgb[..., 0] = flow_uv[..., 0]
    rgb[..., 1] = flow_uv[..., 1]
    rgb[..., 2] = flow_uv[..., 0]
    tifffile.imwrite(str(path), rgb, photometric="rgb", compression="zlib")


# --------------------------------------------------------------------------- #
# selection handling
# --------------------------------------------------------------------------- #
def parse_frames_file(path):
    """Read one explicit frame-id list (one integer per line, '#' comments)."""
    ids = []
    with open(str(path), "r", encoding="utf-8-sig") as handle:
        for line_no, raw in enumerate(handle, 1):
            token = raw.strip()
            if not token or token.startswith("#"):
                continue
            try:
                ids.append(int(token))
            except ValueError:
                raise ValueError(
                    "{}:{}: expected a frame id, got {!r}".format(path, line_no, token)
                )
    if not ids:
        raise ValueError("Frame list {} does not contain any frame id".format(path))
    seen = {}
    duplicates = []
    for frame_id in ids:
        if frame_id in seen:
            duplicates.append(frame_id)
        seen[frame_id] = True
    if duplicates:
        raise ValueError(
            "Frame list {} repeats ids: {}".format(
                path, ", ".join(str(v) for v in sorted(set(duplicates))[:10])
            )
        )
    return ids


def build_selection(args, available_ids):
    """Return the list of per-run frame-id lists defining consecutive pairs."""
    split = getattr(args, "split", "all")
    if split not in ("all", "train-test"):
        raise ValueError("Unsupported --split {!r}".format(split))
    if args.frames_file and split != "all":
        raise ValueError("Use either --split train-test or --frames-file, not both")
    if args.frames_file:
        lists = [parse_frames_file(path) for path in args.frames_file]
    else:
        start = args.start
        end = len(available_ids) if args.end == -1 else args.end
        if args.stride <= 0:
            raise ValueError("--stride must be positive")
        if not (0 <= start < end <= len(available_ids)):
            raise ValueError(
                "Invalid selection: start={}, end={}, available={}".format(
                    start, end, len(available_ids)
                )
            )
        if split == "train-test":
            # Match EndoSLAMDataset.train_test_split(): split by source position,
            # not numeric frame id, which may start at 1 or another offset.
            if start != 0 or args.stride != 1:
                raise ValueError("--split train-test requires --start 0 and --stride 1")
            train_ids = [available_ids[i] for i in range(end) if (i + 1) % 8 != 0]
            test_ids = [available_ids[i] for i in range(end) if (i + 1) % 8 == 0]
            if not test_ids:
                raise ValueError("--split train-test requires at least 8 frames")
            lists = [train_ids, test_ids]
        else:
            lists = [available_ids[start:end:args.stride]]

    used = set()
    available = set(available_ids)
    selection = []
    for frame_list in lists:
        if any(b <= a for a, b in zip(frame_list, frame_list[1:])):
            raise ValueError(
                "Frame lists must be strictly increasing (previous frame first); "
                "got {}".format(frame_list[:10])
            )
        for frame_id in frame_list:
            if frame_id not in available:
                raise ValueError(
                    "Frame id {} from the frame list is not part of the sequence "
                    "(available range [{}, {}])".format(
                        frame_id, available_ids[0], available_ids[-1]
                    )
                )
        for frame_id in frame_list:
            if frame_id in used:
                raise ValueError(
                    "Frame id {} appears in more than one selection list".format(frame_id)
                )
            used.add(frame_id)
        selection.append(frame_list)
    return selection


def selection_entries(selection):
    """Build (frame_id, prev_frame_id-or-None) pairs per selection list."""
    entries = []
    for frame_list in selection:
        for index, frame_id in enumerate(frame_list):
            previous = frame_list[index - 1] if index > 0 else None
            entries.append((frame_id, previous))
    return entries


# --------------------------------------------------------------------------- #
# per-sequence generation
# --------------------------------------------------------------------------- #
def sequence_directories(data_root, sequence):
    sequence_dir = Path(data_root) / sequence
    frame_dir = sequence_dir / FRAME_DIR
    depth_dir = sequence_dir / DEPTH_DIR
    pose_dir = sequence_dir / POSE_DIR
    if not frame_dir.is_dir():
        raise FileNotFoundError("Missing frame directory {}".format(frame_dir))
    if not depth_dir.is_dir():
        raise FileNotFoundError("Missing depth directory {}".format(depth_dir))
    if not pose_dir.is_dir():
        raise FileNotFoundError("Missing pose directory {}".format(pose_dir))
    return sequence_dir, frame_dir, depth_dir, pose_dir


def check_sequence_consistency(frame_ids, frame_paths, depth_dir, pose_dir):
    """Validate frame/depth/pose correspondence before generating any flow."""
    depth_ids, _ = sorted_frame_paths(depth_dir, "depth")
    if depth_ids != frame_ids:
        raise ValueError(
            "Depth frame ids do not match RGB frame ids in {}".format(depth_dir)
        )
    pose_files = sorted(pose_dir.glob("*.csv"))
    if not pose_files:
        raise FileNotFoundError("No pose CSV found in {}".format(pose_dir))
    if len(pose_files) > 1:
        raise ValueError(
            "Multiple pose CSVs found in {}: {}; keep exactly one".format(
                pose_dir, ", ".join(p.name for p in pose_files)
            )
        )
    pose_rows = count_pose_rows(pose_files[0])
    if pose_rows != len(frame_ids):
        raise ValueError(
            "Pose rows ({}) do not match RGB frames ({}) in {}; every pose row must "
            "correspond to one frame in order".format(
                pose_rows, len(frame_ids), pose_files[0]
            )
        )
    return pose_files[0]


def check_output_available(flow_dir, planned_names, overwrite):
    """Refuse to silently replace or mix with existing flow output."""
    manifest_path = flow_dir / MANIFEST_NAME
    existing_flow = sorted(flow_dir.glob("*" + FLOW_SUFFIX)) if flow_dir.is_dir() else []
    if not flow_dir.exists():
        return manifest_path
    if not existing_flow and not manifest_path.exists():
        return manifest_path
    if not overwrite:
        raise FileExistsError(
            "{} already contains flow output ({} file(s), manifest {}); pass "
            "--overwrite to replace it or choose another sequence "
            "directory".format(
                flow_dir, len(existing_flow), "present" if manifest_path.exists() else "absent"
            )
        )
    orphans = sorted(
        path.name for path in existing_flow
        if path.name not in planned_names and path.name != MANIFEST_NAME
    )
    if orphans:
        sample = ", ".join(orphans[:10])
        raise RuntimeError(
            "{} contains flow files outside the requested selection: {}{}. Remove "
            "them or generate every needed subset in one run (repeat "
            "--frames-file)".format(
                flow_dir, sample, " ..." if len(orphans) > 10 else ""
            )
        )
    return manifest_path


def generate_sequence(data_root, sequence, args):
    """Generate flow for one sequence; returns a summary dict."""
    sequence_dir, frame_dir, depth_dir, pose_dir = sequence_directories(
        data_root, sequence
    )
    frame_ids, frame_paths = sorted_frame_paths(frame_dir, "RGB")
    check_contiguous(frame_ids, "RGB")
    check_sequence_consistency(frame_ids, frame_paths, depth_dir, pose_dir)

    selection = build_selection(args, frame_ids)
    entries = selection_entries(selection)

    unique_entries = {}
    for frame_id, previous in entries:
        if frame_id in unique_entries:
            raise ValueError(
                "Frame {} would receive two different flow pairs".format(frame_id)
            )
        unique_entries[frame_id] = previous

    flow_dir = sequence_dir / FLOW_DIR
    flow_dir.mkdir(parents=True, exist_ok=True)
    # Number generated files from 0000; frame identity comes from the manifest.
    ordered_entries = sorted(unique_entries.items())
    name_by_id = {
        frame_id: "{:04d}{}".format(index, FLOW_SUFFIX)
        for index, (frame_id, _) in enumerate(ordered_entries)
    }
    planned_names = set(name_by_id.values())
    manifest_path = check_output_available(flow_dir, planned_names, args.overwrite)

    path_by_id = {frame_id: path for frame_id, path in zip(frame_ids, frame_paths)}
    needed_as_previous = {p for p in unique_entries.values() if p is not None}

    computer = FlowComputer(args.method)
    gray_cache = {}
    canonical_shape = None
    manifest_entries = []
    started = time.time()

    for frame_id, previous_id in tqdm(
        ordered_entries, desc="{} flow".format(sequence), unit="frame"
    ):
        current_path = path_by_id[frame_id]
        if frame_id in gray_cache:
            current_gray = gray_cache.pop(frame_id)
        else:
            current_gray = read_frame_gray(current_path)
        if canonical_shape is None:
            canonical_shape = current_gray.shape
        elif current_gray.shape != canonical_shape:
            raise ValueError(
                "Frame {} has resolution {}, expected {} (first frame of the "
                "selection)".format(current_path, current_gray.shape, canonical_shape)
            )

        if previous_id is None:
            flow = np.zeros(
                (current_gray.shape[0], current_gray.shape[1]), dtype=np.float32
            )
            flow = np.stack([flow, flow], axis=-1)
        else:
            previous_path = path_by_id.get(previous_id)
            if previous_path is None:
                raise ValueError(
                    "Frame {} is not available for pair {} -> {}".format(
                        previous_id, previous_id, frame_id
                    )
                )
            if previous_id in gray_cache:
                previous_gray = gray_cache[previous_id]
            else:
                previous_gray = read_frame_gray(previous_path)
            if previous_gray.shape != current_gray.shape:
                raise ValueError(
                    "Pair {} -> {} has inconsistent resolutions: {} vs {}".format(
                        previous_id, frame_id, previous_gray.shape, current_gray.shape
                    )
                )
            flow = computer.compute(current_gray, previous_gray)

        file_name = name_by_id[frame_id]
        save_direct_float_flow(flow_dir / file_name, flow)
        manifest_entries.append(
            {"frame_id": frame_id, "prev_frame_id": previous_id, "file": file_name}
        )
        if frame_id in needed_as_previous:
            gray_cache[frame_id] = current_gray
        for cached_id in list(gray_cache):
            if cached_id not in needed_as_previous:
                del gray_cache[cached_id]

    manifest = {
        "version": 1,
        "sequence": sequence,
        "convention": CONVENTION_NAME,
        "convention_description": CONVENTION_DESCRIPTION,
        "method": args.method,
        "image_size": [int(canonical_shape[1]), int(canonical_shape[0])],
        "frame_ids": frame_ids,
        "selection": (
            {"kind": "frame_lists", "lists": selection}
            if args.frames_file
            else {"kind": "train_test", "start": args.start, "end": args.end,
                  "stride": args.stride, "lists": selection}
            if getattr(args, "split", "all") == "train-test"
            else {
                "kind": "range",
                "start": args.start,
                "end": args.end,
                "stride": args.stride,
            }
        ),
        "entries": manifest_entries,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": "data/preprocess_endoslam/generate_endoslam_flow.py",
    }
    validate_generated(flow_dir, manifest, path_by_id)
    with open(str(manifest_path), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    elapsed = time.time() - started
    return {
        "sequence": sequence,
        "frames": len(manifest_entries),
        "pairs": len(manifest_entries) - sum(
            1 for _, previous in ordered_entries if previous is None
        ),
        "resolution": list(manifest["image_size"]),
        "method": args.method,
        "flow_dir": str(flow_dir),
        "manifest": str(manifest_path),
        "elapsed_s": round(elapsed, 1),
    }


def validate_generated(flow_dir, manifest, path_by_id):
    """Re-read written files: dtype/shape, [u, v, u] encoding, zero first frames.

    One non-zero pair is recomputed and compared bit-exactly to its file, which
    catches storage or sign regressions without paying a full second pass.
    """
    size_w, size_h = manifest["image_size"]
    checked_nonzero = False
    first = None
    for entry in manifest["entries"]:
        path = flow_dir / entry["file"]
        if not path.is_file():
            raise IOError("Expected written flow file is missing: {}".format(path))
        if first is None:
            first = (entry, path)
        with tifffile.TiffFile(str(path)) as tif:
            page = tif.pages[0]
            shape = tuple(page.shape)
            dtype = page.dtype
        if shape != (size_h, size_w, 3) or np.dtype(dtype) != np.float32:
            raise RuntimeError(
                "Flow file {} must be float32 RGB {}, got {} {}".format(
                    path, (size_h, size_w, 3), shape, dtype
                )
            )

    entry, path = first
    data = tifffile.imread(str(path)).astype(np.float32)
    if not np.array_equal(data[..., 0], data[..., 2]):
        raise RuntimeError(
            "Flow file {} does not follow the [u, v, u] channel encoding".format(path)
        )
    if entry["prev_frame_id"] is None and not np.all(data[..., :2] == 0.0):
        raise RuntimeError(
            "First frame {} must have exactly zero flow in {}".format(
                entry["frame_id"], path
            )
        )

    for entry in manifest["entries"]:
        if entry["prev_frame_id"] is None or checked_nonzero:
            continue
        path = flow_dir / entry["file"]
        current = read_frame_gray(path_by_id[entry["frame_id"]])
        previous = read_frame_gray(path_by_id[entry["prev_frame_id"]])
        recomputed = compute_flow_current_to_previous(
            current, previous, method=manifest["method"]
        )
        stored = tifffile.imread(str(path)).astype(np.float32)
        if not np.array_equal(stored[..., :2], recomputed):
            raise RuntimeError(
                "Flow file {} does not match a fresh computation; storage or sign "
                "regression".format(path)
            )
        checked_nonzero = True


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def discover_sequences(data_root):
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError("Data root {} does not exist".format(data_root))
    sequences = sorted(
        child.name for child in root.iterdir()
        if child.is_dir() and (child / FRAME_DIR).is_dir()
    )
    if not sequences:
        raise FileNotFoundError(
            "No sequence directories with a {} folder found below {}".format(
                FRAME_DIR, data_root
            )
        )
    return sequences


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate EndoSLAM offline flow for EndoGMap "
                    "(StereoMIS current-to-previous flow, float32 RGB TIFF)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", default="/root/workspace/Endo-2DTAM/data/EndoSLAM",
                        help="Dataset root containing <sequence> folders")
    parser.add_argument("--sequence", action="append", default=[],
                        help="Sequence folder name; repeat for several sequences")
    parser.add_argument("--all", action="store_true",
                        help="Process every sequence below --data-root")
    parser.add_argument("--method", choices=SUPPORTED_METHODS, default="dis",
                        help="OpenCV optical flow algorithm")
    parser.add_argument("--start", type=int, default=0,
                        help="First position of the retained selection")
    parser.add_argument("--end", type=int, default=-1,
                        help="Exclusive end position; -1 uses every frame")
    parser.add_argument("--stride", type=int, default=1,
                        help="Retain every n-th frame; flow pairs follow it")
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument("--split", choices=("all", "train-test"), default="all",
                                 help="Generate full-sequence pairs or both subsets "
                                      "of the standard 7:1 train/test split")
    selection_group.add_argument("--frames-file", action="append", default=[],
                        help="Explicit frame-id list (repeatable); consecutive ids "
                             "inside one list define the pairs; overrides "
                             "--start/--end/--stride")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing flow output of the same selection")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.all and args.sequence:
        raise SystemExit("Use either --all or --sequence, not both")
    if not args.all and not args.sequence:
        raise SystemExit("Specify --sequence NAME (repeatable) or --all")
    if args.frames_file and (args.start != 0 or args.end != -1 or args.stride != 1):
        raise SystemExit(
            "--frames-file overrides --start/--end/--stride; do not pass both"
        )

    sequences = discover_sequences(args.data_root) if args.all else args.sequence
    failures = []
    summaries = []
    for sequence in sequences:
        try:
            summary = generate_sequence(args.data_root, sequence, args)
        except Exception as exc:  # keep processing the remaining sequences
            failures.append((sequence, exc))
            print("ERROR [{}]: {}".format(sequence, exc), file=sys.stderr)
            continue
        summaries.append(summary)
        print(
            "OK [{}]: {} frame(s), {} pair(s), {}x{}, method={}, {:.1f}s".format(
                sequence,
                summary["frames"],
                summary["pairs"],
                summary["resolution"][0],
                summary["resolution"][1],
                summary["method"],
                summary["elapsed_s"],
            )
        )
        print("    flow:     {}".format(summary["flow_dir"]))
        print("    manifest: {}".format(summary["manifest"]))
        print(
            "    loader:   EndoSLAMDataset(basedir={!r}, sequence={!r})".format(
                str(Path(args.data_root)), sequence
            )
        )

    if failures:
        print(
            "{} sequence(s) failed: {}".format(
                len(failures), ", ".join(name for name, _ in failures)
            ),
            file=sys.stderr,
        )
        return 1
    print("Generated flow for {} sequence(s).".format(len(summaries)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
