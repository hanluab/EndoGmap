#!/usr/bin/env python3
"""Create fixed-range pseudo-colour previews for StereoMIS metric depth TIFFs.

Expected depth encoding:
    uint16 TIFF, value / depth_scale = depth in millimetres
    value 0 = invalid depth

The source TIFF is read-only and is never modified. For a StereoMIS dataset
root, previews are written beside each sequence's depth directory:

    seq_0000/depth/0000_depth.tiff
    seq_0000/depth_vis/0000_depth_vis.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def find_depth_files(input_path):
    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in (".tif", ".tiff"):
            raise ValueError("Input file must be a TIFF: {}".format(input_path))
        return [input_path]

    if not input_path.is_dir():
        raise FileNotFoundError(str(input_path))

    # Accept a depth/ directory, one seq_XXXX directory, or a dataset root.
    if input_path.name == "depth":
        files = sorted(input_path.glob("*_depth.tif*"))
    elif (input_path / "depth").is_dir():
        files = sorted((input_path / "depth").glob("*_depth.tif*"))
    else:
        files = sorted(input_path.glob("seq_*/depth/*_depth.tif*"))

    if not files:
        raise RuntimeError("No *_depth.tif or *_depth.tiff files found under {}".format(input_path))
    return files


def output_path_for(depth_path, output):
    name = depth_path.stem
    if name.endswith("_depth"):
        name = name[:-len("_depth")]
    filename = name + "_depth_vis.png"

    if output is not None:
        output = output.expanduser().resolve()
        if output.suffix.lower() == ".png":
            return output
        return output / depth_path.parent.parent.name / filename

    # Default: seq_XXXX/depth_vis/XXXX_depth_vis.png
    return depth_path.parent.parent / "depth_vis" / filename


def colourize_depth(depth_mm, min_depth_mm, max_depth_mm):
    valid = np.isfinite(depth_mm) & (depth_mm > 0.0)
    normalized = (
        (depth_mm - float(min_depth_mm))
        / float(max_depth_mm - min_depth_mm)
        * 255.0
    )
    normalized = np.clip(normalized, 0.0, 255.0).astype(np.uint8)
    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    heatmap[~valid] = (0, 0, 0)
    return heatmap, valid


def add_colour_bar(image, min_depth_mm, max_depth_mm, valid_ratio):
    height = image.shape[0]
    panel_width = 150
    panel = np.full((height, panel_width, 3), 245, dtype=np.uint8)

    top = 35
    bottom = max(top + 2, height - 55)
    bar_height = bottom - top
    gradient = np.linspace(255, 0, bar_height, dtype=np.uint8).reshape(-1, 1)
    gradient = np.repeat(gradient, 24, axis=1)
    bar = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
    panel[top:bottom, 12:36] = bar
    cv2.rectangle(panel, (11, top - 1), (36, bottom), (40, 40, 40), 1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, "Depth (mm)", (8, 22), font, 0.46, (20, 20, 20), 1, cv2.LINE_AA)
    values = [max_depth_mm, (min_depth_mm + max_depth_mm) / 2.0, min_depth_mm]
    positions = [top + 5, (top + bottom) // 2 + 5, bottom]
    for value, y in zip(values, positions):
        cv2.putText(
            panel,
            "{:.1f}".format(value),
            (44, int(y)),
            font,
            0.43,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        panel,
        "valid: {:.1f}%".format(valid_ratio * 100.0),
        (8, height - 28),
        font,
        0.40,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(panel, "black: invalid", (8, height - 10), font, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([image, panel], axis=1)


def visualize_one(depth_path, output_path, depth_scale, min_depth_mm, max_depth_mm):
    encoded = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if encoded is None:
        raise RuntimeError("Cannot read {}".format(depth_path))
    if encoded.ndim != 2:
        raise ValueError("Depth must be single-channel, got {} in {}".format(encoded.shape, depth_path))
    if encoded.dtype != np.uint16:
        raise ValueError(
            "Expected uint16 metric depth, got {} in {}. "
            "This is probably an old per-frame normalized depth and cannot be shown in millimetres."
            .format(encoded.dtype, depth_path)
        )

    depth_mm = encoded.astype(np.float32) / float(depth_scale)
    heatmap, valid = colourize_depth(depth_mm, min_depth_mm, max_depth_mm)
    preview = add_colour_bar(heatmap, min_depth_mm, max_depth_mm, float(valid.mean()))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), preview):
        raise IOError("Failed to write {}".format(output_path))

    valid_values = depth_mm[valid]
    if valid_values.size:
        print(
            "{} -> {} | valid={:.1f}% | depth={:.2f}~{:.2f} mm".format(
                depth_path,
                output_path,
                valid.mean() * 100.0,
                float(valid_values.min()),
                float(valid_values.max()),
            )
        )
    else:
        print("{} -> {} | no valid depth".format(depth_path, output_path))


def build_parser():
    parser = argparse.ArgumentParser(description="Visualize StereoMIS uint16 metric depth TIFFs")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="One TIFF, a depth/ directory, seq_XXXX directory, or StereoMIS dataset root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output PNG for one file, or output directory",
    )
    parser.add_argument(
        "--depth-scale",
        type=float,
        default=10.0,
        help="Stored value divided by this gives millimetres (default: 10.0)",
    )
    parser.add_argument("--min-depth-mm", type=float, default=5.0)
    parser.add_argument("--max-depth-mm", type=float, default=300.0)
    return parser


def main():
    args = build_parser().parse_args()
    if args.depth_scale <= 0:
        raise ValueError("--depth-scale must be positive")
    if args.max_depth_mm <= args.min_depth_mm:
        raise ValueError("--max-depth-mm must be greater than --min-depth-mm")

    files = find_depth_files(args.input)
    if args.output is not None and args.output.suffix.lower() == ".png" and len(files) != 1:
        raise ValueError("A PNG --output can only be used with one input TIFF")

    for depth_path in files:
        visualize_one(
            depth_path,
            output_path_for(depth_path, args.output),
            args.depth_scale,
            args.min_depth_mm,
            args.max_depth_mm,
        )
    print("Done: generated {} depth visualization(s)".format(len(files)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("ERROR: {}".format(exc), file=sys.stderr)
        raise
