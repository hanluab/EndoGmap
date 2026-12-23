"""Evaluate primary EndoGMap geometry metrics and surface coverage. See docs/geometry_evaluation.md."""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.geometry_metrics import (
    VoxelFusion, depth_to_cloud, load_c3vd_poses, rigid_alignment, sample_obj_surface,
    select_frame_ids, surface_metrics, transform_points,
    unpack_trajectories,
)
from utils.geometry_reporting import (
    primary_result, coverage_rows, explicit_batch_coverage, write_coverage_reports, write_table,
    write_geometry_summary,
)


def natural_key(path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def depth_paths(sequence_dir, folder):
    paths = sorted((sequence_dir / folder).glob("*.tif*"), key=natural_key)
    if not paths:
        raise ValueError(f"No TIFF depth frames in {sequence_dir / folder}")
    return paths


def read_depth(path, height, width, encoding):
    import cv2
    # imdecode also supports Unicode paths on Windows OpenCV builds.
    depth = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise ValueError(f"Cannot read single-channel depth: {path}")
    # Explicit encoding prevents using the loader's /2.55 on original uint16 GT.
    expected = np.uint8 if encoding == "processed8" else np.uint16
    if depth.dtype != expected:
        raise ValueError(f"{path}: {encoding} expects {expected}, got {depth.dtype}")
    depth = depth.astype(np.float64) * (100. / (255 if encoding == "processed8" else 65535))
    if encoding == "raw16":
        # Exactly the pinhole undistortion used in data/preprocess_c3vd/undisort.py.
        # Preserve float precision. Undistort before resizing.
        scale_x, scale_y = depth.shape[1] / 1350., depth.shape[0] / 1080.
        k = np.array([[802.319 * scale_x, 0, 668.286 * scale_x],
                      [0, 801.885 * scale_y, 547.733 * scale_y], [0, 0, 1]])
        depth = cv2.undistort(depth, k, np.array([-0.42234, 0.10654, 0., 0.]))
    if depth.shape != (height, width):
        depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    return depth


def evaluate_sequence(args, sequence_dir, params_path, output_dir):
    # allow_pickle=False: params.npz produced by main.py contains numeric arrays.
    with np.load(params_path, allow_pickle=False) as archive:
        params = {key: archive[key] for key in archive.files}
    raw_poses = load_c3vd_poses(sequence_dir / "pose.txt", args.pose_layout)
    frame_ids = (np.loadtxt(args.frame_ids, dtype=int, ndmin=1) if args.frame_ids else
                 select_frame_ids(len(raw_poses), args.split, args.start, args.end, args.stride))
    frame_ids, gt_c2w, est_c2w = unpack_trajectories(params, raw_poses, frame_ids, args.unit_mm)
    alignment = rigid_alignment(est_c2w, gt_c2w, args.alignment)
    height, width = int(params["org_height"]), int(params["org_width"])
    intrinsics = np.asarray(params["intrinsics"], dtype=float)[:3, :3]
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all() or np.any(np.diag(intrinsics) <= 0):
        raise ValueError("Invalid saved intrinsics")
    selected = np.arange(0, len(frame_ids), args.frame_step)
    metadata = {"sequence": sequence_dir.name, "params": str(params_path.resolve()),
                "sequence_dir": str(sequence_dir.resolve()), "arguments": vars(args),
                "alignment_pred_to_gt": alignment.tolist(), "frame_ids": frame_ids.tolist(),
                "surface_frame_ids": frame_ids[selected].tolist(), "height": height, "width": width,
                "intrinsics": intrinsics.tolist(), "distance_unit": "mm", "scale_alignment": False,
                "chamfer_convention": "half sum of directional means; L2 uses squared distances (mm^2)",
                "normal_convention": "symmetric mean absolute cosine; invalid normals excluded only from NC",
                "warnings": []}
    metrics = {}
    mesh_path = Path(args.gt_mesh) if args.gt_mesh else sequence_dir / "coverage_mesh.obj"
    use_mesh = args.gt_source == "mesh" or (args.gt_source == "auto" and mesh_path.is_file())
    paths = None
    if not use_mesh:
        paths = depth_paths(sequence_dir, args.depth_folder)
        if len(paths) != len(raw_poses):
            raise ValueError("Depth file count must equal pose count; missing frames must not shift IDs")
        gt_fusion = VoxelFusion(args.voxel_mm)
        for progress, idx in enumerate(selected, 1):
            depth = read_depth(paths[frame_ids[idx]], height, width, args.depth_encoding)
            gt_fusion.add(*depth_to_cloud(depth, intrinsics, gt_c2w[idx], args.pixel_stride,
                                          args.max_depth_mm, args.normal_edge_relative))
            if progress % 20 == 0 or progress == len(selected):
                print(f"[{sequence_dir.name}] GT depth frames {progress}/{len(selected)}", flush=True)
        gt, gn = gt_fusion.finish(args.max_points, args.seed)
        metadata["gt_source"] = "fused_gt_depth"
        metadata["gt_scope"] = "valid depths of selected surface frames"
        if args.depth_encoding == "processed8":
            metadata["warnings"].append("GT uses quantized 8-bit depth (100/255 mm step); prefer reference mesh or raw16")
    else:
        gt, gn, mesh_info = sample_obj_surface(mesh_path, args.max_points, args.seed,
                                               observed_only=args.mesh_scope == "observed")
        # Mesh is in original physical world coordinates (mm). Pose translations
        # are in SLAM units, converted separately before changing world frame.
        mesh_to_first = raw_poses[frame_ids[0]].copy()
        mesh_to_first[:3, 3] *= args.unit_mm
        mesh_to_first = np.linalg.inv(mesh_to_first)
        gt = transform_points(gt * args.mesh_unit_mm, mesh_to_first)
        gn = gn @ mesh_to_first[:3, :3].T
        metadata.update(gt_source="reference_mesh", gt_mesh=str(mesh_path.resolve()),
                        gt_scope=args.mesh_scope, gt_mesh_sampling=mesh_info)
        metadata["warnings"].append("Mesh coverage describes the complete C3VD sequence; use depth GT for a partial-run scope")
    if args.pred_mesh:
        pred, pn, mesh_info = sample_obj_surface(args.pred_mesh, args.max_points, args.seed + 1)
        pred *= args.unit_mm
        metadata.update(pred_source="predicted_mesh_in_slam_world", pred_mesh_sampling=mesh_info)
    else:
        from utils.geometry_render import GaussianDepthRenderer
        renderer = GaussianDepthRenderer(params, intrinsics, height, width, args.unit_mm,
                                           args.device, args.max_depth_mm, backend=args.renderer_backend)
        pred_fusion = VoxelFusion(args.voxel_mm)
        for progress, idx in enumerate(selected, 1):
            depth = renderer.render(est_c2w[idx], args.silhouette_threshold)
            pred_fusion.add(*depth_to_cloud(depth, intrinsics, est_c2w[idx], args.pixel_stride,
                                            args.max_depth_mm, args.normal_edge_relative))
            if progress % 20 == 0 or progress == len(selected):
                print(f"[{sequence_dir.name}] surface frames {progress}/{len(selected)}", flush=True)
        pred, pn = pred_fusion.finish(args.max_points, args.seed + 1)
        metadata["rasterizer_backend"] = renderer.backend
        metadata["pred_source"] = f"final_{renderer.backend}_gaussian_map_expected_depth_fusion"
        metadata["pred_surface_definition"] = "alpha-normalized expected z-depth at estimated cameras, alpha thresholded"
    pred, pn = transform_points(pred, alignment), pn @ alignment[:3, :3].T
    metrics["surface"] = surface_metrics(pred, gt, pn, gn, args.thresholds_mm)
    if args.save_clouds:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output_dir / "evaluation_clouds.npz", pred_points_mm=pred,
                            pred_normals=pn, gt_points_mm=gt, gt_normals=gn)
    output_dir.mkdir(parents=True, exist_ok=True)
    result = primary_result({"metadata": metadata, **metrics})
    (output_dir / "geometry_metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_table(output_dir / "coverage.csv", coverage_rows(result))
    for warning in metadata["warnings"]:
        print(f"[{sequence_dir.name}] NOTE: {warning}")
    return result


def summary_row(result):
    result = primary_result(result)
    row = {"sequence": result["metadata"]["sequence"]}
    surface = result["surface"]
    row.update({key: value for key, value in surface.items() if key != "thresholds"})
    for threshold, values in surface.get("thresholds", {}).items():
        row.update({f"{key}@{threshold}": value for key, value in values.items()})
    return row


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", required=True, help="C3VD root containing sequence directories")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--params", help="Single sequence's params.npz; requires --sequence")
    source.add_argument("--results-root", help="Evaluate results_root/SEQUENCE/params.npz in batch")
    parser.add_argument("--sequence", help="Single sequence name")
    parser.add_argument("--sequences", nargs="+", help="Batch subset; otherwise discover params.npz")
    parser.add_argument("--output", help="Output directory; default RUN/geometry_eval or RESULTS/geometry_eval")
    parser.add_argument("--split", choices=["train", "all", "test"], default="train")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--frame-ids", help="Explicit ordered pose.txt row indices, one integer per line")
    parser.add_argument("--pose-layout", choices=["endogmap", "row-major"], default="endogmap")
    parser.add_argument("--unit-mm", type=float, default=1., help="mm per SLAM translation/depth/mesh unit")
    parser.add_argument("--alignment", choices=["first", "se3", "none"], default="first")
    parser.add_argument("--gt-source", choices=["auto", "mesh", "depth"], default="auto")
    parser.add_argument("--gt-mesh", help="Explicit reference OBJ (single-sequence only)")
    parser.add_argument("--mesh-unit-mm", type=float, default=1., help="mm per reference mesh unit")
    parser.add_argument("--mesh-scope", choices=["observed", "full"], default="observed")
    parser.add_argument("--pred-mesh", help="Optional predicted OBJ in the saved SLAM world (single-sequence only)")
    parser.add_argument("--depth-folder", default="depth")
    parser.add_argument("--depth-encoding", choices=["processed8", "raw16", "rectified16"], default="processed8",
                        help="raw16 applies repository C3VD undistortion; rectified16 is already undistorted")
    parser.add_argument("--thresholds-mm", type=float, nargs="+", default=[1., 2., 5.])
    parser.add_argument("--voxel-mm", type=float, default=0.25)
    parser.add_argument("--pixel-stride", type=int, default=2)
    parser.add_argument("--frame-step", type=int, default=1, help="Use every Nth saved camera for surface extraction")
    parser.add_argument("--max-points", type=int, default=300000)
    parser.add_argument("--max-depth-mm", type=float, default=100.)
    parser.add_argument("--normal-edge-relative", type=float, default=0.05)
    parser.add_argument("--silhouette-threshold", type=float, default=0.5)
    parser.add_argument("--save-clouds", action="store_true")
    parser.add_argument("--renderer-backend", choices=["auto", "3d", "2d"], default="auto",
                        help="auto: N x 2 scales use native 2D surfel rasterizer; N x 1/3 scales use 3D")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    # Legacy launchers pass these options. They no longer control any output.
    parser.add_argument("--drift-window", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--drift-step", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true",
                        help="Validate batch arguments and print selected sequences without evaluating")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    positive = [args.unit_mm, args.mesh_unit_mm, args.voxel_mm, args.pixel_stride, args.frame_step,
                args.max_points, args.max_depth_mm, args.normal_edge_relative,
                *args.thresholds_mm]
    if any(not np.isfinite(x) or x <= 0 for x in positive) or not 0 < args.silhouette_threshold <= 1:
        parser.error("Units, sample counts, thresholds, depths, and step sizes must be positive and finite")
    if args.params and not args.sequence:
        parser.error("--params requires --sequence")
    if args.results_root and (args.gt_mesh or args.pred_mesh or args.frame_ids):
        parser.error("Explicit meshes/frame-ids are single-sequence options")
    if args.params:
        jobs = [(args.sequence, Path(args.params))]
        output = Path(args.output) if args.output else Path(args.params).parent / "geometry_eval"
    else:
        root = Path(args.results_root)
        names = args.sequences or sorted(path.parent.name for path in root.glob("*/params.npz"))
        jobs = [(name, root / name / "params.npz") for name in names]
        output = Path(args.output) if args.output else root / "geometry_eval"
    if not jobs:
        parser.error("No params.npz found")
    if args.check_only:
        print(json.dumps({"check_only": True, "sequences": [name for name, _ in jobs],
                          "data_root": args.data_root, "results_root": args.results_root,
                          "output": str(output), "gt_source": args.gt_source,
                          "renderer_backend": args.renderer_backend,
                          "metrics": ["accuracy_mm", "completeness_mm", "chamfer_l1_mm",
                                      "normal_consistency_abs", "fscore", "coverage_pct"],
                          "thresholds_mm": args.thresholds_mm}, ensure_ascii=False, indent=2))
        return
    summaries, failures, results = [], [], []
    for name, params in jobs:
        try:
            directory = output if args.params else output / name
            result = evaluate_sequence(args, Path(args.data_root) / name, params, directory)
            results.append(result)
            summaries.append(summary_row(result))
            print(json.dumps(summaries[-1], ensure_ascii=False, allow_nan=False), flush=True)
        except Exception as exc:
            if args.params:
                raise
            failures.append({"sequence": name, "error": str(exc)})
            print(f"[{name}] FAILED: {exc}", file=sys.stderr, flush=True)
    output.mkdir(parents=True, exist_ok=True)
    write_geometry_summary(output / "geometry_summary.csv", summaries)
    if not args.params:
        # Unweighted per-sequence macro average. Missing/undefined values are not zero.
        macro = {}
        if summaries:
            for key in summaries[0]:
                values = [row[key] for row in summaries if isinstance(row.get(key), (int, float))]
                if values:
                    macro[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "n": len(values)}
        batch = explicit_batch_coverage({
            "successful_sequences": len(summaries), "requested_sequences": len(jobs),
            "failures": failures, "macro_per_sequence": macro,
            "sequence_protocols": {result["metadata"]["sequence"]: {
                key: result["metadata"].get(key, "unknown")
                for key in ("gt_source", "gt_scope", "coverage_measure")} for result in results}})
        (output / "batch_summary.json").write_text(
            json.dumps(batch, indent=2, allow_nan=False), encoding="utf-8")
        write_coverage_reports(output, batch, results)
    elif results:
        write_table(output / "coverage_per_sequence.csv", coverage_rows(results[0]))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
