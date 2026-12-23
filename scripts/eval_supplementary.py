"""C3VD independent GT reprojection, RPE, and image-detail evaluation (CPU by default)."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.geometry_metrics import load_c3vd_poses, select_frame_ids, unpack_trajectories
from utils.geometry_reporting import write_table
from utils.supplementary_metrics import (camera_pairs, relative_pose_errors, reprojection_errors,
                                         scalar_stats, image_detail_metrics, paired_bootstrap)
from scripts.eval_geometry import read_depth, natural_key

SEQUENCES = ["cecum_t1_b", "cecum_t2_b", "cecum_t3_a", "sigmoid_t1_a", "sigmoid_t2_a",
             "sigmoid_t3_a", "trans_t1_b", "trans_t2_c", "trans_t4_a", "trans_t4_b"]


def image_paths(folder):
    extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in extensions), key=natural_key)


def read_rgb(path, height, width, raw=False, resize=False):
    import cv2
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None or im.dtype != np.uint8:
        raise ValueError(f"Cannot read 8-bit RGB image: {path}")
    if raw:
        sx, sy = im.shape[1] / 1350., im.shape[0] / 1080.
        k = np.array([[802.319 * sx, 0, 668.286 * sx], [0, 801.885 * sy, 547.733 * sy], [0, 0, 1]])
        im = cv2.undistort(im, k, np.array([-0.42234, 0.10654, 0., 0.]))
    if im.shape[:2] != (height, width):
        if not resize:
            raise ValueError(f"Rendered RGB {path}: shape {im.shape[:2]} != saved {(height, width)}; no silent resizing")
        im = cv2.resize(im, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.


def resolve_render_map(run, frame_ids, args):
    """Never infer image correspondence by zipping arbitrary folder contents."""
    if args.rgb_frame_map:
        import csv
        manifest = Path(args.rgb_frame_map.format(sequence=run.name))
        result = {}
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                fid, path = int(row["frame_id"]), Path(row["path"])
                if fid in result:
                    raise ValueError(f"Duplicate frame_id {fid} in {manifest}")
                result[fid] = path if path.is_absolute() else run / path
    else:
        folder = run / args.render_subdir if args.render_subdir else (
            run / "eval/color" if (run / "eval/color").is_dir() else run / "color")
        paths = image_paths(folder)
        result = {}
        if args.render_layout == "test-order":
            if args.rgb_split != "test" or len(paths) != len(frame_ids):
                raise ValueError("test-order requires --rgb-split test and EXACTLY one rendered image per selected test frame")
            result = dict(zip(map(int, frame_ids), paths))
        else:
            for path in paths:
                digits = re.findall(r"\d+", path.stem)
                if not digits:
                    raise ValueError(f"No frame index in {path}; supply --rgb-frame-map")
                fid = int(digits[-1]) + args.render_id_offset
                if fid in result:
                    raise ValueError(f"Duplicate rendered frame ID {fid}; supply --rgb-frame-map")
                result[fid] = path
    missing = [int(fid) for fid in frame_ids if int(fid) not in result or not result[int(fid)].is_file()]
    if missing:
        raise ValueError(f"Missing rendered ORIGINAL frame IDs {missing[:12]}. For explicitly renumbered test images use --render-layout test-order or a frame manifest")
    return result


class DistsEvaluator:
    def __init__(self, device):
        try:
            import torch
            from DISTS_pytorch import DISTS
        except ImportError as exc:
            raise RuntimeError("--dists requires torch, torchvision and dists-pytorch; install in the original model environment") from exc
        self.torch = torch
        self.device = device
        self.model = DISTS().to(device).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def __call__(self, gt, pred):
        torch = self.torch
        tensors = [torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).unsqueeze(0).to(self.device)
                   for im in (gt, pred)]
        with torch.no_grad():
            value = float(self.model(*tensors).item())
        if not np.isfinite(value):
            raise ValueError("DISTS returned a nonfinite value")
        return value


def protocol(args):
    keys = ("metrics", "motion_split", "rgb_split", "start", "end", "stride", "pose_layout", "unit_mm",
            "gaps", "pair_mode", "pair_step", "depth_folder", "depth_encoding", "pixel_stride",
            "max_depth_mm", "visibility_abs_mm", "visibility_rel", "reprojection_thresholds_px",
            "rgb_geometry", "detail_fraction", "black_threshold", "rgb_step", "dists")
    return {key: getattr(args, key) for key in keys}


def evaluate(args, name, dists=None):
    run, data = Path(args.results_root) / name, Path(args.data_root) / name
    # Load only cameras/calibration; large Gaussian arrays are not read into memory.
    keys = ("cam_trans", "cam_unnorm_rots", "gt_w2c_all_frames", "org_height", "org_width", "intrinsics")
    with np.load(run / "params.npz", allow_pickle=False) as archive:
        params = {key: archive[key] for key in keys if key in archive.files}
    raw = load_c3vd_poses(data / "pose.txt", args.pose_layout)
    h, w = int(np.asarray(params["org_height"]).item()), int(np.asarray(params["org_width"]).item())
    k = np.asarray(params["intrinsics"], dtype=float)[:3, :3]
    if h < 3 or w < 3 or k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError("Invalid saved image size / pinhole intrinsics")
    metrics, pairs_rows, rgb_rows, warnings = {}, [], [], []
    metadata = {"sequence": name, "run": str(run), "data": str(data), "height": h, "width": w,
                "intrinsics": k.tolist(), "warnings": warnings}
    if "motion" in args.metrics:
        ids = select_frame_ids(len(raw), args.motion_split, args.start, args.end, args.stride)
        ids, gt, est = unpack_trajectories(params, raw, ids, args.unit_mm)
        metadata["motion_frame_ids"] = ids.tolist()
        metadata["gt_pose_validation"] = "saved GT verified" if "gt_w2c_all_frames" in params else "saved GT absent; frame selection supplied by CLI"
        if "gt_w2c_all_frames" not in params:
            warnings.append("Saved GT absent: verify --motion-split/start/end/stride against training configuration")
        paths = sorted((data / args.depth_folder).glob("*.tif*"), key=natural_key)
        if len(paths) != len(raw):
            raise ValueError("GT depth count != pose count; missing files must not shift frame IDs")
        @lru_cache(maxsize=16)
        def depth(fid):
            return read_depth(paths[fid], h, w, args.depth_encoding)
        if args.depth_encoding == "processed8":
            warnings.append("GT depth is quantized at 100/255 mm; reprojection visibility uses configured absolute+relative tolerance")
        for gap in args.gaps:
            pairs = camera_pairs(ids, gap, args.pair_mode)[::args.pair_step]
            trans, rot = relative_pose_errors(gt, est, pairs)
            tag = f"gap{gap}_{args.pair_mode}"
            for label, values in (("rpe_translation", trans), ("rpe_rotation", rot)):
                unit = "mm" if label.endswith("translation") else "deg"
                stats = scalar_stats(values)
                metrics[f"{label}_rmse_{unit}@{tag}"] = stats["rmse"]
                metrics[f"{label}_p95_{unit}@{tag}"] = stats["p95"]
            errors_all, fails_all = [], []
            for p, (i, j) in enumerate(pairs):
                error, failed = reprojection_errors(depth(int(ids[i])), depth(int(ids[j])), k,
                    np.linalg.inv(gt[j]) @ gt[i], np.linalg.inv(est[j]) @ est[i],
                    args.pixel_stride, args.max_depth_mm, args.visibility_abs_mm, args.visibility_rel)
                row = {"gap": gap, "pair_mode": args.pair_mode, "frame_i": int(ids[i]), "frame_j": int(ids[j]),
                       "rpe_translation_mm": float(trans[p]), "rpe_rotation_deg": float(rot[p]),
                       "gt_visible_points": len(error), "prediction_failures": int(failed.sum())}
                if len(error):
                    errors_all.append(error)
                    fails_all.append(failed)
                    stats = scalar_stats(error)
                    row.update(reprojection_mean_px=stats["mean"], reprojection_p95_px=stats["p95"])
                    for threshold in args.reprojection_thresholds_px:
                        row[f"reprojection_success_pct@{threshold:g}px"] = float(100 * np.mean((error <= threshold) & ~failed))
                pairs_rows.append(row)
                if (p + 1) % 50 == 0 or p + 1 == len(pairs):
                    print(f"[{name}] motion {tag}: {p + 1}/{len(pairs)} pairs", flush=True)
            if not errors_all:
                raise ValueError(f"No GT-visible reprojection points for {tag}; inspect GT depths, calibration and units")
            errors, failures = np.concatenate(errors_all), np.concatenate(fails_all)
            stats = scalar_stats(errors)
            metrics[f"reprojection_mean_px@{tag}"] = stats["mean"]
            metrics[f"reprojection_p95_px@{tag}"] = stats["p95"]
            for threshold in args.reprojection_thresholds_px:
                metrics[f"reprojection_success_pct_{threshold:g}px@{tag}"] = float(100 * np.mean((errors <= threshold) & ~failures))
            metadata.setdefault("motion_support", {})[tag] = {
                "pairs": len(pairs), "pairs_with_gt_support": len(errors_all), "gt_visible_points": len(errors),
                "prediction_failures": int(failures.sum()), "aggregation": "RPE: pair-weighted; reprojection: GT-point-weighted"}
    if "appearance" in args.metrics:
        all_rgb_ids = select_frame_ids(len(raw), args.rgb_split, args.start, args.end, args.stride)
        rgb_ids = all_rgb_ids[::args.rgb_step]
        if not len(rgb_ids):
            raise ValueError("No RGB frames selected")
        gt_paths = image_paths(data / "color")
        if len(gt_paths) != len(raw):
            raise ValueError("GT RGB count != pose count; refusing positional frame shifts")
        renders = resolve_render_map(run, all_rgb_ids if args.render_layout == "test-order" else rgb_ids, args)
        metadata["rgb_frame_ids"] = rgb_ids.tolist()
        metadata["rgb_protocol"] = "exported RGB at saved evaluation cameras; all methods must use the same camera protocol"
        for progress, fid in enumerate(rgb_ids, 1):
            gt_rgb = read_rgb(gt_paths[fid], h, w, raw=args.rgb_geometry == "raw", resize=True)
            pred_rgb = read_rgb(renders[int(fid)], h, w)
            values, support = image_detail_metrics(gt_rgb, pred_rgb, args.detail_fraction, args.black_threshold / 255.)
            values["gradient_mae_255"] = 255 * values.pop("gradient_mae")
            detail = values.pop("gradient_detail_mae")
            values["gradient_detail_mae_255"] = None if detail is None else 255 * detail
            if dists is not None:
                values["dists"] = dists(gt_rgb, pred_rgb)
            rgb_rows.append({"frame_id": int(fid), **values, **support, "render_path": str(renders[int(fid)])})
            if progress % 20 == 0 or progress == len(rgb_ids):
                print(f"[{name}] RGB: {progress}/{len(rgb_ids)} frames", flush=True)
        metadata["appearance_support"] = {}
        for key in values:
            selected = [row[key] for row in rgb_rows if row[key] is not None]
            metrics[key] = float(np.mean(selected)) if selected else None
            metadata["appearance_support"][key] = len(selected)
        if metadata["appearance_support"]["psnr_detail_db"] != len(rgb_ids):
            warnings.append("Some GT RGB frames have no nonzero-gradient detail pixels; detail metrics report their own support")
    return {"metadata": metadata, "metrics": metrics}, pairs_rows, rgb_rows


def write_summary(path, rows):
    if not rows:
        write_table(path, [])
        return {}
    fields = list(dict.fromkeys(key for row in rows for key in row if key != "sequence"))
    footer, macro = {"sequence": "mean ± std"}, {}
    for key in fields:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            macro[key] = {"mean": float(np.mean(values)), "std": float(np.std(values)), "n": len(values)}
            footer[key] = f"{np.mean(values):.2f} ± {np.std(values):.2f}"
    # Human-readable table: two decimals; JSON retains unrounded numeric values.
    display = [{key: (f"{value:.2f}" if isinstance(value, (int, float)) else value) for key, value in row.items()} for row in rows]
    write_table(path, [*display, footer])
    return macro


def compare_results(batch, baseline_path, output, args):
    path = Path(baseline_path)
    if path.is_dir():
        path /= "batch_summary.json"
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if baseline.get("protocol") != batch["protocol"] or baseline.get("data_root") != batch["data_root"]:
        raise ValueError("Baseline uses a different evaluation protocol or GT root; rerun with the same options")
    before = {item["metadata"]["sequence"]: item for item in baseline["results"]}
    after = {item["metadata"]["sequence"]: item for item in batch["results"]}
    common = sorted(before.keys() & after.keys())
    if not common:
        raise ValueError("No common successful sequences for comparison")
    for name in common:
        for key in ("height", "width", "intrinsics", "motion_frame_ids", "rgb_frame_ids"):
            if before[name]["metadata"].get(key) != after[name]["metadata"].get(key):
                raise ValueError(f"{name}: baseline {key} differs; paired comparison requires identical GT support protocol")
    rows = []
    keys = list(batch["macro_per_sequence"])
    for key in keys:
        names = [name for name in common if before[name]["metrics"].get(key) is not None and after[name]["metrics"].get(key) is not None]
        if not names:
            continue
        current = [after[name]["metrics"][key] for name in names]
        old = [before[name]["metrics"][key] for name in names]
        stats = paired_bootstrap(current, old, args.bootstrap_samples, args.seed)
        higher = key.startswith("psnr_") or key.startswith("reprojection_success_pct")
        rows.append({"metric": key, "better": "higher" if higher else "lower", **stats,
                     "improved_sequences": int(np.sum(np.asarray(current) > old) if higher else np.sum(np.asarray(current) < old)),
                     "sequences": " ".join(names)})
    result = {"delta_definition": "current - baseline", "resampling_unit": "sequence", "samples": args.bootstrap_samples,
              "baseline": str(path), "common_sequences": common, "metrics": rows}
    (output / "paired_comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_table(output / "paired_comparison.csv", rows)


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--results-root", required=True)
    p.add_argument("--sequences", nargs="+", default=SEQUENCES)
    p.add_argument("--output", help="Default RESULTS_ROOT/supplementary_eval")
    p.add_argument("--metrics", nargs="+", choices=["motion", "appearance"], default=["motion", "appearance"])
    p.add_argument("--motion-split", choices=["train", "all", "test"], default="train")
    p.add_argument("--rgb-split", choices=["train", "all", "test"], default="test")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=-1)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--pose-layout", choices=["endogmap", "row-major"], default="endogmap")
    p.add_argument("--unit-mm", type=float, default=1.)
    p.add_argument("--gaps", type=int, nargs="+", default=[1, 5, 10])
    p.add_argument("--pair-mode", choices=["original", "retained"], default="original")
    p.add_argument("--pair-step", type=int, default=1)
    p.add_argument("--pixel-stride", type=int, default=16)
    p.add_argument("--depth-folder", default="depth")
    p.add_argument("--depth-encoding", choices=["processed8", "raw16", "rectified16"], default="processed8")
    p.add_argument("--max-depth-mm", type=float, default=100.)
    p.add_argument("--visibility-abs-mm", type=float, default=0.75)
    p.add_argument("--visibility-rel", type=float, default=0.02)
    p.add_argument("--reprojection-thresholds-px", type=float, nargs="+", default=[2.])
    p.add_argument("--render-subdir", help="Relative to each sequence run; default eval/color then color")
    p.add_argument("--render-layout", choices=["original", "test-order"], default="original")
    p.add_argument("--render-id-offset", type=int, default=0)
    p.add_argument("--rgb-frame-map", help="CSV frame_id,path; supports {sequence} in manifest filename; relative paths are relative to sequence run")
    p.add_argument("--rgb-geometry", choices=["rectified", "raw"], default="rectified")
    p.add_argument("--rgb-step", type=int, default=1)
    p.add_argument("--detail-fraction", type=float, default=0.2)
    p.add_argument("--black-threshold", type=float, default=0., help="GT RGB max-channel threshold in [0,255); independent of prediction")
    p.add_argument("--dists", action="store_true", help="Optional full-image DISTS; requires torch, torchvision, dists-pytorch and weights")
    p.add_argument("--device", default="cpu", help="DISTS device only; core metrics always use CPU")
    p.add_argument("--baseline-eval", help="Baseline supplementary_eval directory or batch_summary.json; paired sequence bootstrap")
    p.add_argument("--bootstrap-samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check-only", action="store_true")
    return p


def main():
    parser = make_parser()
    args = parser.parse_args()
    positive = [args.unit_mm, args.stride, args.pair_step, args.pixel_stride, args.max_depth_mm,
                args.rgb_step, args.bootstrap_samples, *args.gaps, *args.reprojection_thresholds_px]
    if any(not np.isfinite(x) or x <= 0 for x in positive):
        parser.error("Units, gaps, thresholds and sampling steps must be positive and finite")
    if not 0 < args.detail_fraction <= 1 or not 0 <= args.black_threshold < 255 or args.start < 0 or (args.end != -1 and args.end <= args.start):
        parser.error("Invalid detail fraction, black threshold, start or end")
    if any(not np.isfinite(x) or x < 0 for x in (args.visibility_abs_mm, args.visibility_rel)):
        parser.error("Visibility tolerances must be nonnegative and finite")
    if len(set(args.sequences)) != len(args.sequences) or len(set(args.gaps)) != len(args.gaps) or len(set(args.metrics)) != len(args.metrics):
        parser.error("Duplicate sequences, gaps or metric groups")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.dists and "appearance" not in args.metrics:
        parser.error("--dists requires appearance metrics")
    output = Path(args.output) if args.output else Path(args.results_root) / "supplementary_eval"
    if args.check_only:
        print(json.dumps({"data_root": args.data_root, "results_root": args.results_root, "output": str(output),
                          "sequences": args.sequences, "protocol": protocol(args)}, indent=2))
        return 0
    dists = DistsEvaluator(args.device) if args.dists else None
    output.mkdir(parents=True, exist_ok=True)
    results, failures, rows = [], [], []
    for name in args.sequences:
        try:
            result, pairs, rgb = evaluate(args, name, dists)
            directory = output / name
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            if pairs:
                write_table(directory / "motion_pairs.csv", pairs)
            if rgb:
                write_table(directory / "appearance_frames.csv", rgb)
            rows.append({"sequence": name, **result["metrics"]})
            results.append(result)
            for warning in result["metadata"]["warnings"]:
                print(f"[{name}] NOTE: {warning}", flush=True)
            print(f"[{name}] OK", flush=True)
        except Exception as exc:
            failures.append({"sequence": name, "error": str(exc)})
            print(f"[{name}] FAILED: {exc}", file=sys.stderr, flush=True)
    macro = write_summary(output / "supplementary_summary.csv", rows)
    batch = {"data_root": args.data_root, "protocol": protocol(args), "requested_sequences": args.sequences,
             "successful_sequences": [item["metadata"]["sequence"] for item in results],
             "failures": failures, "macro_per_sequence": macro, "results": results,
             "aggregation": "equal-weight sequence means; population std ddof=0; rounded CSV, unrounded JSON"}
    (output / "batch_summary.json").write_text(json.dumps(batch, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if args.baseline_eval:
        try:
            compare_results(batch, args.baseline_eval, output, args)
        except Exception as exc:
            print(f"Paired comparison FAILED: {exc}", file=sys.stderr)
            return 1
    print(f"Saved {len(results)}/{len(args.sequences)} sequences to {output}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
