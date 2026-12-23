"""Primary geometry metrics and explicit surface coverage reports."""
import copy
import csv
import math
from pathlib import Path
import re
import statistics

PRIMARY_SURFACE_METRICS = ('accuracy_mm', 'completeness_mm', 'chamfer_l1_mm', 'normal_consistency_abs')
COVERAGE_DEFINITION = '100 * fraction of GT surface samples within threshold_mm of prediction'


def is_primary_metric(key):
    return key in PRIMARY_SURFACE_METRICS or bool(re.fullmatch(r'(fscore|coverage_pct)@[0-9.eE+-]+mm', key))


def _threshold_value(label):
    return float(label.removesuffix('mm'))


def add_coverage_fields(result):
    """Convert legacy recall to percentage, preserving already converted results."""
    result = copy.deepcopy(result)
    for label, metrics in result.get('surface', {}).get('thresholds', {}).items():
        recall = metrics.get('completeness_ratio_recall')
        if recall is not None:
            if not math.isfinite(recall) or not 0 <= recall <= 1:
                raise ValueError(f'{label}: recall must be a finite fraction in [0,1]')
            metrics['coverage_pct'] = 100.0 * recall
    metadata = result.setdefault('metadata', {})
    metadata['coverage_definition'] = COVERAGE_DEFINITION
    source = metadata.get('gt_source')
    metadata['coverage_measure'] = (
        'area_fraction_estimated_by_uniform_mesh_area_sampling' if source == 'reference_mesh' else
        'fraction_of_voxel_fused_gt_points' if source == 'fused_gt_depth' else
        'gt_sample_fraction; GT source/scope not available in this result')
    return result


def primary_result(result):
    """One allowlist shared by fresh evaluation and legacy result conversion."""
    result = add_coverage_fields(result)
    metadata = result['metadata']
    keep_metadata = ('sequence', 'params', 'sequence_dir', 'gt_source', 'gt_scope', 'gt_mesh',
                     'pred_source', 'rasterizer_backend', 'pred_surface_definition', 'distance_unit', 'alignment_pred_to_gt', 'scale_alignment',
                     'coverage_measure', 'coverage_definition', 'warnings')
    out = {'metadata': {key: metadata[key] for key in keep_metadata if key in metadata}}
    surface = result.get('surface', {})
    metrics = {key: surface[key] for key in PRIMARY_SURFACE_METRICS if key in surface}
    thresholds = {}
    for label in sorted(surface.get('thresholds', {}), key=_threshold_value):
        values = surface['thresholds'][label]
        selected = {key: values[key] for key in ('fscore', 'coverage_pct') if key in values}
        if selected:
            thresholds[label] = selected
    if thresholds:
        metrics['thresholds'] = thresholds
    out['surface'] = metrics
    return out


def coverage_rows(result):
    result = primary_result(result)
    return [{'sequence': result['metadata'].get('sequence', 'unknown'),
             'threshold_mm': _threshold_value(label), 'coverage_pct': values['coverage_pct']}
            for label, values in result['surface'].get('thresholds', {}).items() if 'coverage_pct' in values]


def explicit_batch_coverage(batch):
    batch = copy.deepcopy(batch)
    macro = batch.get('macro_per_sequence', {})
    for key, values in list(macro.items()):
        if key.startswith('completeness_ratio_recall@'):
            label = key.split('@', 1)[1]
            macro[f'coverage_pct@{label}'] = {
                'mean': 100.0 * values['mean'], 'std': 100.0 * values['std'], 'n': values['n']}
    keep = ('successful_sequences', 'requested_sequences', 'failures', 'sequence_protocols')
    out = {key: batch[key] for key in keep if key in batch}
    out['macro_per_sequence'] = {key: value for key, value in macro.items() if is_primary_metric(key)}
    return out


def batch_coverage_rows(batch):
    macro = explicit_batch_coverage(batch)['macro_per_sequence']
    keys = sorted((key for key in macro if key.startswith('coverage_pct@')),
                  key=lambda key: _threshold_value(key.split('@', 1)[1]))
    return [{'threshold_mm': _threshold_value(key.split('@', 1)[1]),
             'coverage_mean_pct': macro[key]['mean'],
             'coverage_std_percentage_points': macro[key]['std'],
             'n_sequences': macro[key]['n']} for key in keys]


def write_table(path, rows):
    path = Path(path)
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


SUMMARY_ROW_LABEL = 'mean ± std'


def _is_summary_row(row):
    label = str(row.get('sequence', '')).lower().replace(' ', '')
    return label in ('mean±std', 'mean+/-std')


def write_geometry_summary(path, rows):
    """Append one footer; population std matches batch_summary.json (ddof=0)."""
    rows = [dict(row) for row in rows if not _is_summary_row(row)]
    if not rows:
        write_table(path, [])
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    footer = {key: '' for key in fields}
    footer['sequence'] = SUMMARY_ROW_LABEL
    for key in fields:
        if not is_primary_metric(key):
            continue
        values = []
        for row in rows:
            try:
                value = float(row.get(key))
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                values.append(value)
        if values:
            footer[key] = f'{statistics.mean(values):.2f} ± {statistics.pstdev(values):.2f}'
    write_table(path, [*rows, footer])


def write_coverage_reports(output_dir, batch, results=()):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = batch_coverage_rows(batch)
    write_table(output_dir / 'coverage_summary.csv', rows)
    sequence_rows = [row for result in results for row in coverage_rows(result)]
    if sequence_rows:
        write_table(output_dir / 'coverage_per_sequence.csv', sequence_rows)
    text = ['# Surface coverage', '',
            '| Threshold (mm) | Coverage mean (%) | Std (percentage points) | Sequences |',
            '| --- | --- | --- | --- |']
    for row in rows:
        text.append(f"| {row['threshold_mm']:g} | {row['coverage_mean_pct']:.2f} | "
                    f"{row['coverage_std_percentage_points']:.2f} | {row['n_sequences']} |")
    text += ['', 'Coverage uses the selected GT domain. Mean/std are computed across sequences.']
    (output_dir / 'coverage_report.md').write_text('\n'.join(text) + '\n', encoding='utf-8')


def read_summary_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        rows = []
        for source in csv.DictReader(stream):
            if _is_summary_row(source):
                continue
            row = {key: value for key, value in source.items() if key == 'sequence' or is_primary_metric(key)}
            for key, value in source.items():
                if re.fullmatch(r'completeness_ratio_recall@.+mm', key) and value:
                    row[f"coverage_pct@{key.split('@', 1)[1]}"] = float(value) * 100.0
            rows.append(row)
    return rows
