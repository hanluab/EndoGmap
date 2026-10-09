#!/usr/bin/env python3
"""Merge one result CSV from each sequence directory into a single table."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path


DEFAULT_RESULT_NAMES = ("result.csv", "results.csv")


def natural_sort_key(path: Path) -> list[object]:
    """Sort names such as seq_2 before seq_10."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", path.name)]


def find_result_file(sequence_dir: Path, names: tuple[str, ...]) -> tuple[Path | None, list[Path]]:
    name_priority = {name.casefold(): index for index, name in enumerate(names)}
    matches = [
        path
        for path in sequence_dir.rglob("*.csv")
        if path.name.casefold() in name_priority
    ]
    matches.sort(
        key=lambda path: (
            len(path.relative_to(sequence_dir).parts),
            name_priority[path.name.casefold()],
            str(path).casefold(),
        )
    )
    return (matches[0] if matches else None), matches


def read_first_row(csv_path: Path) -> tuple[list[str], dict[str, str], bool]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return [], {}, False

        fieldnames = [name.strip() if name else "" for name in reader.fieldnames]
        first_row = next(reader, None)
        has_more_rows = next(reader, None) is not None

    if first_row is None:
        return fieldnames, {}, False

    row = {
        (key.strip() if key else ""): (value if value is not None else "")
        for key, value in first_row.items()
        if key
    }
    return fieldnames, row, has_more_rows


def parse_number(value: str) -> Decimal | None:
    try:
        number = Decimal(value.strip())
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def format_decimal(number: Decimal) -> str:
    return str(number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def make_summary_row(
    rows: list[dict[str, str]], columns: list[str], sequence_name: str
) -> dict[str, str]:
    summary_row = {"Sequence": sequence_name}
    for column in columns[1:]:
        values = [
            number
            for row in rows
            if (number := parse_number(row.get(column, ""))) is not None
        ]
        if values:
            mean = sum(values, Decimal(0)) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / len(values)
            standard_deviation = variance.sqrt()
            summary_row[column] = (
                f"{format_decimal(mean)} ± {format_decimal(standard_deviation)}"
            )
    return summary_row


def merge_results(root: Path, output: Path, result_names: tuple[str, ...]) -> tuple[int, int]:
    sequence_dirs = sorted(
        (
            path
            for path in root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        ),
        key=natural_sort_key,
    )

    rows: list[dict[str, str]] = []
    columns = ["Sequence"]
    found_count = 0

    for sequence_dir in sequence_dirs:
        result_file, matches = find_result_file(sequence_dir, result_names)
        row: dict[str, str] = {"Sequence": sequence_dir.name}

        if result_file is None:
            print(f"[missing] {sequence_dir.name}: no result CSV found", file=sys.stderr)
        else:
            found_count += 1
            if len(matches) > 1:
                selected = result_file.relative_to(sequence_dir)
                print(
                    f"[warning] {sequence_dir.name}: found {len(matches)} files; using {selected}",
                    file=sys.stderr,
                )

            fieldnames, source_row, has_more_rows = read_first_row(result_file)
            if has_more_rows:
                print(
                    f"[warning] {result_file}: contains multiple rows; using the first row",
                    file=sys.stderr,
                )

            # The directory name is the authoritative sequence identifier.
            for field in fieldnames:
                if field and field.casefold() != "sequence" and field not in columns:
                    columns.append(field)
            for field, value in source_row.items():
                if field.casefold() != "sequence":
                    row[field] = value

        rows.append(row)

    rows.append(make_summary_row(rows, columns, root.name))

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    return len(sequence_dirs), found_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge result.csv/results.csv found below each immediate child directory. "
            "Directories without a result file are retained with only Sequence populated. "
            "The final row is named after the root directory and contains two-decimal "
            "mean ± standard-deviation values."
        )
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=Path.cwd(),
        help="directory containing sequence folders (default: current directory)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output CSV path (default: ROOT/merged_results.csv)",
    )
    parser.add_argument(
        "--result-name",
        action="append",
        dest="result_names",
        help="accepted filename; may be repeated (default: result.csv and results.csv)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"error: root directory does not exist: {root}", file=sys.stderr)
        return 2

    output = (args.output or root / "merged_results.csv").expanduser().resolve()
    result_names = tuple(args.result_names or DEFAULT_RESULT_NAMES)
    total, found = merge_results(root, output, result_names)
    print(f"Done: {total} sequences, {found} result files -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
