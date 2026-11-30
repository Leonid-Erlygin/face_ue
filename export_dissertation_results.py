#!/usr/bin/env python3
"""
Export dissertation tables and provenance from EviRisk experiment ZIPs.

Python 3.9+; standard library only.

Example:
    python export_dissertation_results.py \
        evirisk_v14_full.zip evirisk_v14_1_ijb_check.zip \
        --out dissertation_export

Outputs:
    SEND_TO_CHATGPT.txt
    export_summary.json
    <one directory per input archive>/
        review.json
        archive_inventory.csv
        protocol_evidence.csv
        metadata_summary.json
        derived/
            test_metrics_long.csv
            audit_metrics_long.csv
            wide_<metric>.csv
            prr_comparisons.csv
            prr_comparison_counts.csv
            duplicate_test_rows.csv
        original_reports/...
    A ZIP backup alongside the output directory.

This is an exporter with consistency checks, not a scientific certification.
It does not recompute metrics from sample-level arrays or create confidence
intervals. Existing statistical reports are copied without alteration.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shutil
import stat
import sys
import zipfile

from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath


IDENTIFIERS = (
    "domain", "dataset", "synthetic", "seed", "beta", "target_fpir"
)

METRICS = (
    "prr_f1",
    "error_auroc",
    "error_auprc",
    "aurc",
    "excess_aurc",
    "error_brier",
    "error_nll",
    "predicted_risk",
    "calibration_gap",
    "f1",
    "fpir",
    "fnir",
)

TEXT_EXTENSIONS = {
    ".csv", ".tsv", ".json", ".jsonl",
    ".yaml", ".yml", ".toml", ".ini",
    ".md", ".txt", ".tex", ".log", ".py",
}

ROOT_REPORTS = {
    "manifest.json", "coverage.json", "protocol.json",
    "method_registry.json", "numerical_preflight.json",
    "plan.json", "plan_contract.json",
}

EXPECTED_PROTOCOL = "evirisk-split-fpir-msp-calibration-v14.1"
MIB = 1024 * 1024


def note(notes, message):
    """Keep distinct warnings, in their first-occurrence order."""
    if message not in notes:
        notes.append(message)


def normalized_header(value):
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def number(value):
    """Return a finite float or None. Missing values are not replaced by zero."""
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def precise(value):
    return "" if value is None else format(value, ".17g")


def normalized_identifier(column, value):
    value = str(value or "").strip()
    if column == "synthetic":
        return value.lower()
    if column in {"seed", "beta", "target_fpir"} and value:
        try:
            decimal = Decimal(value)
            if decimal.is_finite():
                return format(decimal.normalize(), "f")
        except InvalidOperation:
            pass
    return value


def case_key(row):
    return tuple(
        normalized_identifier(column, row.get(column, ""))
        for column in IDENTIFIERS
    )


def case_dict(key):
    return dict(zip(IDENTIFIERS, key))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(path, rows, preferred=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = list(dict.fromkeys(
        list(preferred) + [key for row in rows for key in row]
    ))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    """Read the saved table, retaining cell contents as strings."""
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        return []

    try:
        delimiter = csv.Sniffer().sniff(
            text[:65536], delimiters=",;\t"
        ).delimiter
    except csv.Error:
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","

    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    if reader.fieldnames is None:
        raise ValueError("No CSV header")

    headers = [normalized_header(field) for field in reader.fieldnames]
    if len(headers) != len(set(headers)):
        raise ValueError("Ambiguous or duplicate normalized column names")

    records = []
    for record_number, row in enumerate(reader, start=1):
        if None in row:
            raise ValueError(
                "More values than header fields in record "
                + str(record_number)
            )
        if all(value is None or not value.strip() for value in row.values()):
            continue
        result = {
            normalized_header(key): "" if value is None else value.strip()
            for key, value in row.items()
        }
        records.append(result)
    return records


def safe_member_name(info):
    """No extractall(), absolute paths, traversal, or symbolic links."""
    raw = info.filename.replace("\\", "/")
    path = PurePosixPath(raw)
    mode = info.external_attr >> 16

    if (
        path.is_absolute()
        or ".." in path.parts
        or any(":" in part for part in path.parts)
        or "\x00" in raw
        or stat.S_ISLNK(mode)
    ):
        return None
    return path.as_posix()


def is_source_path(name):
    return any(
        part.lower() in {"source", "tests", ".git", "__pycache__"}
        for part in PurePosixPath(name).parts
    )


def priority(info):
    """Capture top-level metadata and aggregate tables before large logs."""
    path = PurePosixPath(info.filename.replace("\\", "/"))
    parts = [part.lower() for part in path.parts]
    if path.name.lower() in ROOT_REPORTS and not is_source_path(str(path)):
        return (0, len(parts), str(path))
    if "tables" in parts and path.suffix.lower() in {".csv", ".tsv", ".tex"}:
        return (1, len(parts), str(path))
    if path.suffix.lower() == ".json":
        return (2, len(parts), str(path))
    if path.suffix.lower() in {".csv", ".tsv"}:
        return (3, len(parts), str(path))
    return (4, len(parts), str(path))


def locate_report(copied, basename, notes):
    """
    Prefer a unique shallowest report.
    Nested reports remain copied; ambiguous candidates are not merged.
    """
    candidates = [
        name for name in copied
        if PurePosixPath(name).name.lower() == basename.lower()
        and not is_source_path(name)
    ]
    if not candidates:
        return None
    depth = min(len(PurePosixPath(name).parts) for name in candidates)
    candidates = [
        name for name in candidates
        if len(PurePosixPath(name).parts) == depth
    ]
    if len(candidates) != 1:
        note(notes, "Ambiguous report: " + basename + " -> " + repr(candidates))
        return None
    return candidates[0]


def compact_metadata(obj):
    """
    Keep scalar metadata and small parameter vectors.
    Long arrays of primitive values, such as sample indices, are represented
    by their length in the text summary. Their complete original JSON is copied.
    Lists of structured result records are retained.
    """
    if isinstance(obj, dict):
        return {str(key): compact_metadata(value) for key, value in obj.items()}
    if isinstance(obj, list):
        if len(obj) > 32 and all(
            not isinstance(value, (dict, list)) for value in obj
        ):
            return {
                "_export_note": "Long scalar array omitted from summary only",
                "_length": len(obj),
                "_full_values": "See copied original JSON",
            }
        return [compact_metadata(value) for value in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return {"_nonfinite_source_value": repr(obj)}
    return obj


def protocol_fields(obj, prefix="$"):
    if isinstance(obj, dict):
        for key, value in obj.items():
            location = prefix + "." + str(key)
            if (
                normalized_header(key) in {"protocol", "protocol_version"}
                and isinstance(value, str)
                and value.startswith("evirisk-")
            ):
                yield location, value
            if isinstance(value, (dict, list)):
                yield from protocol_fields(value, location)
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            if isinstance(value, (dict, list)):
                yield from protocol_fields(value, prefix + "[" + str(index) + "]")


def derive_tables(main_path, target, primary, notes):
    rows = read_csv(main_path)
    required = {"dataset", "target_fpir", "method", "split", "prr_f1"}
    columns = set().union(*(row.keys() for row in rows)) if rows else set()
    if not required.issubset(columns):
        raise ValueError("Missing main-table columns: " + repr(sorted(required - columns)))

    test = [row for row in rows if row["split"].lower() == "test"]
    audit = [row for row in rows if row["split"].lower() == "audit"]
    preferred = IDENTIFIERS + ("method", "split") + METRICS

    write_csv(target / "test_metrics_long.csv", test, preferred)
    write_csv(target / "audit_metrics_long.csv", audit, preferred)

    if not test:
        note(notes, "The main table contains no explicitly labelled test rows.")
        return {}, set()

    counts = Counter((case_key(row), row["method"]) for row in test)
    duplicates = [
        row for row in test if counts[(case_key(row), row["method"])] > 1
    ]
    if duplicates:
        note(
            notes,
            "Duplicate case/method rows found. They are preserved but excluded "
            "from derived comparisons; no averaging or best-row selection.",
        )
    write_csv(target / "duplicate_test_rows.csv", duplicates, preferred)

    grouped = defaultdict(dict)
    for row in test:
        key = case_key(row)
        if counts[(key, row["method"])] == 1:
            grouped[key][row["method"]] = row
        if number(row.get("prr_f1")) is None:
            note(notes, "Some test PRR values are missing or non-finite; see original table.")

    methods = sorted({row["method"] for row in test})
    for metric in METRICS:
        if metric not in columns:
            continue
        wide = []
        for key, method_rows in sorted(grouped.items()):
            record = case_dict(key)
            for method in methods:
                record[method] = method_rows.get(method, {}).get(metric, "")
            wide.append(record)
        write_csv(target / ("wide_" + metric + ".csv"), wide, IDENTIFIERS + tuple(methods))

    comparisons = []
    for key, method_rows in sorted(grouped.items()):
        selected = method_rows.get(primary)
        if selected is None:
            continue
        primary_value = number(selected.get("prr_f1"))
        if primary_value is None:
            continue

        for method, baseline in sorted(method_rows.items()):
            if method == primary:
                continue
            baseline_value = number(baseline.get("prr_f1"))
            if baseline_value is None:
                continue

            # Do not compare rows whose saved population/decision summaries differ.
            mismatched = []
            for field in ("n", "errors", "f1", "fpir", "fnir"):
                a, b = number(selected.get(field)), number(baseline.get(field))
                if a is not None and b is not None and not math.isclose(
                    a, b, rel_tol=0.0, abs_tol=1e-12
                ):
                    mismatched.append(field)
            if mismatched:
                note(
                    notes,
                    "Some main-table methods have different saved population/"
                    "decision summaries. Their PRR comparisons were skipped.",
                )
                continue

            delta = primary_value - baseline_value
            relative = (
                100.0 * delta / baseline_value if baseline_value > 0 else None
            )
            outcome = (
                "tie" if abs(delta) <= 1e-12
                else "win" if delta > 0 else "loss"
            )
            comparisons.append({
                **case_dict(key),
                "primary_method": primary,
                "baseline_method": method,
                "primary_prr": precise(primary_value),
                "baseline_prr": precise(baseline_value),
                "absolute_prr_difference": precise(delta),
                "relative_prr_change_pct": precise(relative),
                "relative_change_note": (
                    "" if baseline_value > 0
                    else "Not reported: baseline PRR is non-positive"
                ),
                "outcome": outcome,
                "outcome_tolerance": "1e-12",
            })

    write_csv(
        target / "prr_comparisons.csv",
        comparisons,
        IDENTIFIERS + ("primary_method", "baseline_method"),
    )

    # Descriptive counts, not hypothesis tests. Never pool different seeds.
    summary_groups = defaultdict(list)
    for row in comparisons:
        for scope, value in (
            ("overall", "all"),
            ("domain", row["domain"]),
            ("dataset", row["dataset"]),
        ):
            key = (
                scope, value, row["synthetic"], row["seed"],
                row["beta"], row["baseline_method"],
            )
            summary_groups[key].append(row)

    summaries = []
    for key, values in sorted(summary_groups.items()):
        scope, value, synthetic, seed, beta, baseline = key
        outcomes = Counter(row["outcome"] for row in values)
        summaries.append({
            "scope": scope,
            "scope_value": value,
            "synthetic": synthetic,
            "seed": seed,
            "beta": beta,
            "primary_method": primary,
            "baseline_method": baseline,
            "matched_operating_points": len(values),
            "wins": outcomes["win"],
            "ties": outcomes["tie"],
            "losses": outcomes["loss"],
            "mean_paired_prr_difference": precise(
                math.fsum(float(row["absolute_prr_difference"]) for row in values)
                / len(values)
            ),
            "interpretation": "Descriptive; FPIR points are not independent repeats",
        })
    write_csv(target / "prr_comparison_counts.csv", summaries)

    observed = defaultdict(set)
    method_coverage = defaultdict(set)
    for row in test:
        condition = (
            row.get("synthetic", "").lower(),
            normalized_identifier("seed", row.get("seed", "")),
            normalized_identifier("beta", row.get("beta", "")),
        )
        point = (
            row["dataset"],
            normalized_identifier("target_fpir", row["target_fpir"]),
        )
        observed[condition].add(point)
        method_coverage[condition + (row["method"],)].add(point)

    coverage = [
        {
            "synthetic": key[0], "seed": key[1], "beta": key[2],
            "datasets": len({point[0] for point in points}),
            "operating_points": len(points),
        }
        for key, points in sorted(observed.items())
    ]
    write_csv(target / "method_coverage.csv", [
        {
            "synthetic": key[0], "seed": key[1], "beta": key[2],
            "method": key[3], "operating_points": len(points),
        }
        for key, points in sorted(method_coverage.items())
    ])

    primary_keys = {
        key for key, values in grouped.items() if primary in values
    }
    if not primary_keys:
        note(notes, "Primary method not found under the exact name: " + primary)

    return {
        "test_rows": len(test),
        "audit_rows": len(audit),
        "methods": methods,
        "coverage_by_seed_and_beta": coverage,
        "duplicate_test_rows": len(duplicates),
        "matched_prr_comparisons": len(comparisons),
    }, primary_keys


def export_archive(archive, destination, args, check_expected):
    destination.mkdir(parents=True)
    originals = destination / "original_reports"
    notes, inventory, copied = [], [], {}
    total = 0

    with zipfile.ZipFile(archive) as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        names = Counter(safe_member_name(info) for info in infos)

        for info in sorted(infos, key=priority):
            name = safe_member_name(info)
            record = {
                "archive_member": info.filename,
                "uncompressed_bytes": info.file_size,
                "compressed_bytes": info.compress_size,
                "status": "",
                "sha256_of_copied_report": "",
            }
            inventory.append(record)

            if name is None or names[name] != 1:
                record["status"] = "excluded_unsafe_or_duplicate_path"
                note(notes, "Unsafe or duplicate archive paths were excluded.")
                continue
            if PurePosixPath(name).suffix.lower() not in TEXT_EXTENSIONS:
                record["status"] = "excluded_binary_or_unrecognized_type"
                continue
            if info.file_size > args.max_file_mb * MIB:
                record["status"] = "excluded_report_exceeds_file_limit"
                note(notes, "A text report exceeded --max-file-mb: " + name)
                continue
            if total + info.file_size > args.max_total_mb * MIB:
                record["status"] = "excluded_report_exceeds_total_limit"
                note(notes, "Text-report limit reached; increase --max-total-mb.")
                continue

            try:
                with zf.open(info) as handle:
                    data = handle.read(args.max_file_mb * MIB + 1)
                if len(data) != info.file_size:
                    raise ValueError("Declared and actual report sizes differ")
                path = originals.joinpath(*PurePosixPath(name).parts)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                copied[name] = path
                total += len(data)
                record["status"] = "copied"
                record["sha256_of_copied_report"] = hashlib.sha256(data).hexdigest()
            except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
                record["status"] = "read_error"
                note(notes, "Could not read " + name + ": " + str(exc))

    write_csv(destination / "archive_inventory.csv", inventory)

    metadata, protocols = {}, []
    for name, path in copied.items():
        if path.suffix.lower() == ".json" and not is_source_path(name):
            try:
                obj = json.loads(path.read_text(encoding="utf-8-sig"))
                # The full inventory is already copied; do not duplicate it here.
                if path.name != "file_inventory.json":
                    metadata[name] = compact_metadata(obj)
                for location, value in protocol_fields(obj):
                    protocols.append({
                        "source_file": name,
                        "location": location,
                        "evidence_type": "saved_metadata",
                        "protocol": value,
                    })
            except (ValueError, UnicodeError, RecursionError) as exc:
                note(notes, "JSON summary unavailable for " + name + ": " + str(exc))

        if path.name == "__init__.py" and "evirisk_suite" in name:
            try:
                text = path.read_text(encoding="utf-8-sig")
                match = re.search(
                    r"""(?m)^\s*PROTOCOL_VERSION\s*=\s*['"]([^'"]+)['"]""",
                    text,
                )
                if match:
                    protocols.append({
                        "source_file": name,
                        "location": "PROTOCOL_VERSION",
                        "evidence_type": "code_snapshot_only",
                        "protocol": match.group(1),
                    })
            except UnicodeError:
                pass

    write_json(destination / "metadata_summary.json", metadata)
    write_csv(destination / "protocol_evidence.csv", protocols)

    declared = sorted({
        row["protocol"] for row in protocols
        if row["evidence_type"] == "saved_metadata"
    })
    if not declared:
        note(notes, "No protocol version recognized in saved JSON metadata.")
    elif len(declared) > 1:
        note(notes, "Multiple protocol declarations found; inspect their source files.")
    if any(value.endswith("-v14") for value in declared):
        note(
            notes,
            "Saved metadata includes v14. MSP/fusion results may predate the "
            "v14.1 correction; do not silently replace them using another archive.",
        )

    manifest_name = locate_report(copied, "manifest.json", notes)
    manifest_summary = metadata.get(manifest_name, {})
    if isinstance(manifest_summary, dict):
        status = str(manifest_summary.get("status", "unknown"))
        if status.lower() not in {"complete", "completed", "success", "succeeded"}:
            note(notes, "Manifest completion status is: " + status)
        if manifest_summary.get("failed_jobs"):
            note(notes, "The manifest reports failed jobs.")
        if manifest_summary.get("synthetic") is True:
            note(notes, "The manifest marks this run as synthetic.")
    else:
        status = "unknown"

    main_name = locate_report(copied, "main_comparison.csv", notes)
    statistics, primary_keys = {}, set()
    if main_name:
        try:
            statistics, primary_keys = derive_tables(
                copied[main_name], destination / "derived", args.primary, notes
            )
        except (ValueError, UnicodeError, csv.Error) as exc:
            note(notes, "Main-table derivation unavailable: " + str(exc))
    else:
        note(
            notes,
            "A unique main_comparison.csv was not found. Original reports "
            "are still included; no alternative table was guessed.",
        )

    if check_expected:
        for coverage in statistics.get("coverage_by_seed_and_beta", []):
            if (
                args.expected_datasets
                and coverage["datasets"] != args.expected_datasets
            ):
                note(notes, "Dataset-count check differs from expectation: " + repr(coverage))
            if (
                args.expected_points
                and coverage["operating_points"] != args.expected_points
            ):
                note(notes, "Operating-point count differs from expectation: " + repr(coverage))

    op_name = locate_report(copied, "operating_point_checks.csv", notes)
    op_summary = {"report_found": op_name is not None}
    if op_name:
        try:
            op_rows = read_csv(copied[op_name])
            op_summary["rows"] = len(op_rows)
            mismatches = [
                row for row in op_rows
                if number(row.get("action_mismatches")) not in {0.0}
            ]
            op_summary["nonzero_or_missing_action_mismatch_rows"] = len(mismatches)
            if mismatches:
                note(notes, "Some action_mismatches values are nonzero or unavailable.")

            grouped = defaultdict(list)
            for row in op_rows:
                if row.get("method") in {"GalUE", "HolUE", "MPRisk"}:
                    grouped[case_key(row) + (row.get("split", ""),)].append(row)

            inconsistent = 0
            for group in grouped.values():
                values = [number(row.get("achieved_fpir")) for row in group]
                if (
                    any(value is None for value in values)
                    or max(values) - min(values) > 1e-12
                ):
                    inconsistent += 1
            op_summary["groups_with_unavailable_or_different_fpir"] = inconsistent
            if inconsistent:
                note(notes, "Some matched GalUE/HolUE/MPRisk FPIR checks need review.")
        except (ValueError, UnicodeError, csv.Error) as exc:
            note(notes, "Operating-point table could not be parsed: " + str(exc))
    else:
        note(notes, "No operating_point_checks.csv found.")

    temp_name = locate_report(copied, "simple_baseline_temperature.csv", notes)
    temp_summary = {"report_found": temp_name is not None}
    if temp_name:
        try:
            temp_rows = read_csv(copied[temp_name])
            msp_rows = [row for row in temp_rows if row.get("method") == "MSP"]
            temp_summary["msp_rows"] = len(msp_rows)
            temp_summary["original_report"] = temp_name
            if msp_rows and primary_keys:
                available = {case_key(row) for row in msp_rows}
                missing = primary_keys - available
                temp_summary["main_cases_without_matching_msp_report"] = len(missing)
                if missing:
                    note(
                        notes,
                        "Some main cases lack a matching MSP-temperature row "
                        "under the full identifiers. Inspect the original reports.",
                    )
            elif not msp_rows:
                note(notes, "Temperature report has no rows labelled exactly MSP.")
        except (ValueError, UnicodeError, csv.Error) as exc:
            note(notes, "Temperature table could not be parsed: " + str(exc))
    else:
        note(
            notes,
            "No simple_baseline_temperature.csv found. Presence of corrected "
            "MSP calibration cannot be established from that report.",
        )

    statistical_reports = [
        name for name in copied
        if not is_source_path(name)
        and re.search(r"bootstrap|confidence|paired|interval|significan", name, re.I)
    ]
    if not statistical_reports:
        note(
            notes,
            "No statistical report recognized by filename. This does not prove "
            "intervals are absent; no intervals have been invented.",
        )

    review = {
        "archive": str(archive.resolve()),
        "archive_size_bytes": archive.stat().st_size,
        "archive_label": destination.name,
        "manifest_status": status,
        "protocols_declared_in_metadata": declared,
        "requested_correction_reference": EXPECTED_PROTOCOL,
        "main_table_source": main_name,
        "main_table_summary": statistics,
        "operating_point_summary": op_summary,
        "temperature_summary": temp_summary,
        "statistical_reports": statistical_reports,
        "copied_text_reports": len(copied),
        "copied_uncompressed_bytes": total,
        "flags": notes,
        "limitations": [
            "Archives are separate; no cross-version result replacement.",
            "Original copied reports are byte-for-byte copies.",
            "Derived CSVs retain saved numbers; differences use float arithmetic.",
            "No metric recomputation from arrays and no new confidence intervals.",
            "No proof of sample disjointness or absence of data leakage.",
            "Metadata/source declarations alone do not prove every result is fresh.",
            "This export is not a final scientific approval of the experiments.",
        ],
    }
    write_json(destination / "review.json", review)

    # The text report includes derived tables, original CSVs, and compact
    # metadata. Other originals remain available in the backup ZIP.
    text_sources = [
        destination / "review.json",
        destination / "protocol_evidence.csv",
    ]
    text_sources += sorted((destination / "derived").glob("*.csv"))
    text_sources += [
        path for name, path in sorted(copied.items())
        if path.suffix.lower() in {".csv", ".tsv"}
        and not is_source_path(name)
    ]
    text_sources += [destination / "metadata_summary.json"]
    text_sources += [
        path for name, path in sorted(copied.items())
        if path.suffix.lower() == ".md"
        and not is_source_path(name)
    ]

    return review, list(dict.fromkeys(text_sources))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("dissertation_export"))
    parser.add_argument("--primary", default="EviRisk")
    parser.add_argument("--expected-datasets", type=int, default=9,
                        help="First archive only; 0 disables this count check.")
    parser.add_argument("--expected-points", type=int, default=41,
                        help="First archive, per seed/beta; 0 disables the check.")
    parser.add_argument("--max-file-mb", type=int, default=32)
    parser.add_argument("--max-total-mb", type=int, default=256,
                        help="Copied text-report limit per archive.")
    parser.add_argument("--max-text-mb", type=int, default=32,
                        help="Limit for SEND_TO_CHATGPT.txt; originals remain in ZIP.")
    args = parser.parse_args()

    if min(args.max_file_mb, args.max_total_mb, args.max_text_mb) <= 0:
        parser.error("Size limits must be positive.")
    if args.expected_datasets < 0 or args.expected_points < 0:
        parser.error("Expected counts must be non-negative.")

    for archive in args.archives:
        if not archive.is_file() or not zipfile.is_zipfile(archive):
            parser.error("Not a readable ZIP file: " + str(archive))

    output = args.out.resolve()
    backup = output.parent / (output.name + ".zip")
    if output.exists() or backup.exists():
        parser.error(
            "Output directory or backup ZIP already exists. "
            "Use a new --out name to prevent mixing exports."
        )

    csv.field_size_limit(64 * MIB)
    output.mkdir(parents=True)

    reviews, text_sources = [], []
    for index, archive in enumerate(args.archives, start=1):
        label = re.sub(r"[^A-Za-z0-9_.-]+", "_", archive.stem)
        destination = output / ("%02d_%s" % (index, label))
        print("Reading:", archive, flush=True)
        review, sources = export_archive(
            archive, destination, args, check_expected=(index == 1)
        )
        reviews.append(review)
        text_sources.extend(sources)

    header = (
        "DISSERTATION RESULTS EXPORT\n"
        "===========================\n\n"
        "Each input archive is a separate run. Do not splice versions together.\n"
        "Numbers in original CSV sections are copied, not recomputed.\n"
        "PRR differences and win/tie/loss counts are descriptive.\n"
        "Relative change = 100 * (primary - baseline) / baseline, only when\n"
        "baseline PRR > 0. Different FPIR points are not independent repeats.\n"
        "Existing confidence intervals retain their original labels and scope.\n"
        "Missing metrics or confidence intervals have not been filled in.\n"
        "Long scalar arrays may be omitted from metadata summaries; complete\n"
        "original JSON files are retained in the backup ZIP.\n\n"
    )

    omitted, used = [], len(header.encode("utf-8"))
    text_path = output / "SEND_TO_CHATGPT.txt"
    with text_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(header)
        for path in text_sources:
            relative = path.relative_to(output).as_posix()
            raw = path.read_bytes()
            section_header = "\n\n===== FILE: " + relative + " =====\n"
            section_footer = "\n===== END FILE =====\n"
            size = len(raw) + len((section_header + section_footer).encode("utf-8"))

            if used + size > args.max_text_mb * MIB:
                omitted.append(relative)
                continue
            try:
                text = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                omitted.append(relative + " [not UTF-8; original retained]")
                continue

            handle.write(section_header)
            handle.write(text)
            handle.write(section_footer)
            used += size

        if omitted:
            handle.write(
                "\n\n===== SECTIONS NOT INCLUDED IN THIS TEXT FILE =====\n"
                "The following are preserved in the backup ZIP. To include more,\n"
                "rerun with a new --out directory and a larger --max-text-mb.\n"
            )
            handle.write("\n".join(omitted) + "\n")

    summary = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "input_archives": [str(path.resolve()) for path in args.archives],
        "runs_kept_separate": True,
        "reviews": reviews,
        "text_sections_omitted": omitted,
        "input_binary_arrays_processed": False,
        "new_experiments_executed": False,
    }
    write_json(output / "export_summary.json", summary)

    script_path = Path(__file__).resolve()
    if script_path.is_file():
        shutil.copyfile(script_path, output / "export_dissertation_results.py")

    with zipfile.ZipFile(
        backup, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(output).as_posix())

    print("\nExport completed.")
    print("Send this text file:", text_path)
    print("Backup ZIP:", backup)
    print("Review flags:", sum(len(review["flags"]) for review in reviews))
    if omitted:
        print("WARNING: Text sections omitted:", len(omitted))
        print("Use a larger --max-text-mb if those sections are needed.")
    print("Completion of export does not certify completion of the experiments.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        OSError, ValueError, RuntimeError, csv.Error,
        zipfile.BadZipFile, zipfile.LargeZipFile
    ) as exc:
        print("ERROR:", exc, file=sys.stderr)
        print(
            "An interrupted output directory may be partial. "
            "Use a new --out directory for the next attempt.",
            file=sys.stderr,
        )
        raise SystemExit(1)