"""
profile_full.py - Phase 1: full-dataset profiling (read-only).

What it does, in plain words
----------------------------
* Finds every CSV file under data/raw/ (36 files are expected).
* Reads each file ONE time, in chunks of about 200,000 records, so a whole
  file never has to fit in memory.
* For each file it counts rows, labels, missing values, infinite values,
  repeated header rows, malformed rows, duplicate column names and
  constant columns.
* Writes eight CSV reports to results/profile/.
* Saves a checkpoint for each finished file, so an interrupted run
  continues where it stopped.

What it never does
------------------
* It never changes, moves or deletes the original files. They are opened
  in read-only binary mode.
* It does not clean data, drop rows or columns, select features, train
  models or combine datasets.
"""

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------------------------------------
# Settings
# ----------------------------------------------------------------

# This file sits in <project>\src, so the project folder is one level up.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_ROOT = PROJECT_ROOT / "data" / "raw"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "profile"

CHUNK_SIZE = 200_000              # records per chunk
CHECKPOINT_FOLDER = "_checkpoints"

# data/raw/ folder name -> (dataset name, number of CSV files expected)
DATASETS = {
    "cicids2017": ("CICIDS2017", 8),
    "cicids2018": ("CICIDS2018", 10),
    "cicddos2019": ("CICDDoS2019", 18),
}

# Text that means "missing" (compared in lower case, spaces removed).
MISSING_TEXT = {"", "nan", "na", "null", "none"}
# Text that means positive or negative infinity (lower case).
POS_INF_TEXT = {"inf", "+inf", "infinity", "+infinity"}
NEG_INF_TEXT = {"-inf", "-infinity"}

EXCERPT_LENGTH = 200              # longest text copied into a report
UTF8_BOM = b"\xef\xbb\xbf"        # invisible marker at the start of some files


# ----------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------

def dataset_name(group):
    """Dataset name for a data/raw folder name, e.g. cicddos2019 -> CICDDoS2019."""
    return DATASETS.get(group, (group, 0))[0]


def make_error(file_name, dataset, line_no, error_type, detail):
    """One row for profiling_errors.csv. Problems are recorded, never hidden."""
    return {
        "dataset": dataset,
        "file": file_name,
        "csv_line_number": line_no,
        "error_type": error_type,
        "detail": str(detail)[:EXCERPT_LENGTH],
    }


def discover_files(raw_root):
    """Find every CSV below raw_root. Returns a list sorted by path."""
    found = []
    for path in sorted(raw_root.rglob("*.csv")):
        parts = path.relative_to(raw_root).parts
        group = parts[0].lower() if len(parts) >= 2 else "(top level)"
        subfolder = parts[1] if len(parts) >= 3 else ""
        found.append({
            "group": group,            # e.g. cicddos2019
            "subfolder": subfolder,    # e.g. 01-12 (CICDDoS2019 only)
            "path": path,
            "key": "/".join(parts),    # e.g. cicddos2019/01-12/Syn.csv
        })
    return found


def check_discovery(found, skip_check):
    """Stop if the folder layout is not the expected 8 + 10 + 18 files."""
    counts = Counter(item["group"] for item in found)
    problems = []
    for group, (name, expected) in DATASETS.items():
        if counts.get(group, 0) != expected:
            problems.append(name + ": found " + str(counts.get(group, 0))
                            + " CSV files, expected " + str(expected))
    for group in counts:
        if group not in DATASETS:
            problems.append("unexpected folder '" + group + "' with "
                            + str(counts[group]) + " CSV files")
    if problems:
        print("DISCOVERY PROBLEM:")
        for problem in problems:
            print("  - " + problem)
        if not skip_check:
            print("Nothing was processed. Fix the folders, then run again.")
            sys.exit(1)
        print("(continuing because --skip-count-check was given)")
    print("Discovered " + str(len(found)) + " CSV files under the raw data folder.")


def find_label_columns(header):
    """Return the 0-based positions of the columns called 'Label'.

    Spaces and capital letters are ignored, so ' Label' (the name used in
    the original CICIDS2017 files, with a leading space) is found as well.
    """
    return [position for position, name in enumerate(header)
            if name.strip().lower() == "label"]


def find_duplicate_names(header):
    """Find repeated column names in the RAW header, before pandas touches it.

    pandas silently renames repeated names (the second 'Fwd Header Length'
    becomes 'Fwd Header Length.1'), so a check on pandas' column names would
    miss them. This check also flags names that differ only by spaces or
    capital letters, such as 'Flow Byts/s' and ' Flow Byts/s'.

    Returns a list of dictionaries, one per problem found.
    """
    problems = []

    # Exact repeats: the same text appears at more than one position.
    positions_by_name = {}
    for position, name in enumerate(header):
        positions_by_name.setdefault(name, []).append(position + 1)
    for name, column_numbers in positions_by_name.items():
        if len(column_numbers) > 1:
            problems.append({
                "kind": "exact duplicate",
                "name_as_in_header": repr(name),
                "column_numbers": column_numbers,
            })

    # Near repeats: different spellings that match once spaces are removed
    # and capital letters are ignored.
    groups = {}
    for position, name in enumerate(header):
        groups.setdefault(name.strip().lower(), []).append((position + 1, name))
    for members in groups.values():
        spellings = sorted({name for _, name in members})
        if len(spellings) > 1:
            problems.append({
                "kind": "differs only by spaces or capitals",
                "name_as_in_header": " | ".join(repr(name) for name in spellings),
                "column_numbers": [number for number, _ in members],
            })
    return problems


class RawLines:
    """Gives the csv reader one line of text at a time, in a single pass.

    While it does this, it also:
      * adds every raw byte to a SHA-256 fingerprint (proves exactly which
        file content was read),
      * counts the physical lines in the file,
      * removes the invisible UTF-8 byte-order mark (BOM) at the very start,
        if one is present,
      * decodes each line as UTF-8. Bytes that are not valid UTF-8 are
        replaced with a marker character and written to the error list.
    """

    def __init__(self, handle, file_name, dataset, errors):
        self.handle = handle
        self.file_name = file_name
        self.dataset = dataset
        self.errors = errors
        self.hasher = hashlib.sha256()
        self.line_count = 0
        self.bom_found = False

    def __iter__(self):
        for raw in self.handle:
            self.hasher.update(raw)
            self.line_count += 1
            if self.line_count == 1 and raw.startswith(UTF8_BOM):
                self.bom_found = True
                raw = raw[len(UTF8_BOM):]
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as problem:
                text = raw.decode("utf-8", errors="replace")
                self.errors.append(make_error(
                    self.file_name, self.dataset, self.line_count,
                    "bad bytes (not UTF-8), replaced with a marker", problem))
            yield text


def repeated_header_kind(record, header, label_positions):
    """Say why a record looks like a header line pasted into the data.

    Returns a short description, or None if the record is an ordinary row.
    """
    if record == header:
        return "exact copy of the header"
    for position in label_positions:
        if record[position].strip().lower() == "label":
            return "Label cell says Label"
    return None


# How many different raw values to remember per column. Three is enough to
# tell "constant" (exactly one value) from "not constant".
MAX_DISTINCT = 3


def new_column_stats(column_count):
    """Empty counters for each column.

    Columns are tracked by position, not by name, so two columns with the
    same name (for example 'Fwd Header Length') can never be mixed together.
    """
    return [{"missing": 0, "inf_pos": 0, "inf_neg": 0,
             "nonnumeric": 0, "distinct": []}
            for _ in range(column_count)]


def process_chunk(batch, label_positions, column_stats, label_counts):
    """Count one chunk of records. Nothing is changed, cleaned or dropped.

    batch: a list of records. Each record is a list of text cells, and all
           records have the same width (malformed rows were removed earlier).
    Returns the number of rows counted.
    """
    frame = pd.DataFrame(batch)                  # columns numbered 0, 1, 2, ...
    for position in range(frame.shape[1]):
        raw = frame[position]                    # cells exactly as in the file
        stats = column_stats[position]

        # Remember up to MAX_DISTINCT different raw values for this column.
        if len(stats["distinct"]) < MAX_DISTINCT:
            for value in raw.unique():
                if value not in stats["distinct"]:
                    stats["distinct"].append(value)
                    if len(stats["distinct"]) >= MAX_DISTINCT:
                        break

        # "Missing" means empty, or a word such as NaN or NULL. Spaces and
        # capital letters are ignored when checking for these words.
        cleaned = raw.str.strip()
        lowered = cleaned.str.lower()
        is_missing = lowered.isin(MISSING_TEXT)
        stats["missing"] += int(is_missing.sum())

        if position in label_positions:
            # Label column: count the exact text of each label (spaces kept).
            counts = label_counts[position]
            for value, count in raw.value_counts(dropna=False).items():
                counts[value] = counts.get(value, 0) + int(count)
            continue

        # Feature column: count infinite values, then text that is not a number.
        is_pos_text = lowered.isin(POS_INF_TEXT)
        is_neg_text = lowered.isin(NEG_INF_TEXT)
        numbers = pd.to_numeric(cleaned, errors="coerce")
        is_pos = is_pos_text | (numbers == np.inf)
        is_neg = is_neg_text | (numbers == -np.inf)
        stats["inf_pos"] += int(is_pos.sum())
        stats["inf_neg"] += int(is_neg.sum())
        not_a_number = numbers.isna() & ~is_missing & ~is_pos_text & ~is_neg_text
        stats["nonnumeric"] += int(not_a_number.sum())

    return len(frame)


def profile_one_file(item, chunk_size):
    """Read ONE CSV file, once, and return its profile as a dictionary.

    The file is read record by record with the csv module, so repeated
    names, bad rows and bad bytes are seen and REPORTED instead of being
    silently fixed. Good records are counted in chunks of chunk_size rows.
    The original file is opened read-only and is never changed.
    """
    path = item["path"]
    dataset = dataset_name(item["group"])
    file_name = item["key"]
    started = time.time()
    errors = []
    lines = None
    column_stats = []
    label_counts = {}

    result = {
        "dataset": dataset,
        "file": file_name,
        "size_bytes": 0,
        "sha256": "",
        "bom_found": False,
        "status": "failed",
        "failure_detail": "",
        "header": [],
        "column_count": 0,
        "label_column_numbers": [],
        "duplicate_names": [],
        "raw_line_count": 0,
        "records_after_header": 0,
        "parsed_rows": 0,
        "malformed_rows": 0,
        "blank_rows": 0,
        "rows_counted_in_chunks": 0,
        "chunks": 0,
        "lines_match": False,
        "chunks_match": False,
        "label_sum_match": False,
        "validation_ok": False,
        "repeated_headers": [],
        "errors": errors,
        "seconds": 0.0,
    }

    try:
        result["size_bytes"] = path.stat().st_size
        with path.open("rb") as handle:
            lines = RawLines(handle, file_name, dataset, errors)
            reader = csv.reader(lines)

            # The first record is the header. Names are kept exactly as written.
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError("the file is empty (no header line)")

            column_count = len(header)
            label_positions = find_label_columns(header)
            column_stats = new_column_stats(column_count)
            label_counts = {position: {} for position in label_positions}
            result["header"] = header
            result["column_count"] = column_count
            result["label_column_numbers"] = [p + 1 for p in label_positions]
            result["duplicate_names"] = find_duplicate_names(header)
            if not label_positions:
                errors.append(make_error(file_name, dataset, 1, "no Label column",
                                         "no column name matches Label"))

            records = parsed = malformed = blank = 0
            chunks = counted = 0
            batch = []
            bad_line_streak = 0

            while True:
                try:
                    record = next(reader)
                except StopIteration:
                    break
                except csv.Error as problem:
                    # A line the csv module cannot read: log it and carry on.
                    records += 1
                    errors.append(make_error(file_name, dataset, reader.line_num,
                                             "csv parse error", problem))
                    bad_line_streak += 1
                    if bad_line_streak > 100:
                        raise ValueError("more than 100 unreadable lines in a row")
                    continue
                bad_line_streak = 0
                records += 1
                line_no = reader.line_num

                if len(record) == 0:
                    blank += 1
                    errors.append(make_error(file_name, dataset, line_no,
                                             "blank line", "line has no text"))
                    continue

                if len(record) != column_count:
                    malformed += 1
                    errors.append(make_error(
                        file_name, dataset, line_no, "wrong number of fields",
                        str(len(record)) + " fields, header has " + str(column_count)))
                    continue

                kind = repeated_header_kind(record, header, label_positions)
                if kind:
                    label_cell = record[label_positions[0]] if label_positions else ""
                    result["repeated_headers"].append({
                        "dataset": dataset,
                        "file": file_name,
                        "csv_line_number": line_no,
                        "kind": kind,
                        "label_cell_text": label_cell,
                    })

                # The row is kept (counted), not removed. Repeated header rows too.
                batch.append(record)
                parsed += 1
                if len(batch) >= chunk_size:
                    counted += process_chunk(batch, label_positions, column_stats, label_counts)
                    chunks += 1
                    batch = []

            if batch:
                counted += process_chunk(batch, label_positions, column_stats, label_counts)
                chunks += 1
                batch = []

            # ---- Checks: do the counts add up? ----
            result["records_after_header"] = records
            result["parsed_rows"] = parsed
            result["malformed_rows"] = malformed
            result["blank_rows"] = blank
            result["rows_counted_in_chunks"] = counted
            result["chunks"] = chunks
            # Every line is either the header or one record (this assumes no
            # record is split over several lines).
            result["lines_match"] = (1 + records == lines.line_count)
            result["chunks_match"] = (counted == parsed)
            if label_positions:
                first_counts = label_counts[label_positions[0]]
                result["label_sum_match"] = (sum(first_counts.values()) == parsed)
            result["sha256"] = lines.hasher.hexdigest()
            result["status"] = "ok"

    except Exception as problem:
        # Anything unexpected stops this file only. The other files still run.
        result["failure_detail"] = str(problem)[:EXCERPT_LENGTH]
        errors.append(make_error(file_name, dataset, 0, "file not finished", problem))

    if lines is not None:
        result["raw_line_count"] = lines.line_count
        result["bom_found"] = lines.bom_found
    result["column_stats"] = column_stats
    result["label_counts"] = {str(p + 1): counts for p, counts in label_counts.items()}
    result["validation_ok"] = bool(result["status"] == "ok"
                                   and result["lines_match"]
                                   and result["chunks_match"]
                                   and result["label_sum_match"])
    result["seconds"] = round(time.time() - started, 1)
    return result


# ----------------------------------------------------------------
# Saving results (checkpoints) and writing the reports
# ----------------------------------------------------------------

# Change this number if the meaning of the results changes. Old saved
# results with a different number are read again.
SCRIPT_VERSION = "1"

# The columns of each report, in order.
REPORT_COLUMNS = {
    "file_inventory.csv": [
        "dataset", "file", "status", "failure_detail", "size_bytes", "sha256",
        "bom_found", "column_count", "raw_line_count", "records_after_header",
        "parsed_rows", "malformed_rows", "blank_rows", "rows_counted_in_chunks",
        "chunks", "lines_match", "chunks_match", "label_sum_match",
        "validation_ok", "seconds",
    ],
    "label_counts.csv": [
        "dataset", "file", "label_column_number", "label_text", "count",
        "share_of_parsed_rows",
    ],
    "missing_values.csv": [
        "dataset", "file", "column_number", "column_name_as_in_header",
        "missing_count", "missing_share", "non_numeric_text_count",
    ],
    "infinite_values.csv": [
        "dataset", "file", "column_number", "column_name_as_in_header",
        "positive_infinity_count", "negative_infinity_count",
    ],
    "repeated_headers.csv": [
        "dataset", "file", "csv_line_number", "kind", "label_cell_text",
    ],
    "duplicate_columns.csv": [
        "dataset", "file", "kind", "name_as_in_header", "column_numbers",
        "occurrences",
    ],
    "constant_columns.csv": [
        "dataset", "file", "column_number", "column_name_as_in_header",
        "constant_value", "value_is_missing_text",
    ],
    "profiling_errors.csv": [
        "dataset", "file", "csv_line_number", "error_type", "detail",
    ],
}


def checkpoint_path(results_dir, key):
    """Where the saved result for one file is kept (one JSON file per CSV)."""
    safe_name = key.replace("/", "__").replace("\\", "__")
    return results_dir / CHECKPOINT_FOLDER / (safe_name + ".json")


def save_checkpoint(results_dir, item, result):
    """Save a finished file's result, so an interrupted run can skip it later."""
    saved = dict(result)
    saved["modified_unix"] = item["path"].stat().st_mtime
    saved["script_version"] = SCRIPT_VERSION
    path = checkpoint_path(results_dir, item["key"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")


def load_checkpoint(results_dir, item):
    """Return a saved result only if it is still valid for this exact file.

    A saved result is reused only if it finished successfully, was made by
    this script version, and the file's size and modified time are unchanged.
    Otherwise returns None and the file is read again.
    """
    path = checkpoint_path(results_dir, item["key"])
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        stat = item["path"].stat()
    except (OSError, ValueError):
        return None
    same_file = (saved.get("size_bytes") == stat.st_size
                 and abs(saved.get("modified_unix", -1) - stat.st_mtime) < 1)
    if saved.get("status") == "ok" and saved.get("script_version") == SCRIPT_VERSION and same_file:
        return saved
    return None


def write_csv(path, columns, rows):
    """Write one report. utf-8-sig adds a small marker so Excel shows the text correctly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def share(part, whole):
    """A fraction rounded to six decimals, or blank if the whole is zero."""
    return round(part / whole, 6) if whole else ""


def build_reports(results, report_dir):
    """Turn the per-file results into the eight CSV reports."""
    reports = {name: [] for name in REPORT_COLUMNS}

    for res in results:
        ds = res["dataset"]
        fl = res["file"]
        rows = res["parsed_rows"]
        names = res["header"]
        label_numbers = set(res["label_column_numbers"])

        reports["file_inventory.csv"].append(
            {key: res[key] for key in REPORT_COLUMNS["file_inventory.csv"]})

        for number_text, counts in res["label_counts"].items():
            for label_text, count in sorted(counts.items(), key=lambda pair: -pair[1]):
                reports["label_counts.csv"].append({
                    "dataset": ds,
                    "file": fl,
                    "label_column_number": int(number_text),
                    "label_text": repr(label_text),   # repr shows spaces at the ends
                    "count": count,
                    "share_of_parsed_rows": share(count, rows),
                })

        for index, stats in enumerate(res["column_stats"]):
            number = index + 1
            name = repr(names[index]) if index < len(names) else ""
            is_label = number in label_numbers

            reports["missing_values.csv"].append({
                "dataset": ds,
                "file": fl,
                "column_number": number,
                "column_name_as_in_header": name,
                "missing_count": stats["missing"],
                "missing_share": share(stats["missing"], rows),
                "non_numeric_text_count": ("not checked (label column)" if is_label
                                           else stats["nonnumeric"]),
            })

            reports["infinite_values.csv"].append({
                "dataset": ds,
                "file": fl,
                "column_number": number,
                "column_name_as_in_header": name,
                "positive_infinity_count": ("not checked (label column)" if is_label
                                            else stats["inf_pos"]),
                "negative_infinity_count": ("not checked (label column)" if is_label
                                            else stats["inf_neg"]),
            })

            if rows > 0 and len(stats["distinct"]) == 1:
                value = stats["distinct"][0]
                reports["constant_columns.csv"].append({
                    "dataset": ds,
                    "file": fl,
                    "column_number": number,
                    "column_name_as_in_header": name,
                    "constant_value": repr(value),
                    "value_is_missing_text": value.strip().lower() in MISSING_TEXT,
                })

        for item in res["repeated_headers"]:
            reports["repeated_headers.csv"].append(
                {key: item[key] for key in REPORT_COLUMNS["repeated_headers.csv"]})

        for dup in res["duplicate_names"]:
            reports["duplicate_columns.csv"].append({
                "dataset": ds,
                "file": fl,
                "kind": dup["kind"],
                "name_as_in_header": dup["name_as_in_header"],
                "column_numbers": "; ".join(str(n) for n in dup["column_numbers"]),
                "occurrences": len(dup["column_numbers"]),
            })

        for error in res["errors"]:
            reports["profiling_errors.csv"].append(
                {key: error[key] for key in REPORT_COLUMNS["profiling_errors.csv"]})

    for name, columns in REPORT_COLUMNS.items():
        write_csv(report_dir / name, columns, reports[name])


def run(args):
    """Do the whole job. Returns 0 if every file passed its checks, else 2."""
    started = time.time()
    raw_root = Path(args.raw_root).resolve()
    results_dir = Path(args.results).resolve()

    if not raw_root.is_dir():
        print("ERROR: the raw data folder does not exist: " + str(raw_root))
        return 1
    if raw_root == results_dir or raw_root in results_dir.parents:
        print("ERROR: the results folder must not be inside the raw data folder.")
        return 1

    found = discover_files(raw_root)
    check_discovery(found, args.skip_count_check)

    selected = found
    report_dir = results_dir
    if args.only:
        selected = [item for item in found if args.only.lower() in item["key"].lower()]
        if not selected:
            print("ERROR: no CSV file path contains '" + args.only + "'.")
            return 1
        # A test run writes its reports to a separate folder, so the full
        # reports are not overwritten by a partial run.
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.only)
        report_dir = results_dir / ("only_" + safe_name)
        print("Test run: profiling " + str(len(selected)) + " file(s). Reports go to: "
              + str(report_dir))

    results = []
    for number, item in enumerate(selected, start=1):
        prefix = "[" + str(number) + "/" + str(len(selected)) + "] " + item["key"]
        saved = None if args.fresh else load_checkpoint(results_dir, item)
        if saved is not None:
            print(prefix + " - using saved result (add --fresh to read it again)")
            results.append(saved)
            continue
        print(prefix + " - reading ...", flush=True)
        result = profile_one_file(item, args.chunk_size)
        save_checkpoint(results_dir, item, result)
        print("    rows=" + str(result["parsed_rows"])
              + "  status=" + result["status"]
              + "  checks_passed=" + str(result["validation_ok"])
              + "  seconds=" + str(result["seconds"]), flush=True)
        results.append(result)

    build_reports(results, report_dir)

    print("")
    print("Rows counted per dataset:")
    totals = Counter()
    for result in results:
        totals[result["dataset"]] += result["parsed_rows"]
    for dataset, total in totals.items():
        print("  " + dataset + ": " + format(total, ","))

    failed = [r for r in results if not r["validation_ok"]]
    if failed:
        print("")
        print("Files that did NOT pass every check (details in profiling_errors.csv):")
        for result in failed:
            reasons = [label for label, ok in [
                ("line count", result["lines_match"]),
                ("chunk count", result["chunks_match"]),
                ("label total", result["label_sum_match"]),
                ("file could not be read", result["status"] == "ok"),
            ] if not ok]
            print("  - " + result["file"] + ": " + ", ".join(reasons))

    print("")
    print("Reports written to: " + str(report_dir))
    print("Time taken: " + str(round((time.time() - started) / 60, 1)) + " minutes")
    return 0 if not failed else 2


def main():
    parser = argparse.ArgumentParser(
        description="Phase 1: read every raw CSV once and report what is in it. "
                    "The raw files are never changed.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT),
                        help="folder with the raw data (default: data\\raw in the project)")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS),
                        help="folder for the reports (default: results\\profile in the project)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="records held in memory at once (default 200000)")
    parser.add_argument("--only", default="",
                        help="test run: profile only files whose path contains this text, "
                             "e.g. Thursday-01-03")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore saved results and read every file again")
    parser.add_argument("--skip-count-check", action="store_true",
                        help="do not stop when the file counts differ from 8, 10 and 18 "
                             "(for testing only)")
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be 1 or more")
    sys.exit(run(args))


if __name__ == "__main__":
    main()