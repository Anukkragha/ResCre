"""
label_check.py - Read-only check: which labels are in which raw file (observation O8).

What this script does, in plain words
-------------------------------------
1. Reads every raw CSV ONE time, with the same reader as Stage A. It only
   counts the text in the Label column. It does not look at the other columns.
2. Writes one row per file and label (label_by_file.csv): how many rows of
   each label each file holds, and the role config.yaml gives that label.
3. Writes a readable summary (label_check_summary.txt):
     * each file: its labels and the most common one
     * each label: the total rows and how many files it appears in
     * checks against the Stage A totals
4. Does NOT change, clean, drop, sample, split or train anything.
   The raw CSV files are opened read-only and are never changed.

Why this matters
----------------
Some file names suggest one attack type, but the Label column may hold other
labels too (observation O8). For the binary task this does not matter, because
every DDoS label is positive. It matters if we ever say "this file is that
attack". This check shows what each file really contains.

Run it from the project folder in PowerShell:
    python src\\label_check.py

Results go to results\\label_check\\ (never inside data\\raw).
If the run is stopped (Ctrl+C), finished files are saved and skipped next time.
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

# Stop Python from writing __pycache__ into the src folder.
sys.dont_write_bytecode = True

# The same raw-file reader, file discovery and label rules as Stage A, so the
# two scripts cannot disagree. This file must stay in src/ beside them.
from profile_full import (
    CHECKPOINT_FOLDER,
    DEFAULT_RAW_ROOT,
    PROJECT_ROOT,
    RawLines,
    check_discovery,
    dataset_name,
    discover_files,
    find_label_columns,
)
from stage_a_audit import (
    DATASET_ORDER,
    DEFAULT_CONFIG,
    DEFAULT_INVENTORY,
    EXPECTED_ROLE_ROWS,
    EXPECTED_ROWS,
    ROLE_HEADER,
    build_label_roles,
    label_like,
    load_config,
    read_inventory,
    resolve_label,
)


# ----------------------------------------------------------------
# Settings
# ----------------------------------------------------------------

SCRIPT_VERSION = "1"                  # change if the meaning of a saved count changes
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "label_check"
PROGRESS_EVERY = 1_000_000            # print a progress line every this many rows
MAX_BAD_LINE_STREAK = 100             # give up if this many unreadable lines come in a row
UNKNOWN = "UNKNOWN (not in config.yaml)"


# ----------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------

def fmt(number):
    """1234567 -> '1,234,567'."""
    return format(int(number), ",")


def pct(part, whole):
    """A share as text, e.g. '90.61%'. Blank if the whole is zero."""
    return format(100 * part / whole, ".2f") + "%" if whole else ""


def role_of(label_text, roles):
    """Return (role, matched_after_trimming) for one label text.

    A label cell that says 'Label' is a repeated header line (decision 16).
    Anything else is looked up in config.yaml. Unknown labels are reported,
    not stopped on, so this check always finishes.
    """
    if label_like(label_text):
        return ROLE_HEADER, False
    role, trimmed = resolve_label(label_text, roles)
    if role is None:
        return UNKNOWN, False
    return role, trimmed


def phase3_rows(inventory, key):
    """Row count that Phase 3 saved for this file, or None if it is not there."""
    row = inventory.get(key)
    if row is None or "rows_read" not in row:
        return None
    try:
        return int(str(row["rows_read"]).replace(",", "").strip())
    except ValueError:
        return None


# ----------------------------------------------------------------
# Counting one file
# ----------------------------------------------------------------

def count_file(path, file_key, dataset):
    """Count the Label text in every record of ONE raw file. Read-only.

    The label text is kept exactly as written (spaces included). Roles are
    added later from config.yaml, so saved counts never need redoing when
    config.yaml changes.
    """
    started = time.time()
    stat = path.stat()
    result = {
        "file": file_key, "dataset": dataset, "script_version": SCRIPT_VERSION,
        "size_bytes": stat.st_size, "modified_unix": stat.st_mtime,
        "status": "failed", "detail": "", "records": 0,
        "blank_rows": 0, "malformed_rows": 0, "csv_error_rows": 0,
        "label_counts": {}, "seconds": 0.0,
    }
    counts = Counter()
    try:
        with path.open("rb") as handle:
            lines = RawLines(handle, file_key, dataset, errors=[])
            reader = csv.reader(lines)
            header = next(reader)                 # the first line is the header
            positions = find_label_columns(header)
            if len(positions) != 1:
                raise ValueError("expected exactly one Label column, found "
                                 + str(len(positions)))
            label_pos = positions[0]
            width = len(header)

            streak = 0
            while True:
                try:
                    record = next(reader)
                except StopIteration:
                    break
                except csv.Error:
                    result["csv_error_rows"] += 1
                    streak += 1
                    if streak > MAX_BAD_LINE_STREAK:
                        raise ValueError("more than 100 unreadable lines in a row")
                    continue
                streak = 0

                if len(record) == 0:
                    result["blank_rows"] += 1
                    continue
                if len(record) != width:
                    result["malformed_rows"] += 1
                    continue

                result["records"] += 1
                counts[record[label_pos]] += 1
                if result["records"] % PROGRESS_EVERY == 0:
                    print("      ... " + fmt(result["records"]) + " rows so far")

        result["label_counts"] = dict(counts)
        result["status"] = "ok"
    except StopIteration:
        result["detail"] = "the file is empty (no header line)"
    except Exception as problem:
        result["detail"] = str(problem)[:200]
    result["seconds"] = round(time.time() - started, 1)
    return result


# ----------------------------------------------------------------
# Saved results (checkpoints)
# ----------------------------------------------------------------

def checkpoint_path(results_dir, key):
    """Where the saved counts for one raw file are kept."""
    return results_dir / CHECKPOINT_FOLDER / (key.replace("/", "__") + ".json")


def load_checkpoint(results_dir, key, path):
    """Saved counts, used only if the raw file is unchanged and this script version matches."""
    saved_path = checkpoint_path(results_dir, key)
    if not saved_path.exists():
        return None
    try:
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        stat = path.stat()
    except (OSError, ValueError):
        return None   # a damaged save is simply read again
    same = (saved.get("size_bytes") == stat.st_size
            and saved.get("modified_unix") == stat.st_mtime
            and saved.get("script_version") == SCRIPT_VERSION)
    if same and saved.get("status") == "ok":
        return saved
    return None


def save_checkpoint(results_dir, result):
    """Save one finished file, so an interrupted run can skip it next time."""
    path = checkpoint_path(results_dir, result["file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------
# Reports
# ----------------------------------------------------------------

def label_rows(per_file, roles):
    """One row per file and label, for label_by_file.csv."""
    rows = []
    for result in per_file:
        counts = result["label_counts"]
        total = sum(counts.values())
        for label_text, rows_count in sorted(counts.items(), key=lambda pair: -pair[1]):
            role, trimmed = role_of(label_text, roles)
            rows.append({
                "file": result["file"],
                "dataset": result["dataset"],
                "label_as_written": ascii(label_text),
                "role": role,
                "matched_after_trimming": "yes" if trimmed else "no",
                "rows": rows_count,
                "share_of_file": round(rows_count / total, 6) if total else "",
            })
    return rows


def write_label_csv(path, rows):
    """Write label_by_file.csv (UTF-8 with a BOM, so Excel opens it cleanly)."""
    columns = ["file", "dataset", "label_as_written", "role",
               "matched_after_trimming", "rows", "share_of_file"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(per_file, inventory, roles):
    """The text of label_check_summary.txt."""
    lines = []
    add = lines.append
    ok_files = [r for r in per_file if r["status"] == "ok"]

    add("LABEL CHECK: which labels are in which raw file (observation O8)")
    add("=" * 72)
    add("Read-only. The raw CSV files were not changed and nothing was removed.")
    add("Labels are shown as written in the file. ascii() makes hidden spaces and")
    add("odd characters visible, so 'DDoS ' shows its trailing space.")
    add("")

    # 1. One block per file
    add("1. EACH FILE")
    files_with_several = 0
    for result in per_file:
        add("")
        add(result["file"] + "   (" + result["dataset"] + ")   status: " + result["status"])
        if result["status"] != "ok":
            add("    NOT COUNTED: " + result["detail"])
            continue

        counts = result["label_counts"]
        total = sum(counts.values())
        expected = phase3_rows(inventory, result["file"])
        if expected is None:
            same = "Phase 3 row count not available"
        elif expected == total:
            same = "same as Phase 3: yes"
        else:
            same = "same as Phase 3: NO (Phase 3 has " + fmt(expected) + ")"
        add("    rows counted: " + fmt(total) + "   " + same)

        left_out = [name + " " + fmt(result[field]) for field, name in
                    [("blank_rows", "blank lines"),
                     ("malformed_rows", "wrong field count"),
                     ("csv_error_rows", "unreadable lines")]
                    if result[field]]
        if left_out:
            add("    left out: " + ", ".join(left_out))

        if not counts:
            add("    no labelled rows")
            continue
        ranked = sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))
        if len(ranked) > 1:
            files_with_several += 1
        top_text, top_rows = ranked[0]
        add("    distinct labels: " + str(len(ranked)) + "   most common: "
            + ascii(top_text) + " (" + pct(top_rows, total) + ")")
        for label_text, rows_count in ranked:
            role, trimmed = role_of(label_text, roles)
            note = "  [matched after trimming spaces]" if trimmed else ""
            add("      " + ascii(label_text).ljust(40) + fmt(rows_count).rjust(14)
                + "  " + pct(rows_count, total).rjust(8) + "  " + role + note)

    # 2. Each label across all files
    by_label = {}
    for result in ok_files:
        for label_text, rows_count in result["label_counts"].items():
            entry = by_label.setdefault(label_text, {"rows": 0, "files": 0})
            entry["rows"] += rows_count
            entry["files"] += 1

    add("")
    add("2. EACH LABEL ACROSS ALL FILES")
    add("   (files = how many of the " + str(len(per_file)) + " files contain this label)")
    for label_text, entry in sorted(
            by_label.items(),
            key=lambda pair: (role_of(pair[0], roles)[0], -pair[1]["rows"], pair[0])):
        role, _ = role_of(label_text, roles)
        add("    " + ascii(label_text).ljust(40) + fmt(entry["rows"]).rjust(14)
            + "   in " + str(entry["files"]).rjust(2) + " file(s)   " + role)

    # 3. Checks against the Stage A totals
    add("")
    add("3. CHECKS")
    add("    files counted: " + str(len(ok_files)) + " of " + str(len(per_file)))
    differs = [r["file"] for r in ok_files
               if phase3_rows(inventory, r["file"]) not in (None, r["records"])]
    add("    files whose row count differs from Phase 3: "
        + ("none" if not differs else str(len(differs)) + "  " + ", ".join(differs)))
    add("    files with more than one label: " + str(files_with_several))

    add("")
    add("    Dataset totals (Stage A expects):")
    for dataset in DATASET_ORDER:
        total = sum(r["records"] for r in ok_files if r["dataset"] == dataset)
        expected = EXPECTED_ROWS[dataset]
        verdict = "OK" if total == expected else "DIFFERENT"
        add("      " + dataset.ljust(12) + fmt(total).rjust(14)
            + "   expected " + fmt(expected).rjust(14) + "   " + verdict)

    role_totals = Counter()
    for label_text, entry in by_label.items():
        role, _ = role_of(label_text, roles)
        role_totals[role] += entry["rows"]
    add("")
    add("    Role totals (Stage A expects):")
    for role, expected in EXPECTED_ROLE_ROWS.items():
        total = role_totals.get(role, 0)
        verdict = "OK" if total == expected else "DIFFERENT"
        add("      " + role.ljust(18) + fmt(total).rjust(14)
            + "   expected " + fmt(expected).rjust(14) + "   " + verdict)

    unknown = sorted(ascii(t) for t in by_label if role_of(t, roles)[0] == UNKNOWN)
    add("")
    add("    Labels not in config.yaml: " + (", ".join(unknown) if unknown else "none"))

    # 4. How to read it
    add("")
    add("4. HOW TO READ THIS")
    add("    Compare each file's labels with its file name (section 1).")
    add("    A file that holds labels from another attack is the mismatch in observation O8.")
    add("    This check changes nothing. It only records what the files contain.")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------
# Main run
# ----------------------------------------------------------------

def run(args):
    """Returns the exit code: 0 finished, 1 setup problem, 2 a file could not be read."""
    raw_root = Path(args.raw_root)
    results = Path(args.results)

    if not raw_root.is_dir():
        print("ERROR: raw data folder not found: " + str(raw_root))
        return 1
    if raw_root.resolve() == results.resolve() or raw_root.resolve() in results.resolve().parents:
        print("ERROR: the results folder must not be inside the raw data folder.")
        return 1

    found = discover_files(raw_root)
    check_discovery(found, skip_check=False)     # stops with a message if folders are wrong

    settings, _ = load_config(Path(args.config))
    roles = build_label_roles(settings)
    try:
        inventory = read_inventory(Path(args.inventory))
    except FileNotFoundError as problem:
        print("ERROR: " + str(problem))
        return 1

    results.mkdir(parents=True, exist_ok=True)
    total_files = len(found)
    print("Label check. Raw folder: " + str(raw_root))
    print("Results will be written to: " + str(results))
    print("Files to read: " + str(total_files) + ".  Every row is read once, so this takes a while.")

    per_file = []
    for number, item in enumerate(found, 1):
        key = item["key"]
        dataset = dataset_name(item["group"])
        prefix = "[" + str(number) + "/" + str(total_files) + "] " + key

        saved = None if args.fresh else load_checkpoint(results, key, item["path"])
        if saved is not None:
            print(prefix + " - using saved result (add --fresh to read it again)")
            result = saved
        else:
            print(prefix + " - reading ...")
            result = count_file(item["path"], key, dataset)
            print("    rows=" + fmt(result["records"]) + "  status=" + result["status"]
                  + "  seconds=" + str(result["seconds"]))
            if result["status"] == "ok":
                save_checkpoint(results, result)
            else:
                print("    problem: " + result["detail"])
        per_file.append(result)

    write_label_csv(results / "label_by_file.csv", label_rows(per_file, roles))
    text = build_summary(per_file, inventory, roles)
    (results / "label_check_summary.txt").write_text(text, encoding="utf-8")

    print("")
    print(text)
    print("Files written to: " + str(results))
    failed = [r for r in per_file if r["status"] != "ok"]
    return 2 if failed else 0


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read-only: which labels are in which raw CSV file (observation O8).")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT),
                        help="the raw data folder (default: data\\raw)")
    parser.add_argument("--inventory", default=str(DEFAULT_INVENTORY),
                        help="the Phase 3 per_file_checks.csv file")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="config.yaml (for the label roles)")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS),
                        help="where to write the results (default: results\\label_check)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore saved results and read every file again")
    return parser.parse_args()


def main():
    sys.exit(run(parse_args()))


if __name__ == "__main__":
    main()
