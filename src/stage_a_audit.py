"""
stage_a_audit.py - Stage A: audit of the raw data, before any cleaning. READ-ONLY.

What this script does, in plain words
-------------------------------------
1. Checks the folder layout (approved decision L) and the 36 raw CSV files
   against the Phase 3 results: file size, SHA-256 fingerprint and row count.
2. Reads every file ONE time, in chunks of 200,000 records, with the same
   reader that Phase 1 and Phase 3 used.
3. Counts what the approved rules WOULD remove. Nothing is removed:
     * repeated header rows (decision 16)         - 59 expected
     * negative Flow Duration in benign rows (17)  - 129 expected
4. Gives every label a role from config.yaml: benign, DDoS (positive) or
   excluded attack (decision 1). An unknown label stops the run.
5. Counts NaN (empty cells included), +inf and -inf (-inf is counted too)
   for every column.
6. Looks at three open questions:
     * the repeated 'Fwd Header Length' column in CICIDS2017 (approval G)
     * the unnamed index column in CICDDoS2019 (approval E, observation O6)
     * SimillarHTTP values in CICDDoS2019 (approval B)
7. Lists constant columns (approval F). Nothing is dropped.
8. Compares its totals with the totals from Phase 1 and Phase 3.

Outputs go to results/stage_a/ (see the summary file for a list).
The raw CSV files are opened in read-only binary mode and are never changed.
Stage A does NOT clean, drop, fill, scale, sample, split or train anything.
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# Stop Python from writing __pycache__ into the src folder.
sys.dont_write_bytecode = True

# The same raw-file reader as Phase 1 and Phase 3, so every phase reads the
# raw files in exactly the same way. This file must stay in src/ beside it.
from profile_full import (
    CHECKPOINT_FOLDER,
    CHUNK_SIZE,
    DEFAULT_RAW_ROOT,
    EXCERPT_LENGTH,
    MISSING_TEXT,
    NEG_INF_TEXT,
    POS_INF_TEXT,
    PROJECT_ROOT,
    RawLines,
    dataset_name,
    discover_files,
    find_label_columns,
    make_error,
    write_csv,
)

try:
    import yaml
except ImportError:
    print("ERROR: the 'yaml' package is not installed.")
    print("In VS Code's PowerShell terminal, run:   python -m pip install pyyaml")
    sys.exit(1)


# ----------------------------------------------------------------
# Settings
# ----------------------------------------------------------------

SCRIPT_VERSION = "1"                  # change if the meaning of a saved count changes
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_INVENTORY = PROJECT_ROOT / "results" / "phase3" / "per_file_checks.csv"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "stage_a"

DATASET_ORDER = ["CICIDS2017", "CICIDS2018", "CICDDoS2019"]
EXPECTED_FILE_COUNT = 36

# The approved folder layout (decision L): folder, sub-folder, number of CSV files.
LAYOUT = [
    ("cicids2017", "", 8),
    ("cicids2018", "", 10),
    ("cicddos2019", "01-12", 11),
    ("cicddos2019", "03-11", 7),
]

# Totals from Phase 1 and Phase 3. Stage A must reproduce them exactly.
# Row totals include the repeated header rows, as in Phase 1.
EXPECTED_ROWS = {"CICIDS2017": 2830743, "CICIDS2018": 16233002, "CICDDoS2019": 70427637}
EXPECTED_ROLE_ROWS = {"benign": 15871633, "positive_ddos": 71705769,
                      "excluded_attacks": 1913921, "header_copy": 59}
EXPECTED_NEGATIVE_BENIGN = {"CICIDS2017": 115, "CICIDS2018": 14, "CICDDoS2019": 0}

ROLE_BENIGN = "benign"
ROLE_DDOS = "positive_ddos"
ROLE_EXCLUDED = "excluded_attacks"
ROLE_HEADER = "header_copy"

MAX_LOG_ROWS = 200_000          # safety limit for removed_rows_log.csv
MAX_ERRORS_PER_FILE = 1_000     # safety limit for scan_errors.csv, per file
MAX_SIMHTTP_VALUES = 5_000      # safety limit on distinct SimillarHTTP values per file
MAX_EXAMPLES = 5                # example rows kept for each duplicate-column problem


class UnknownLabel(Exception):
    """A label that is not listed in config.yaml. Stage A stops when it finds one."""

    def __init__(self, label, line_no):
        super().__init__("unknown label " + ascii(label) + " at line " + str(line_no))
        self.label = label
        self.line_no = line_no


class Findings:
    """Collects the FAIL, REVIEW and note lines that go into the summary.

    FAIL   = a check that must pass before Stage B. Stage A reports it and stops.
    REVIEW = something you must look at and approve. Nothing is changed for it.
    NOTE   = a fact for the record.
    """

    def __init__(self):
        self.fails = []
        self.reviews = []
        self.notes = []

    def fail(self, text):
        self.fails.append(text)

    def review(self, text):
        self.reviews.append(text)

    def note(self, text):
        self.notes.append(text)


# ----------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------

def yes_no(flag):
    return "yes" if flag else "no"


def fmt(number):
    """1234567 -> '1,234,567'."""
    return format(int(number), ",")


def share(part, whole):
    """A fraction rounded to six decimals, or blank if the whole is zero."""
    return round(part / whole, 6) if whole else ""


def label_like(text):
    """True for a cell that says Label (any capitals, any spaces at the ends)."""
    return text.strip().lower() == "label"


def folder_of(key):
    """'cicddos2019/01-12/Syn.csv' -> ('cicddos2019', '01-12').

    A file placed directly in a group folder gives ('cicids2017', '').
    """
    parts = key.split("/")
    group = parts[0] if len(parts) >= 2 else "(top level)"
    folder = parts[1] if len(parts) >= 3 else ""
    return group, folder


# ----------------------------------------------------------------
# Settings and inventory
# ----------------------------------------------------------------

def load_config(path):
    """Read config.yaml. Returns the settings and the SHA-256 of the file."""
    raw = path.read_bytes()
    settings = yaml.safe_load(raw.decode("utf-8"))
    return settings, hashlib.sha256(raw).hexdigest()


def build_label_roles(settings):
    """Map each label text in config.yaml to its role. A label listed twice is an error."""
    roles = {}
    for section, role in [("benign", ROLE_BENIGN),
                          ("positive_ddos", ROLE_DDOS),
                          ("excluded_attacks", ROLE_EXCLUDED)]:
        for name in settings["labels"][section]:
            if name in roles:
                raise ValueError("label listed twice in config.yaml: " + ascii(name))
            roles[name] = role
    return roles


def resolve_label(raw, roles):
    """Return (role, matched_after_trimming). The role is None if the label is unknown.

    The exact text is tried first. Then the spaces at the ends are removed and
    the text is tried again. Matches after trimming are reported in the summary.
    """
    if raw in roles:
        return roles[raw], False
    trimmed = raw.strip()
    if trimmed in roles:
        return roles[trimmed], True
    return None, False


def read_inventory(path):
    """The 36 files that Phase 3 checked, with the fingerprints and row counts it saved."""
    if not path.exists():
        raise FileNotFoundError("Phase 3 results not found: " + str(path)
                                + "  (run check_flow_rates.py first, or use --inventory)")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    inventory = {}
    for row in rows:
        key = row["file"].strip().strip('"')
        if key in inventory:
            raise ValueError("file listed twice in the Phase 3 results: " + key)
        inventory[key] = row
    return inventory


def check_layout(inventory_keys, disk_keys, findings):
    """Compare the folders on disk with the approved layout (decision L).

    Returns one row per folder for the summary.
    """
    approved = {(group, folder): count for group, folder, count in LAYOUT}
    on_disk = Counter(folder_of(key) for key in disk_keys)
    listed = Counter(folder_of(key) for key in inventory_keys)
    rows = []
    for group, folder in sorted(set(approved) | set(on_disk) | set(listed)):
        expected = approved.get((group, folder), 0)
        found = on_disk.get((group, folder), 0)
        in_list = listed.get((group, folder), 0)
        where = (group + "/" + folder).rstrip("/")
        if in_list != expected or found < expected:
            status = "FAIL"
            findings.fail("folder " + where + ": expected " + str(expected)
                          + " CSV files, found " + str(found) + " on disk, "
                          + str(in_list) + " in the Phase 3 list")
        elif found > expected:
            status = "REVIEW"
            findings.review("folder " + where + ": " + str(found - expected)
                            + " more CSV file(s) than the approved layout")
        else:
            status = "OK"
        rows.append({"folder": where, "approved_files": expected,
                     "found_on_disk": found, "in_phase3_list": in_list, "status": status})
    return rows


# ----------------------------------------------------------------
# Cell classes (same text rules as Phase 1 and Phase 3)
# ----------------------------------------------------------------

def classify_cells(values):
    """Sort every cell of one column into a class. Returns a dictionary of arrays.

    Each cell is in exactly one class, checked in this order:
      missing   - empty, NaN, na, null or none (the same list as Phase 1)
      plus_inf  - +inf (text 'inf', '+inf', 'infinity', or a number that is +infinity)
      minus_inf - -inf (text '-inf', '-infinity', or a number that is -infinity)
      finite    - a number that is not infinite
      text      - anything else (for example a repeated header word)
    """
    stripped = values.str.strip()
    lowered = stripped.str.lower()
    number = pd.to_numeric(stripped, errors="coerce")
    missing = lowered.isin(MISSING_TEXT).to_numpy()
    plus = (lowered.isin(POS_INF_TEXT) | (number == np.inf)).to_numpy() & ~missing
    minus = (lowered.isin(NEG_INF_TEXT) | (number == -np.inf)).to_numpy() & ~missing
    value = number.to_numpy(dtype=float)
    finite = np.isfinite(value) & ~missing & ~plus & ~minus
    text = ~(missing | plus | minus | finite)
    return {"stripped": stripped.to_numpy(), "number": value, "missing": missing,
            "plus_inf": plus, "minus_inf": minus, "finite": finite, "text": text}


def negative_mask(cls):
    """True where a finite number is below zero."""
    safe = np.where(cls["finite"], cls["number"], 0.0)
    return cls["finite"] & (safe < 0)


def column_keys(header):
    """Give each column a key that is the same in every file of a dataset.

    The key is the name in lower case with spaces at the ends removed. A name
    that appears again gets ' (copy 2)' and so on, so both 'Fwd Header Length'
    columns stay apart. Returns (keys, display names, duplicate pairs).
    Each pair is (key of the later copy, first position, later position), 0-based.
    """
    keys, names, pairs = [], [], []
    first_position = {}
    seen = Counter()
    for position, raw in enumerate(header):
        base = raw.strip().lower()
        seen[base] += 1
        key = base if seen[base] == 1 else base + " (copy " + str(seen[base]) + ")"
        keys.append(key)
        names.append(raw.strip() or "(no name)")
        if base in first_position:
            pairs.append((key, first_position[base], position))
        else:
            first_position[base] = position
    return keys, names, pairs


def find_one(header, wanted):
    """0-based position of the one column with this name, or None. Two matches is an error."""
    found = [p for p, name in enumerate(header) if name.strip().lower() == wanted]
    if len(found) > 1:
        raise ValueError("column '" + wanted + "' appears " + str(len(found)) + " times")
    return found[0] if found else None


def new_column_stats(name):
    """Empty counters for one column (cleaned rows only)."""
    return {"name": name, "missing": 0, "plus_inf": 0, "minus_inf": 0, "text": 0,
            "finite": 0, "min": None, "max": None, "text_examples": []}


# ----------------------------------------------------------------
# Reading records (same rules as Phase 1 and Phase 3)
# ----------------------------------------------------------------

def note_problem(errors, counts, item):
    """Keep a short list of problem lines (capped), and count the ones that are not listed."""
    if len(errors) < MAX_ERRORS_PER_FILE:
        errors.append(item)
    else:
        counts["errors_not_listed"] += 1


def iter_numbered_records(reader, column_count, errors, file_key, dataset, counts):
    """Yield (record, physical line number) for each good record.

    Blank lines, lines with the wrong number of fields and unreadable lines
    are counted and listed. None are dropped silently.
    """
    bad_line_streak = 0
    while True:
        try:
            record = next(reader)
        except StopIteration:
            return
        except csv.Error as problem:
            counts["records"] += 1
            counts["csv_error_rows"] += 1
            note_problem(errors, counts, make_error(file_key, dataset, reader.line_num,
                                                    "csv parse error", problem))
            bad_line_streak += 1
            if bad_line_streak > 100:
                raise ValueError("more than 100 unreadable lines in a row")
            continue
        bad_line_streak = 0
        counts["records"] += 1

        if len(record) == 0:
            counts["blank_rows"] += 1
            note_problem(errors, counts, make_error(file_key, dataset, reader.line_num,
                                                    "blank line", "line has no text"))
            continue
        if len(record) != column_count:
            counts["malformed_rows"] += 1
            note_problem(errors, counts, make_error(
                file_key, dataset, reader.line_num, "wrong number of fields",
                str(len(record)) + " fields, header has " + str(column_count)))
            continue
        yield record, reader.line_num


# ----------------------------------------------------------------
# Counting one chunk of records
# ----------------------------------------------------------------

def new_file_state(keys, names, column_count):
    """Empty counters for one raw file. Everything here can be saved as JSON."""
    return {
        "rows_read": 0,
        "header_copies": 0,
        "header_copy_reasons": {},
        "label_counts": {},
        "removed_rows": [],
        "removed_overflow": False,
        "nonfinite": [[0, 0, 0] for _ in range(column_count)],   # nan/empty, +inf, -inf
        "columns": {key: new_column_stats(name) for key, name in zip(keys, names)},
        "simhttp": {},
        "simhttp_overflow": False,
        "index": {"checked": 0, "equal_0based": 0, "equal_1based": 0,
                  "not_a_finite_number": 0, "first_value": None, "last_value": None},
        "duplicates": {},
    }


def label_entry(st, label, role):
    """The counter block for one label text in this file (created on first use)."""
    entry = st["label_counts"].get(label)
    if entry is None:
        entry = {"role": role, "rows": 0, "negative": 0, "removed": 0,
                 "kept": 0, "trimmed": False}
        st["label_counts"][label] = entry
    return entry


def note_removed(st, line_no, action, reason, label, duration_text):
    """Write one row to the removed-rows log (capped)."""
    if len(st["removed_rows"]) >= MAX_LOG_ROWS:
        st["removed_overflow"] = True
        return
    st["removed_rows"].append({
        "physical_line": int(line_no), "action": action, "reason": reason,
        "label": str(label), "flow_duration_text": str(duration_text)[:EXCERPT_LENGTH],
    })


def add_clean_counts(stats, cls, kept):
    """Add one chunk's counts for the cleaned rows only."""
    stats["missing"] += int((cls["missing"] & kept).sum())
    stats["plus_inf"] += int((cls["plus_inf"] & kept).sum())
    stats["minus_inf"] += int((cls["minus_inf"] & kept).sum())
    stats["text"] += int((cls["text"] & kept).sum())
    finite = cls["finite"] & kept
    stats["finite"] += int(finite.sum())
    if finite.any():
        low = float(cls["number"][finite].min())
        high = float(cls["number"][finite].max())
        stats["min"] = low if stats["min"] is None else min(stats["min"], low)
        stats["max"] = high if stats["max"] is None else max(stats["max"], high)
    text_rows = cls["text"] & kept
    if text_rows.any() and len(stats["text_examples"]) < 3:
        for value in cls["stripped"][text_rows][:50]:
            value = str(value)[:EXCERPT_LENGTH]
            if value not in stats["text_examples"]:
                stats["text_examples"].append(value)
            if len(stats["text_examples"]) >= 3:
                break


def add_index_counts(index, cls, base, n, check, first_text, last_text):
    """Check whether the unnamed first column holds the row number of each record.

    base is the record number of the first row in this chunk (counted from 0).
    check marks the rows that are not repeated header rows.
    """
    expected = base + np.arange(n)
    index["checked"] += int(check.sum())
    index["equal_0based"] += int((check & cls["finite"] & (cls["number"] == expected)).sum())
    index["equal_1based"] += int((check & cls["finite"] & (cls["number"] == expected + 1)).sum())
    index["not_a_finite_number"] += int((check & ~cls["finite"]).sum())
    if index["first_value"] is None:
        index["first_value"] = str(first_text)[:EXCERPT_LENGTH]
    index["last_value"] = str(last_text)[:EXCERPT_LENGTH]


def add_simhttp_counts(st, values):
    """Count each distinct SimillarHTTP value in the cleaned rows (capped)."""
    counter = st["simhttp"]
    for value, count in Counter(values.tolist()).items():
        if value not in counter and len(counter) >= MAX_SIMHTTP_VALUES:
            st["simhttp_overflow"] = True
            continue
        counter[value] = counter.get(value, 0) + count


def add_duplicate_counts(st, dkey, first_cells, later_cells, header_copy, lines):
    """Compare two columns with the same name, row by row (all data rows, not header copies)."""
    a = pd.Series(first_cells, dtype=object).str.strip().to_numpy()
    b = pd.Series(later_cells, dtype=object).str.strip().to_numpy()
    check = ~header_copy
    same_text = check & (a == b)
    na = pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(dtype=float)
    nb = pd.to_numeric(pd.Series(b), errors="coerce").to_numpy(dtype=float)
    same_number = check & ~np.isnan(na) & (na == nb)
    numbers_only = check & ~same_text & same_number
    different = check & ~same_text & ~same_number
    entry = st["duplicates"].setdefault(dkey, {
        "rows": 0, "identical_text": 0, "numbers_equal_text_differs": 0,
        "different": 0, "examples": []})
    entry["rows"] += int(check.sum())
    entry["identical_text"] += int(same_text.sum())
    entry["numbers_equal_text_differs"] += int(numbers_only.sum())
    entry["different"] += int(different.sum())
    room = MAX_EXAMPLES - len(entry["examples"])
    for i in np.flatnonzero(different)[:room]:
        entry["examples"].append([int(lines[i]), str(a[i])[:EXCERPT_LENGTH],
                                  str(b[i])[:EXCERPT_LENGTH]])


def process_batch(batch, batch_lines, ctx, st):
    """Count one chunk of records (up to 200,000). Nothing is changed or removed here."""
    n = len(batch)
    base = st["rows_read"]                         # record number of the first row in this chunk
    columns = list(zip(*batch))                    # one tuple of text cells per column
    header = ctx["header"]
    roles = ctx["roles"]

    # 1. Repeated header rows. Same rule as Phase 1.
    label_cells = pd.Series(columns[ctx["label_pos"]], dtype=object)
    exact = np.fromiter((record == header for record in batch), dtype=bool, count=n)
    header_copy = exact | label_cells.str.strip().str.lower().eq("label").to_numpy()
    raw_labels = label_cells.to_numpy()

    # 2. Role of each label, from config.yaml. An unknown label stops the run.
    role_of = {}
    for value in pd.unique(label_cells[~header_copy]):
        role, trimmed = resolve_label(value, roles)
        if role is None:
            first = int(np.flatnonzero((raw_labels == value) & ~header_copy)[0])
            raise UnknownLabel(value, batch_lines[first])
        role_of[value] = (role, trimmed)
        if trimmed:
            label_entry(st, value, role)["trimmed"] = True
    row_roles = np.array([ROLE_HEADER if hc else role_of[v][0]
                          for v, hc in zip(raw_labels, header_copy)], dtype=object)

    # 3. Negative Flow Duration (finite numbers below zero).
    duration_cells = columns[ctx["duration_pos"]]
    negative = negative_mask(classify_cells(pd.Series(duration_cells, dtype=object)))

    is_benign = row_roles == ROLE_BENIGN
    is_ddos = row_roles == ROLE_DDOS
    removed_negative = is_benign & negative          # decision 17
    flagged_negative = is_ddos & negative            # no approved rule: kept and flagged
    removed = header_copy | removed_negative
    kept = (is_benign | is_ddos) & ~removed_negative  # binary-task rows after cleaning

    # 4. Counts per label.
    table = pd.DataFrame({"label": raw_labels, "negative": negative,
                          "removed": removed, "kept": kept})
    sums = table.groupby("label", sort=False)[["negative", "removed", "kept"]].sum()
    sizes = table.groupby("label", sort=False).size()
    for label, size in sizes.items():
        role = ROLE_HEADER if label_like(label) else role_of[label][0]
        entry = label_entry(st, label, role)
        entry["rows"] += int(size)
        entry["negative"] += int(sums.at[label, "negative"])
        entry["removed"] += int(sums.at[label, "removed"])
        entry["kept"] += int(sums.at[label, "kept"])

    # 5. Rows that are removed or flagged, for the log.
    st["header_copies"] += int(header_copy.sum())
    for i in np.flatnonzero(header_copy):
        reason = "exact copy of the header" if exact[i] else "Label cell says Label"
        st["header_copy_reasons"][reason] = st["header_copy_reasons"].get(reason, 0) + 1
        note_removed(st, batch_lines[i], "removed (decision 16)", reason,
                     raw_labels[i], duration_cells[i])
    for i in np.flatnonzero(removed_negative):
        note_removed(st, batch_lines[i], "removed (decision 17)",
                     "negative Flow Duration in a benign row", raw_labels[i], duration_cells[i])
    for i in np.flatnonzero(flagged_negative):
        note_removed(st, batch_lines[i], "KEPT - needs review",
                     "negative Flow Duration in a DDoS row (no approved rule)",
                     raw_labels[i], duration_cells[i])

    # 6. Every column: NaN/empty, +inf, -inf, text and numbers.
    for position in range(len(columns)):
        cells = pd.Series(columns[position], dtype=object)
        cls = classify_cells(cells)
        totals = st["nonfinite"][position]
        totals[0] += int(cls["missing"].sum())
        totals[1] += int(cls["plus_inf"].sum())
        totals[2] += int(cls["minus_inf"].sum())
        add_clean_counts(st["columns"][ctx["keys"][position]], cls, kept)
        if position == ctx["index_pos"]:
            add_index_counts(st["index"], cls, base, n, ~header_copy,
                             cls["stripped"][0], cls["stripped"][-1])
        if position == ctx["simhttp_pos"]:
            add_simhttp_counts(st, cls["stripped"][kept])

    # 7. Repeated column names (for example the two 'Fwd Header Length' columns).
    for dkey, first, later in ctx["pairs"]:
        add_duplicate_counts(st, dkey, columns[first], columns[later], header_copy,
                             batch_lines)

    st["rows_read"] += n


# ----------------------------------------------------------------
# Reading one whole file
# ----------------------------------------------------------------

def scan_file(path, file_key, dataset, roles, chunk_size):
    """Read ONE raw CSV once, read-only. Returns a dictionary with everything counted."""
    started = time.time()
    stat = path.stat()
    result = {
        "file": file_key, "dataset": dataset, "script_version": SCRIPT_VERSION,
        "size_bytes": stat.st_size, "modified_unix": stat.st_mtime,
        "status": "failed", "failure_detail": "", "rows_read": 0,
        "errors": [], "unknown_label": None, "seconds": 0.0,
    }
    errors = result["errors"]
    counts = Counter()
    lines = None
    state = None
    try:
        with path.open("rb") as handle:
            lines = RawLines(handle, file_key, dataset, errors)
            reader = csv.reader(lines)
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError("the file is empty (no header line)")

            label_positions = find_label_columns(header)
            if len(label_positions) != 1:
                raise ValueError("expected exactly one Label column, found "
                                 + str(len(label_positions)))
            duration_pos = find_one(header, "flow duration")
            if duration_pos is None:
                raise ValueError("column 'Flow Duration' not found")
            keys, names, pairs = column_keys(header)
            simhttp_pos = find_one(header, "simillarhttp")
            index_pos = 0 if header[0].strip().lower() in ("", "unnamed: 0") else None

            ctx = {"header": header, "roles": roles,
                   "label_pos": label_positions[0], "duration_pos": duration_pos,
                   "keys": keys, "names": names, "pairs": pairs,
                   "index_pos": index_pos, "simhttp_pos": simhttp_pos}
            state = new_file_state(keys, names, len(header))
            if index_pos is None:
                state["index"] = None

            result.update({
                "header_raw": header,
                "header_norm": [h.strip().lower() for h in header],
                "column_keys": keys,
                "column_names": names,
                "label_column": label_positions[0] + 1,
                "duration_column": duration_pos + 1,
                "simhttp_column": None if simhttp_pos is None else simhttp_pos + 1,
                "duplicate_positions": {dkey: [first + 1, later + 1, names[later]]
                                        for dkey, first, later in pairs},
            })

            batch, batch_lines = [], []
            for record, line_no in iter_numbered_records(
                    reader, len(header), errors, file_key, dataset, counts):
                batch.append(record)
                batch_lines.append(line_no)
                if len(batch) >= chunk_size:
                    process_batch(batch, batch_lines, ctx, state)
                    batch, batch_lines = [], []
            if batch:
                process_batch(batch, batch_lines, ctx, state)

        result["sha256"] = lines.hasher.hexdigest()
        result["raw_line_count"] = lines.line_count
        result["bom_found"] = lines.bom_found
        # Every physical line is the header or one record (as in Phase 1 and Phase 3).
        result["lines_match"] = (1 + counts["records"] == lines.line_count)
        result["status"] = "ok"

    except UnknownLabel as problem:
        result["status"] = "stopped"
        result["failure_detail"] = str(problem)
        result["unknown_label"] = {"label": ascii(problem.label),
                                   "physical_line": problem.line_no}
    except Exception as problem:
        result["status"] = "failed"
        result["failure_detail"] = str(problem)[:EXCERPT_LENGTH]
        errors.append(make_error(file_key, dataset, 0, "file not finished", problem))

    if state is not None:
        result.update(state)
    result["records_after_header"] = counts["records"]
    result["blank_rows"] = counts["blank_rows"]
    result["malformed_rows"] = counts["malformed_rows"]
    result["csv_error_rows"] = counts["csv_error_rows"]
    result["errors_not_listed"] = counts["errors_not_listed"]
    result["seconds"] = round(time.time() - started, 1)
    return result


# ----------------------------------------------------------------
# Saved results (checkpoints)
# ----------------------------------------------------------------

def checkpoint_file(results_dir, key):
    """Where the saved result for one raw file is kept."""
    safe_name = key.replace("/", "__").replace("\\", "__")
    return results_dir / CHECKPOINT_FOLDER / (safe_name + ".json")


def load_checkpoint(results_dir, key, path, config_sha):
    """A saved result, used only if the raw file, config.yaml and this script are unchanged."""
    saved_path = checkpoint_file(results_dir, key)
    if not saved_path.exists():
        return None
    try:
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        stat = path.stat()
    except (OSError, ValueError):
        return None
    # The modified time must match exactly (JSON keeps a float without loss).
    same = (saved.get("size_bytes") == stat.st_size
            and saved.get("modified_unix") == stat.st_mtime
            and saved.get("config_sha256") == config_sha
            and saved.get("script_version") == SCRIPT_VERSION)
    if same and saved.get("status") == "ok":
        return saved
    return None


def save_checkpoint(results_dir, result):
    """Save one finished file, so an interrupted run can skip it next time."""
    path = checkpoint_file(results_dir, result["file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------
# Reports: one function per output file
# ----------------------------------------------------------------

def role_totals(label_counts):
    """Sum one file's label counts by role."""
    totals = {}
    for entry in label_counts.values():
        t = totals.setdefault(entry["role"], {"rows": 0, "negative": 0, "removed": 0, "kept": 0})
        for field in t:
            t[field] += entry[field]
    return totals


def reference_headers(ok_files):
    """The most common header in each dataset (the reference for the header check)."""
    refs = {}
    for dataset in DATASET_ORDER:
        headers = [tuple(r["header_norm"]) for r in ok_files if r["dataset"] == dataset]
        if not headers:
            continue
        counts = Counter(headers)
        best = None
        for header in headers:                       # first-seen header wins a tie
            if best is None or counts[header] > counts[best]:
                best = header
        refs[dataset] = best
    return refs


def folder_check_rows(inventory, disk_by_key, results, findings):
    """One row per expected file: size, fingerprint and row count against Phase 3 and Phase 1."""
    rows = []
    for key, inv in inventory.items():
        dataset = dataset_name(key.split("/")[0])
        result = results.get(key)
        row = {
            "dataset": dataset, "file": key,
            "found_on_disk": yes_no(key in disk_by_key),
            "size_phase3": inv.get("size_bytes", ""), "size_now": "", "size_matches": "",
            "sha256_phase3": inv.get("sha256_phase3", ""),
            "sha256_phase1": inv.get("sha256_phase1", ""),
            "sha256_now": "", "sha256_matches_phase3": "", "sha256_matches_phase1": "",
            "rows_phase3": inv.get("rows_read", ""), "rows_phase1": inv.get("parsed_rows_phase1", ""),
            "rows_now": "", "rows_matches_phase3": "", "rows_matches_phase1": "",
            "phase3_all_checks_passed": inv.get("all_checks_passed", ""),
            "status": "",
        }
        problems = []
        if key not in disk_by_key:
            problems.append("file not found")
        elif result is None:
            # The run stopped earlier. The stop itself is already one FAIL line.
            row["status"] = "not read (the run stopped earlier)"
            rows.append(row)
            continue
        elif result["status"] == "stopped":
            # This is the file that stopped the run. Its FAIL line is already listed.
            row["status"] = "stopped here (see the FAIL line about the run)"
            rows.append(row)
            continue
        elif result["status"] != "ok":
            problems.append("could not be read to the end")
        else:
            row["size_now"] = result["size_bytes"]
            row["size_matches"] = yes_no(str(inv.get("size_bytes", "")).strip()
                                         == str(result["size_bytes"]))
            now = result["sha256"]
            row["sha256_now"] = now
            row["sha256_matches_phase3"] = yes_no(now == inv.get("sha256_phase3", ""))
            p1_sha = inv.get("sha256_phase1", "")
            row["sha256_matches_phase1"] = yes_no(now == p1_sha) if p1_sha else "not available"
            row["rows_now"] = result["rows_read"]
            row["rows_matches_phase3"] = yes_no(str(result["rows_read"])
                                                == str(inv.get("rows_read", "")).strip())
            p1_rows = str(inv.get("parsed_rows_phase1", "")).strip()
            row["rows_matches_phase1"] = (yes_no(str(result["rows_read"]) == p1_rows)
                                          if p1_rows else "not available")
            if row["size_matches"] == "no":
                problems.append("size differs from Phase 3")
            if row["sha256_matches_phase3"] == "no":
                problems.append("fingerprint differs from Phase 3 (file changed?)")
            if row["sha256_matches_phase1"] == "no":
                problems.append("fingerprint differs from Phase 1")
            if row["rows_matches_phase3"] == "no":
                problems.append("row count differs from Phase 3")
            if row["rows_matches_phase1"] == "no":
                problems.append("row count differs from Phase 1")
            if not result["lines_match"]:
                problems.append("line count does not match the records read")
        row["status"] = "OK" if not problems else "FAIL: " + "; ".join(problems)
        for problem in problems:
            findings.fail(key + ": " + problem)
        rows.append(row)
    return rows


def file_count_rows(processed, refs, findings):
    """Counts for each file, with a check that the parts add up to the total."""
    rows = []
    for r in processed:
        if r["status"] != "ok":
            rows.append({"dataset": r["dataset"], "file": r["file"], "status": r["status"],
                         "rows_read": r.get("rows_read", 0)})
            continue
        totals = role_totals(r["label_counts"])

        def value(role, field):
            return totals.get(role, {}).get(field, 0)

        rows_all_roles = sum(t["rows"] for t in totals.values())
        rows_add_up = rows_all_roles == r["rows_read"]
        if not rows_add_up:
            findings.fail(r["file"] + ": the label counts do not add up to the rows read")

        nan_cells = sum(v[0] for v in r["nonfinite"])
        plus_cells = sum(v[1] for v in r["nonfinite"])
        minus_cells = sum(v[2] for v in r["nonfinite"])
        bad_bytes = sum(1 for e in r["errors"] if e["error_type"].startswith("bad bytes"))

        ref = refs.get(r["dataset"])
        norm = tuple(r["header_norm"])
        if norm == ref:
            header_status = "same as reference"
        elif ref is not None and sorted(norm) == sorted(ref):
            header_status = "same names, different order"
        else:
            header_status = "names differ"
        if header_status != "same as reference":
            findings.review(r["file"] + ": header " + header_status
                            + " (reference is the most common header in " + r["dataset"] + ")")
        ref_set, own_set = set(ref or ()), set(norm)
        missing_names = [n for n in (ref or ()) if n not in own_set]
        extra_names = [n for n in norm if n not in ref_set]

        if value(ROLE_DDOS, "negative"):
            findings.review(r["file"] + ": " + str(value(ROLE_DDOS, "negative"))
                            + " DDoS row(s) with a negative Flow Duration. No rule is approved "
                            + "for these, so they are kept and flagged (see removed_rows_log.csv)")
        if r["blank_rows"] or r["malformed_rows"] or r["csv_error_rows"]:
            findings.review(r["file"] + ": " + str(r["blank_rows"]) + " blank, "
                            + str(r["malformed_rows"]) + " wrong-length and "
                            + str(r["csv_error_rows"]) + " unreadable lines (see scan_errors.csv)")
        if r["removed_overflow"]:
            findings.review(r["file"] + ": more removed rows than the log can hold")

        rows.append({
            "dataset": r["dataset"], "file": r["file"], "status": "ok",
            "rows_read": r["rows_read"],
            "benign_rows": value(ROLE_BENIGN, "rows"),
            "ddos_rows": value(ROLE_DDOS, "rows"),
            "excluded_rows": value(ROLE_EXCLUDED, "rows"),
            "repeated_header_rows": value(ROLE_HEADER, "rows"),
            "rows_add_up": yes_no(rows_add_up),
            "benign_negative_removed": value(ROLE_BENIGN, "removed"),
            "ddos_negative_flagged": value(ROLE_DDOS, "negative"),
            "excluded_negative": value(ROLE_EXCLUDED, "negative"),
            "clean_binary_rows": sum(t["kept"] for t in totals.values()),
            "blank_rows": r["blank_rows"], "malformed_rows": r["malformed_rows"],
            "csv_error_rows": r["csv_error_rows"],
            "lines_match": yes_no(r["lines_match"]),
            "columns_in_header": len(r["header_raw"]),
            "header_vs_reference": header_status,
            "names_missing_vs_reference": "; ".join(missing_names[:10]),
            "names_extra_vs_reference": "; ".join(extra_names[:10]),
            "nan_or_empty_cells": nan_cells, "plus_inf_cells": plus_cells,
            "minus_inf_cells": minus_cells,
            "lines_with_bytes_not_utf8": bad_bytes,
            "bom_found": yes_no(r["bom_found"]),
            "seconds": r["seconds"],
        })
    return rows


def label_count_rows(ok_files):
    """Label counts per dataset (summed over files), with the role of each label."""
    agg = {}
    for r in ok_files:
        for label, entry in r["label_counts"].items():
            t = agg.setdefault((r["dataset"], label), {
                "role": entry["role"], "rows": 0, "negative": 0, "removed": 0,
                "kept": 0, "trimmed": False})
            for field in ("rows", "negative", "removed", "kept"):
                t[field] += entry[field]
            t["trimmed"] = t["trimmed"] or entry["trimmed"]
    rows = []
    for (dataset, label), t in sorted(agg.items(),
                                      key=lambda item: (DATASET_ORDER.index(item[0][0]), item[0][1])):
        rows.append({"dataset": dataset, "label": ascii(label), "role": t["role"],
                     "rows": t["rows"], "negative_duration_rows": t["negative"],
                     "removed_rows": t["removed"], "kept_rows": t["kept"],
                     "matched_after_trimming_spaces": yes_no(t["trimmed"])})
    return rows, agg


def removed_row_rows(processed):
    """One row for each removed or flagged row."""
    rows = []
    for r in processed:
        for item in r.get("removed_rows", []):
            rows.append({"dataset": r["dataset"], "file": r["file"],
                         "physical_line": item["physical_line"], "action": item["action"],
                         "reason": item["reason"], "label": ascii(item["label"]),
                         "flow_duration_text": ascii(item["flow_duration_text"])})
    return rows


def column_kind(total):
    if total["finite"] and total["text"]:
        return "mixed numbers and text"
    if total["text"]:
        return "text"
    if total["finite"]:
        return "numbers"
    return "empty or infinite only"


def column_summary_rows(ok_files, findings):
    """Each column, joined across the files of one dataset, over the cleaned rows only."""
    rows, constant_rows = [], []
    for dataset in DATASET_ORDER:
        files = [r for r in ok_files if r["dataset"] == dataset]
        if not files:
            continue
        order, names = [], {}
        for r in files:
            for key, name in zip(r["column_keys"], r["column_names"]):
                if key not in names:
                    names[key] = name
                    order.append(key)
        for key in order:
            present = [r for r in files if key in r["columns"]]
            total = {"missing": 0, "plus_inf": 0, "minus_inf": 0, "text": 0, "finite": 0}
            lows, highs, examples = [], [], []
            for r in present:
                stats = r["columns"][key]
                for field in total:
                    total[field] += stats[field]
                if stats["min"] is not None:
                    lows.append(stats["min"])
                    highs.append(stats["max"])
                for example in stats["text_examples"]:
                    if len(examples) < 3 and example not in examples:
                        examples.append(example)
            low = min(lows) if lows else None
            high = max(highs) if highs else None
            kind = column_kind(total)
            constant = kind == "numbers" and low == high
            if len(present) < len(files):
                findings.review("column " + ascii(names[key]) + " is in only "
                                + str(len(present)) + " of the " + str(len(files)) + " "
                                + dataset + " files")
            shown = names[key] + (" (second copy)" if " (copy " in key else "")
            rows.append({
                "dataset": dataset, "column_key": key, "column_name": shown,
                "files_with_column": len(present), "files_in_dataset": len(files),
                "nan_or_empty": total["missing"], "plus_inf": total["plus_inf"],
                "minus_inf": total["minus_inf"], "text_cells": total["text"],
                "numeric_cells": total["finite"],
                "min_numeric": "" if low is None else low,
                "max_numeric": "" if high is None else high,
                "kind": kind, "constant": yes_no(constant),
                "text_examples": ascii(" | ".join(examples)),
            })
            if constant or kind == "empty or infinite only":
                if constant:
                    note = "one numeric value on every cleaned row (nothing dropped; needs your approval, F)"
                else:
                    note = "no numeric values on the cleaned rows (nothing dropped; needs your approval, F)"
                constant_rows.append({
                    "dataset": dataset, "column_name": shown, "kind": kind,
                    "value": low if constant else "", "numeric_cells": total["finite"],
                    "nan_or_empty": total["missing"], "plus_inf": total["plus_inf"],
                    "minus_inf": total["minus_inf"], "note": note,
                })
    return rows, constant_rows


def nonfinite_rows(ok_files):
    """NaN/empty, +inf and -inf per column per file, for the cells that are not zero."""
    rows = []
    for r in ok_files:
        for position, (nan, plus, minus) in enumerate(r["nonfinite"]):
            if nan or plus or minus:
                rows.append({"dataset": r["dataset"], "file": r["file"],
                             "column_number": position + 1,
                             "column_name": r["column_names"][position],
                             "nan_or_empty_cells": nan, "plus_inf_cells": plus,
                             "minus_inf_cells": minus})
    return rows


def duplicate_rows(ok_files, findings):
    """Each repeated column name, with the row-by-row comparison of its copies."""
    agg, where = {}, {}
    for r in ok_files:
        for dkey, info in r.get("duplicate_positions", {}).items():
            where.setdefault((r["dataset"], dkey), info)
        for dkey, e in r.get("duplicates", {}).items():
            t = agg.setdefault((r["dataset"], dkey), {
                "rows": 0, "identical_text": 0, "numbers_equal_text_differs": 0,
                "different": 0, "examples": []})
            for field in ("rows", "identical_text", "numbers_equal_text_differs", "different"):
                t[field] += e[field]
            for example in e["examples"]:
                if len(t["examples"]) < MAX_EXAMPLES:
                    t["examples"].append(r["file"] + " line " + str(example[0]) + ": "
                                         + ascii(example[1]) + " vs " + ascii(example[2]))
    rows = []
    for (dataset, dkey), t in sorted(agg.items()):
        if t["different"] == 0 and t["numbers_equal_text_differs"] == 0:
            verdict = "IDENTICAL on every row"
        elif t["different"] == 0:
            verdict = "same numbers, but the text differs on some rows: REVIEW"
            findings.review(dataset + " " + dkey + ": same numbers, different text on "
                            + str(t["numbers_equal_text_differs"]) + " row(s)")
        else:
            verdict = "NOT identical: REVIEW before any copy is dropped"
            findings.review(dataset + " " + dkey + ": the two copies differ on "
                            + str(t["different"]) + " row(s)")
        info = where.get((dataset, dkey), ["", "", ""])
        rows.append({"dataset": dataset, "column_key": dkey, "column_name": info[2],
                     "column_numbers": str(info[0]) + " and " + str(info[1]),
                     "rows_compared": t["rows"], "identical_text": t["identical_text"],
                     "same_number_text_differs": t["numbers_equal_text_differs"],
                     "different": t["different"], "verdict": verdict,
                     "example_differences": " || ".join(t["examples"])})
    return rows


def index_verdict(ix):
    if ix["checked"] == 0:
        return "no data rows to check"
    if ix["equal_0based"] == ix["checked"]:
        return "equals the row number, counted from 0, on every row"
    if ix["equal_1based"] == ix["checked"]:
        return "equals the row number, counted from 1, on every row"
    return "DOES NOT equal the row number on every row: REVIEW"


def index_rows(ok_files, findings):
    """The unnamed first column, checked against the row number in each file."""
    rows = []
    for r in ok_files:
        ix = r.get("index")
        if ix is None:
            continue
        verdict = index_verdict(ix)
        if not verdict.startswith("equals"):
            if ix["checked"]:
                findings.review(r["file"] + ": unnamed first column " + verdict.lower()
                                + " (approval E: drop only after this is confirmed)")
        rows.append({"dataset": r["dataset"], "file": r["file"],
                     "first_header_name": ascii(r["header_raw"][0]),
                     "rows_checked": ix["checked"],
                     "equal_row_number_from_0": ix["equal_0based"],
                     "equal_row_number_from_1": ix["equal_1based"],
                     "not_a_finite_number": ix["not_a_finite_number"],
                     "first_value": ascii(ix["first_value"] or ""),
                     "last_value": ascii(ix["last_value"] or ""),
                     "verdict": verdict})
    return rows


def simhttp_category(value):
    """Put one SimillarHTTP value into a category. Returns (category, is_text)."""
    lowered = value.strip().lower()
    if lowered in MISSING_TEXT:
        return "missing (empty or NaN)", False
    if lowered in POS_INF_TEXT:
        return "+inf", False
    if lowered in NEG_INF_TEXT:
        return "-inf", False
    try:
        number = float(lowered)
    except ValueError:
        return "text", True
    if np.isinf(number):
        return ("+inf" if number > 0 else "-inf"), False
    if number == 0:
        return "zero (0 or 0.0)", False
    return "other number", False


def simhttp_rows(ok_files, findings):
    """SimillarHTTP: how many cleaned rows hold 0, another number, text or no value."""
    per_dataset = {}
    for r in ok_files:
        if r.get("simhttp_column") is None:
            continue
        counter = per_dataset.setdefault(r["dataset"], Counter())
        counter.update(r["simhttp"])
        if r.get("simhttp_overflow"):
            findings.review(r["dataset"] + ": too many distinct SimillarHTTP values to list all")
    rows = []
    for dataset in DATASET_ORDER:
        if dataset not in per_dataset:
            continue
        groups, texts = Counter(), Counter()
        for value, count in per_dataset[dataset].items():
            category, is_text = simhttp_category(value)
            groups[category] += count
            if is_text:
                texts[value] += count
        total = sum(groups.values())
        for category in ["zero (0 or 0.0)", "other number", "text",
                         "missing (empty or NaN)", "+inf", "-inf"]:
            rows.append({"dataset": dataset, "category": category, "value": "",
                         "rows": groups[category], "share_of_cleaned_rows": share(groups[category], total)})
        for value, count in texts.most_common(20):
            rows.append({"dataset": dataset, "category": "text value (top 20)",
                         "value": ascii(value[:200]), "rows": count,
                         "share_of_cleaned_rows": share(count, total)})
    return rows


def extra_rows(extra_keys, disk_by_key):
    """CSV files under the raw folder that are not among the 36. They are listed, never read."""
    return [{"file": key, "folder": folder_of(key)[0], "size_bytes": disk_by_key[key]["path"].stat().st_size,
             "action": "not read (not one of the expected files)"} for key in extra_keys]


def error_rows(processed):
    """Blank, wrong-length, unreadable and bad-encoding lines, with their line numbers."""
    rows = []
    for r in processed:
        for e in r.get("errors", []):
            rows.append({"dataset": e["dataset"], "file": e["file"],
                         "csv_line_number": e["csv_line_number"],
                         "error_type": e["error_type"], "detail": ascii(e["detail"])})
    return rows


def dataset_totals(ok_files):
    """Per dataset: rows, roles, cleaned rows, negative durations and non-finite cells."""
    totals = {}
    for dataset in DATASET_ORDER:
        totals[dataset] = {"files_ok": 0, "rows": 0, "benign": 0, "ddos": 0, "excluded": 0,
                           "header": 0, "clean": 0, "neg_benign": 0, "neg_ddos": 0,
                           "excluded_neg": 0, "nan": 0, "plus": 0, "minus": 0}
    for r in ok_files:
        t = totals.get(r["dataset"])
        if t is None:
            continue
        t["files_ok"] += 1
        t["rows"] += r["rows_read"]
        for entry in r["label_counts"].values():
            role = entry["role"]
            if role == ROLE_BENIGN:
                t["benign"] += entry["rows"]
                t["neg_benign"] += entry["negative"]
            elif role == ROLE_DDOS:
                t["ddos"] += entry["rows"]
                t["neg_ddos"] += entry["negative"]
            elif role == ROLE_EXCLUDED:
                t["excluded"] += entry["rows"]
                t["excluded_neg"] += entry["negative"]
            else:
                t["header"] += entry["rows"]
            t["clean"] += entry["kept"]
        for nan, plus, minus in r["nonfinite"]:
            t["nan"] += nan
            t["plus"] += plus
            t["minus"] += minus
    return totals


def totals_check(totals, findings):
    """Compare the totals with Phase 1 and Phase 3. Returns the lines for the summary."""
    lines = []
    for dataset in DATASET_ORDER:
        got = totals[dataset]["rows"]
        expected = EXPECTED_ROWS[dataset]
        ok = got == expected
        if not ok:
            findings.fail("rows in " + dataset + " are " + fmt(got) + ", Phase 1/3 had "
                          + fmt(expected))
        lines.append("  " + dataset + ": rows read " + fmt(got) + "   expected " + fmt(expected)
                     + "   " + ("OK" if ok else "FAIL"))
    role_sums = {role: sum(totals[d][key] for d in DATASET_ORDER)
                 for role, key in [("benign", "benign"), ("positive_ddos", "ddos"),
                                   ("excluded_attacks", "excluded"), ("header_copy", "header")]}
    for role, expected in EXPECTED_ROLE_ROWS.items():
        got = role_sums[role]
        ok = got == expected
        if not ok:
            findings.fail("rows with role " + role + " are " + fmt(got)
                          + ", Phase 1/3 had " + fmt(expected))
        lines.append("  " + role + " rows: " + fmt(got) + "   expected " + fmt(expected)
                     + "   " + ("OK" if ok else "FAIL"))
    for dataset in DATASET_ORDER:
        got = totals[dataset]["neg_benign"]
        expected = EXPECTED_NEGATIVE_BENIGN[dataset]
        ok = got == expected
        if not ok:
            findings.fail("negative-duration benign rows in " + dataset + " are "
                          + str(got) + ", expected " + str(expected))
        lines.append("  negative Flow Duration, benign, " + dataset + ": " + str(got)
                     + "   expected " + str(expected) + "   " + ("OK" if ok else "FAIL"))
    return lines


def nice(value):
    """Show whole numbers without the '.0' (1.0 -> 1). Other values are rounded to 6 places."""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(value, ".6g")
    return str(value)


def summary_text(report):
    """The human-readable summary, written to stage_a_summary.txt and printed."""
    f = report["findings"]
    t = report["totals"]
    out = []
    out.append("STAGE A AUDIT - SUMMARY")
    out.append("=" * 70)
    out.append("RESULT: " + report["result"])
    out.append("Failed checks: " + str(len(f.fails)) + "   Items for your review: "
               + str(len(f.reviews)) + "   Notes: " + str(len(f.notes)))
    out.append("Started:  " + report["started"])
    out.append("Finished: " + report["finished"] + "   (" + str(report["minutes"]) + " minutes)")
    out.append("")

    out.append("1. FOLDER LAYOUT (approved decision L)")
    for row in report["layout_rows"]:
        out.append("  " + row["folder"] + ": approved " + str(row["approved_files"])
                   + ", found on disk " + str(row["found_on_disk"])
                   + ", in the Phase 3 list " + str(row["in_phase3_list"])
                   + "  -> " + row["status"])
    out.append("")

    folder_rows = report["folder_rows"]
    total_files = len(folder_rows)

    def count_of(field):
        return sum(1 for row in folder_rows if row[field] == "yes")

    out.append("2. FILES (" + str(report["ok_count"]) + " of " + str(total_files)
               + " read to the end)")
    out.append("  Same size as Phase 3:              " + str(count_of("size_matches")) + " of " + str(total_files))
    out.append("  Same SHA-256 as Phase 3:           " + str(count_of("sha256_matches_phase3")) + " of " + str(total_files))
    out.append("  Same SHA-256 as Phase 1:           " + str(count_of("sha256_matches_phase1")) + " of " + str(total_files))
    out.append("  Same row count as Phase 3:         " + str(count_of("rows_matches_phase3")) + " of " + str(total_files))
    out.append("  Same row count as Phase 1:         " + str(count_of("rows_matches_phase1")) + " of " + str(total_files))
    out.append("  Physical lines match records read: " + str(sum(1 for r in report["file_rows"] if r.get("lines_match") == "yes"))
               + " of " + str(report["ok_count"]))
    out.append("")

    out.append("3. ROW TOTALS (Stage A compared with Phase 1 and Phase 3)")
    if report["totals_lines"] is None:
        out.append("  NOT COMPARED: not every file was read, or the check was switched off for a test.")
    else:
        out.extend(report["totals_lines"])
    out.append("")

    out.append("4. ROWS THE APPROVED RULES WOULD REMOVE (counted only, nothing removed yet)")
    for dataset in DATASET_ORDER:
        if dataset not in t:
            continue
        d = t[dataset]
        if not d["files_ok"]:
            continue
        out.append("  " + dataset + ":")
        out.append("    repeated header rows (decision 16):                    " + fmt(d["header"]))
        out.append("    negative Flow Duration, benign (decision 17):          " + fmt(d["neg_benign"]))
        out.append("    negative Flow Duration, DDoS (no rule; kept, flagged): " + fmt(d["neg_ddos"]))
        out.append("    excluded attack rows (out of the binary task):         " + fmt(d["excluded"]))
        out.append("    clean rows for the binary task after removals:         " + fmt(d["clean"]))
    out.append("")

    out.append("5. MISSING AND INFINITE VALUES (all data rows, every column)")
    for dataset in DATASET_ORDER:
        if dataset not in t or not t[dataset]["files_ok"]:
            continue
        d = t[dataset]
        out.append("  " + dataset + ":  NaN or empty " + fmt(d["nan"]) + "   +inf " + fmt(d["plus"])
                   + "   -inf " + fmt(d["minus"]) + "   (-inf is counted too)")
    out.append("")

    out.append("6. LABELS")
    for dataset in DATASET_ORDER:
        labels = [row for row in report["label_rows"] if row["dataset"] == dataset]
        if not labels:
            continue
        out.append("  " + dataset + ": " + str(len(labels)) + " distinct label texts")
        for row in labels:
            out.append("    " + row["label"] + "  [" + row["role"] + "]  rows " + fmt(row["rows"])
                       + ("   (matched after removing spaces at the ends)"
                          if row["matched_after_trimming_spaces"] == "yes" else ""))
    out.append("")

    out.append("7. DUPLICATE COLUMN NAME (approval G)")
    if not report["dup_rows"]:
        out.append("  No repeated column names were found.")
    for row in report["dup_rows"]:
        out.append("  " + row["dataset"] + ", column " + ascii(row["column_name"]) + " (columns "
                   + row["column_numbers"] + "): " + row["verdict"]
                   + "   [rows compared " + fmt(row["rows_compared"]) + "; identical text "
                   + fmt(row["identical_text"]) + "; different " + fmt(row["different"]) + "]")
    out.append("")

    out.append("8. UNNAMED INDEX COLUMN (approval E, observation O6)")
    if not report["index_rows"]:
        out.append("  Not checked: no file with an unnamed first column was read.")
    else:
        by_verdict = Counter(row["verdict"] for row in report["index_rows"])
        for verdict, number in by_verdict.items():
            out.append("  " + str(number) + " file(s): " + verdict)
    out.append("")

    out.append("9. SIMILLARHTTP (approval B: kept in the cleaned data, not a model input)")
    if not report["simhttp_rows"]:
        out.append("  Not checked: no file with a SimillarHTTP column was read.")
    for row in report["simhttp_rows"]:
        if row["category"] == "text value (top 20)":
            continue
        percent = "" if row["share_of_cleaned_rows"] == "" else \
            format(100 * row["share_of_cleaned_rows"], ".4f") + " %"
        out.append("  " + row["dataset"] + ": " + row["category"] + " = " + fmt(row["rows"])
                   + "  (" + percent + ")")
    texts = [row for row in report["simhttp_rows"] if row["category"] == "text value (top 20)"]
    if texts:
        out.append("  Most common text values (up to 20):")
        for row in texts[:20]:
            out.append("    " + row["value"] + "  x " + fmt(row["rows"]))
    out.append("")

    out.append("10. CONSTANT OR EMPTY COLUMNS (approval F: listed only, nothing dropped)")
    if not report["constant_rows"]:
        out.append("  None.")
    for row in report["constant_rows"]:
        out.append("  " + row["dataset"] + ": " + ascii(row["column_name"]) + "  [" + row["kind"]
                   + "]  " + ("value " + nice(row["value"]) if row["value"] != "" else "")
                   + "  NaN/empty " + fmt(row["nan_or_empty"]) + ", +inf " + fmt(row["plus_inf"])
                   + ", -inf " + fmt(row["minus_inf"]))
    out.append("")

    out.append("11. FAILED CHECKS (must be fixed before Stage B)")
    if not f.fails:
        out.append("  None.")
    for line in f.fails:
        out.append("  - " + ascii(line))
    out.append("")

    out.append("12. ITEMS FOR YOUR REVIEW (nothing changed for these)")
    if not f.reviews:
        out.append("  None.")
    for line in f.reviews:
        out.append("  - " + ascii(line))
    out.append("")

    out.append("13. NOTES")
    if not f.notes:
        out.append("  None.")
    for line in f.notes:
        out.append("  - " + ascii(line))
    out.append("")

    out.append("FILES WRITTEN TO: " + report["results_dir"])
    for name in report["files_written"]:
        out.append("  " + name)
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------
# Running everything
# ----------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage A: audit the raw CSV files before any cleaning. "
                    "The raw files are never changed.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT),
                        help="folder with the raw data (default: data\\raw in the project)")
    parser.add_argument("--inventory", default=str(DEFAULT_INVENTORY),
                        help="Phase 3 results file (default: results\\phase3\\per_file_checks.csv)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="settings file (default: config.yaml in the project)")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS),
                        help="folder for the reports (default: results\\stage_a)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="records held in memory at once (default 200000)")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore saved results and read every file again")
    parser.add_argument("--no-totals-check", action="store_true",
                        help="TESTING ONLY: do not compare totals with Phase 1 and Phase 3")
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be 1 or more")
    return args


def run(args):
    """Do the whole audit. Returns 0 if every check passed, 2 if not, 1 on a setup error."""
    started_at = time.time()
    started_text = time.strftime("%Y-%m-%d %H:%M:%S")
    raw_root = Path(args.raw_root).resolve()
    results_dir = Path(args.results).resolve()
    if not raw_root.is_dir():
        print("ERROR: the raw data folder does not exist: " + str(raw_root))
        return 1
    if raw_root == results_dir or raw_root in results_dir.parents:
        print("ERROR: the results folder must not be inside the raw data folder.")
        return 1

    try:
        settings, config_sha = load_config(Path(args.config).resolve())
        roles = build_label_roles(settings)
        inventory = read_inventory(Path(args.inventory).resolve())
    except (OSError, ValueError, KeyError, yaml.YAMLError) as problem:
        print("ERROR (setup): " + str(problem))
        return 1
    if len(inventory) != EXPECTED_FILE_COUNT:
        print("ERROR (setup): the Phase 3 results list " + str(len(inventory))
              + " files; expected " + str(EXPECTED_FILE_COUNT)
              + ". Run check_flow_rates.py on all files first.")
        return 1

    findings = Findings()
    disk_items = discover_files(raw_root)
    disk_by_key = {item["key"]: item for item in disk_items}
    layout_rows = check_layout(list(inventory), list(disk_by_key), findings)
    extra_keys = sorted(k for k in disk_by_key if k not in inventory)
    for key in extra_keys:
        findings.review("extra CSV file under the raw folder (not read): " + key)

    print("Stage A audit. Raw folder: " + str(raw_root))
    print("Results will be written to: " + str(results_dir))
    print("Files to read: " + str(len(inventory)) + ".  Expect a long run (often an hour or more).")

    results = {}
    stopped = None
    for number, key in enumerate(inventory, start=1):
        dataset = dataset_name(key.split("/")[0])
        prefix = "[" + str(number) + "/" + str(len(inventory)) + "] " + key
        if key not in disk_by_key:
            print(prefix + " - NOT FOUND on disk")
            continue
        path = disk_by_key[key]["path"]
        saved = None if args.fresh else load_checkpoint(results_dir, key, path, config_sha)
        if saved is not None:
            print(prefix + " - using saved result (add --fresh to read it again)")
            results[key] = saved
            continue
        print(prefix + " - reading ...", flush=True)
        result = scan_file(path, key, dataset, roles, args.chunk_size)
        result["config_sha256"] = config_sha
        save_checkpoint(results_dir, result)
        results[key] = result
        print("    rows=" + fmt(result["rows_read"]) + "  status=" + result["status"]
              + "  seconds=" + str(result["seconds"]), flush=True)
        if result["status"] == "stopped":
            stopped = result
            break

    processed = [results[k] for k in inventory if k in results]
    ok_files = [r for r in processed if r["status"] == "ok"]
    if stopped is not None:
        findings.fail("run stopped at " + stopped["file"] + ": "
                      + stopped["failure_detail"] + ". Files after it were not read.")
    for r in processed:
        if r["status"] == "failed":
            findings.fail(r["file"] + ": could not be read - " + r["failure_detail"])

    # ---- Build every report ----
    folder_rows = folder_check_rows(inventory, disk_by_key, results, findings)
    refs = reference_headers(ok_files)
    file_rows = file_count_rows(processed, refs, findings)
    label_rows, _label_agg = label_count_rows(ok_files)
    for row in label_rows:
        if row["matched_after_trimming_spaces"] == "yes":
            findings.review(row["dataset"] + ": label " + row["label"] + " has spaces at the "
                            + "ends in the raw file. It was matched to config.yaml after "
                            + "removing them. Confirm this is the right label (see label_counts.csv)")
    removed_rows = removed_row_rows(processed)
    column_rows, constant_rows = column_summary_rows(ok_files, findings)
    nonfinite = nonfinite_rows(ok_files)
    dup_rows = duplicate_rows(ok_files, findings)
    index_out = index_rows(ok_files, findings)
    simhttp_out = simhttp_rows(ok_files, findings)
    extra_out = extra_rows(extra_keys, disk_by_key)
    errors_out = error_rows(processed)
    totals = dataset_totals(ok_files)

    complete = stopped is None and len(ok_files) == len(inventory)
    if complete and not args.no_totals_check:
        totals_lines = totals_check(totals, findings)
    else:
        totals_lines = None
        findings.note("Totals were not compared with Phase 1 and Phase 3 (not every file "
                      "was read, or the check was switched off for a test).")

    if complete:
        seen_names = {label.strip() for r in ok_files for label in r["label_counts"]}
        never_seen = sorted(name for name in roles if name.strip() not in seen_names)
        if never_seen:
            findings.note("Labels listed in config.yaml that do not appear in any file read: "
                          + "; ".join(ascii(name) for name in never_seen)
                          + ". Expected for a spelling that is not used (for example UDP-lag "
                          + "or UDPLag, observation O5); otherwise check the spelling.")
    if not dup_rows:
        findings.note("No repeated column names were found in any dataset.")
    if constant_rows:
        findings.review(str(len(constant_rows)) + " constant or empty column(s) listed in "
                        "constant_columns.csv. Nothing is dropped until you approve (F).")
    for r in ok_files:
        if r["bom_found"]:
            findings.note(r["file"] + " starts with an invisible byte-order mark (BOM); "
                          "it is removed in memory only.")
    bad_bytes_total = sum(1 for e in errors_out if e["error_type"].startswith("bad bytes"))
    if bad_bytes_total:
        findings.note(str(bad_bytes_total) + " line(s) contain bytes that are not valid UTF-8. "
                      "They were read with a replacement mark (see scan_errors.csv).")
    if any(r.get("errors_not_listed") for r in processed):
        findings.note("Some problem lines were counted but not listed (see file_counts.csv).")

    # ---- Write the tables ----
    results_dir.mkdir(parents=True, exist_ok=True)
    files_written = []

    def save(name, columns, rows):
        write_csv(results_dir / name, columns, rows)
        files_written.append(name)

    save("folder_check.csv",
         ["dataset", "file", "found_on_disk", "size_phase3", "size_now", "size_matches",
          "sha256_phase3", "sha256_phase1", "sha256_now", "sha256_matches_phase3",
          "sha256_matches_phase1", "rows_phase3", "rows_phase1", "rows_now",
          "rows_matches_phase3", "rows_matches_phase1", "phase3_all_checks_passed", "status"],
         folder_rows)
    save("extra_csv_files.csv", ["file", "folder", "size_bytes", "action"], extra_out)
    save("file_counts.csv",
         ["dataset", "file", "status", "rows_read", "benign_rows", "ddos_rows", "excluded_rows",
          "repeated_header_rows", "rows_add_up", "benign_negative_removed", "ddos_negative_flagged",
          "excluded_negative", "clean_binary_rows", "blank_rows", "malformed_rows",
          "csv_error_rows", "lines_match", "columns_in_header", "header_vs_reference",
          "names_missing_vs_reference", "names_extra_vs_reference", "nan_or_empty_cells",
          "plus_inf_cells", "minus_inf_cells", "lines_with_bytes_not_utf8", "bom_found", "seconds"],
         file_rows)
    save("label_counts.csv",
         ["dataset", "label", "role", "rows", "negative_duration_rows", "removed_rows",
          "kept_rows", "matched_after_trimming_spaces"],
         label_rows)
    save("removed_rows_log.csv",
         ["dataset", "file", "physical_line", "action", "reason", "label", "flow_duration_text"],
         removed_rows)
    save("column_summary.csv",
         ["dataset", "column_key", "column_name", "files_with_column", "files_in_dataset",
          "nan_or_empty", "plus_inf", "minus_inf", "text_cells", "numeric_cells", "min_numeric",
          "max_numeric", "kind", "constant", "text_examples"],
         column_rows)
    save("nonfinite_by_file_column.csv",
         ["dataset", "file", "column_number", "column_name", "nan_or_empty_cells",
          "plus_inf_cells", "minus_inf_cells"],
         nonfinite)
    save("duplicate_columns.csv",
         ["dataset", "column_key", "column_name", "column_numbers", "rows_compared",
          "identical_text", "same_number_text_differs", "different", "verdict",
          "example_differences"],
         dup_rows)
    save("unnamed_index_check.csv",
         ["dataset", "file", "first_header_name", "rows_checked", "equal_row_number_from_0",
          "equal_row_number_from_1", "not_a_finite_number", "first_value", "last_value", "verdict"],
         index_out)
    save("constant_columns.csv",
         ["dataset", "column_name", "kind", "value", "numeric_cells", "nan_or_empty",
          "plus_inf", "minus_inf", "note"],
         constant_rows)
    save("simillarhttp_summary.csv",
         ["dataset", "category", "value", "rows", "share_of_cleaned_rows"],
         simhttp_out)
    save("scan_errors.csv",
         ["dataset", "file", "csv_line_number", "error_type", "detail"],
         errors_out)

    if stopped is not None:
        result_word = "FAIL"
    elif findings.fails:
        result_word = "FAIL"
    else:
        result_word = "PASS"

    minutes = round((time.time() - started_at) / 60, 1)
    report = {
        "result": result_word, "started": started_text,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": minutes,
        "findings": findings, "totals": totals, "totals_lines": totals_lines,
        "layout_rows": layout_rows, "folder_rows": folder_rows, "file_rows": file_rows,
        "ok_count": len(ok_files), "label_rows": label_rows, "dup_rows": dup_rows,
        "index_rows": index_out, "simhttp_rows": simhttp_out, "constant_rows": constant_rows,
        "results_dir": str(results_dir),
        "files_written": files_written + ["stage_a_summary.txt", "run_info.json",
                                          "_checkpoints (saved file results)"],
    }
    text = summary_text(report)
    (results_dir / "stage_a_summary.txt").write_text(text, encoding="utf-8")

    info = {
        "script": "stage_a_audit.py", "script_version": SCRIPT_VERSION,
        "started": started_text, "finished": report["finished"], "minutes": minutes,
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "pyyaml": yaml.__version__,
        "config_file": str(Path(args.config).resolve()), "config_sha256": config_sha,
        "inventory_file": str(Path(args.inventory).resolve()),
        "raw_root": str(raw_root), "results_folder": str(results_dir),
        "chunk_size": args.chunk_size, "files_expected": len(inventory),
        "files_read_to_end": len(ok_files), "result": result_word,
        "failed_checks": len(findings.fails), "review_items": len(findings.reviews),
    }
    (results_dir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False),
                                               encoding="utf-8")

    print("")
    print(text)
    print("Summary and tables written to: " + str(results_dir))
    return 0 if result_word == "PASS" else 2


def main():
    sys.exit(run(parse_args()))


if __name__ == "__main__":
    main()
