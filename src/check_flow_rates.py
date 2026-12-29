"""
check_flow_rates.py - Phase 3: zero-duration and non-finite flow-rate checks.

READ-ONLY. Each raw CSV is opened in binary read mode. Nothing is cleaned,
dropped, filled, replaced or written back to a raw file.

Questions it answers
--------------------
1. How many flows have Flow Duration = 0, for every label?
2. How many NaN, +inf and -inf values are in Flow Bytes/s and Flow Packets/s,
   for every label?
3. Do zero-duration flows explain those values? Row counts in both directions.
4. Which distinct SimillarHTTP values exist, and how often?

Integrity checks
----------------
* Each raw file's SHA-256 is compared with the value saved by Phase 1
  (results/profile/file_inventory.csv). A difference means the file changed.
* The number of rows read is compared with the Phase 1 row count.

Outputs (results/phase3/, or results/phase3/only_<name>/ for a test run)
------------------------------------------------------------------------
duration_by_label.csv        Flow Duration classes per dataset and label
flow_rates_by_label.csv      NaN / +inf / -inf / finite counts per dataset and label
zero_duration_crosstab.csv   every combination of duration, bytes and packets class
simillarhttp_by_label.csv    SimillarHTTP values per dataset and label
simillarhttp_totals.csv      SimillarHTTP values per dataset
per_file_checks.csv          integrity checks and counts per file
scan_errors.csv              blank, malformed and unreadable lines, with line numbers
summary.txt                  findings, limitations and suggested options
_checkpoints/                saved counts per file, so a stopped run can resume

Requires src/profile_full.py in the same folder (it provides the raw reader).
"""

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# Stop Python from writing __pycache__ into the src folder.
sys.dont_write_bytecode = True

# The Phase 1 script provides the raw-file reader, so both phases read every
# raw file in exactly the same way. This script must stay in src/ beside it.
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
    check_discovery,
    dataset_name,
    discover_files,
    make_error,
    share,
    write_csv,
)

SCRIPT_VERSION = "1"     # change if the meaning of the saved counts changes
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "phase3"
DEFAULT_PROFILE = PROJECT_ROOT / "results" / "profile"

# Must match labels.benign in config.yaml.
BENIGN_LABELS = {"BENIGN", "Benign"}

# Column names this check needs. Names are compared in lower case with the
# spaces at the ends removed, because the raw files use both spellings
# (for example 'Flow Byts/s' in CICIDS2018, 'Flow Bytes/s' in the others).
ROLE_NAMES = {
    "label": {"label"},
    "duration": {"flow duration"},
    "bytes": {"flow bytes/s", "flow byts/s"},
    "packets": {"flow packets/s", "flow pkts/s"},
    "simhttp": {"simillarhttp"},          # expected only in CICDDoS2019
}
REQUIRED_ROLES = ("label", "duration", "bytes", "packets")

# Category names used in the reports. "nan", "+inf" and "-inf" are the
# non-finite values. Every other value is still counted, never dropped.
NONFINITE = ("nan", "+inf", "-inf")
DURATION_CLASSES = ["zero", "positive", "negative", "inf", "missing", "text"]
RATE_CLASSES = ["nan", "+inf", "-inf", "finite", "text"]
RATE_NAMES = {"nan": "nan", "+inf": "plus_inf", "-inf": "minus_inf",
              "finite": "finite", "text": "text"}

# Safety limit on distinct SimillarHTTP values per file. Above it, counting
# stops for that file and the summary says so.
MAX_SIMHTTP_KEYS = 200_000


def find_roles(header):
    """Map each needed role to its 0-based column position in the raw header.

    Only the first column with each name is used.
    """
    roles = {}
    for position, name in enumerate(header):
        key = name.strip().lower()
        for role, names in ROLE_NAMES.items():
            if key in names and role not in roles:
                roles[role] = position
    return roles


def classify_duration(text):
    """Put each Flow Duration cell into one class.

    zero, positive, negative, inf (plus or minus), missing (empty, NaN, NULL),
    or text (anything else, for example a repeated header row).
    """
    stripped = text.str.strip()
    lowered = stripped.str.lower()
    number = pd.to_numeric(stripped, errors="coerce")
    labels = np.select(
        [
            lowered.isin(MISSING_TEXT),
            lowered.isin(POS_INF_TEXT) | lowered.isin(NEG_INF_TEXT) | np.isinf(number),
            number == 0,
            number > 0,
            number < 0,
        ],
        ["missing", "inf", "zero", "positive", "negative"],
        default="text",
    )
    return pd.Series(labels, index=text.index)


def classify_rate(text):
    """Put each Flow Bytes/s or Flow Packets/s cell into one class.

    nan, +inf, -inf, finite, or text (anything else).
    """
    stripped = text.str.strip()
    lowered = stripped.str.lower()
    number = pd.to_numeric(stripped, errors="coerce")
    labels = np.select(
        [
            lowered.isin(MISSING_TEXT),
            lowered.isin(POS_INF_TEXT) | (number == np.inf),
            lowered.isin(NEG_INF_TEXT) | (number == -np.inf),
            np.isfinite(number),
        ],
        ["nan", "+inf", "-inf", "finite"],
        default="text",
    )
    return pd.Series(labels, index=text.index)


def read_phase1(profile_dir):
    """Phase 1 results per raw file (SHA-256 and row count). Empty if Phase 1 was not run."""
    path = profile_dir / "file_inventory.csv"
    if not path.exists():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["file"]: row for row in csv.DictReader(handle)}


def checkpoint_file(results_dir, key):
    """Where the saved counts for one raw file are kept."""
    safe_name = key.replace("/", "__").replace("\\", "__")
    return results_dir / CHECKPOINT_FOLDER / (safe_name + ".json")


def load_checkpoint(results_dir, item):
    """Saved counts, used only if they finished and the raw file has not changed since."""
    path = checkpoint_file(results_dir, item["key"])
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        stat = item["path"].stat()
    except (OSError, ValueError):
        return None
    # The modified time must match exactly. JSON stores a float without loss,
    # so a tolerance is not needed, and a small one could accept a file that
    # was changed and then restored within the same second.
    same_file = (saved.get("size_bytes") == stat.st_size
                 and saved.get("modified_unix") == stat.st_mtime)
    if saved.get("status") == "ok" and saved.get("script_version") == SCRIPT_VERSION and same_file:
        return saved
    return None


def save_checkpoint(results_dir, result):
    """Save the counts for one file, so an interrupted run can skip it later."""
    path = checkpoint_file(results_dir, result["file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


def column_of(batch, position):
    """One column of a chunk, as a list of text cells exactly as they are in the file."""
    return pd.Series([record[position] for record in batch], dtype=object)


def iter_records(reader, column_count, errors, file_key, dataset, counts):
    """Yield each record that has the right number of fields, one at a time.

    Blank lines, lines with the wrong number of fields and lines the csv
    module cannot read are counted in counts and written to errors. None are
    dropped silently, and the raw file is not changed.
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
            errors.append(make_error(file_key, dataset, reader.line_num,
                                     "csv parse error", problem))
            bad_line_streak += 1
            if bad_line_streak > 100:
                raise ValueError("more than 100 unreadable lines in a row")
            continue
        bad_line_streak = 0
        counts["records"] += 1

        if len(record) == 0:
            counts["blank_rows"] += 1
            errors.append(make_error(file_key, dataset, reader.line_num,
                                     "blank line", "line has no text"))
            continue

        if len(record) != column_count:
            counts["malformed_rows"] += 1
            errors.append(make_error(
                file_key, dataset, reader.line_num, "wrong number of fields",
                str(len(record)) + " fields, header has " + str(column_count)))
            continue

        yield record


def flush_batch(batch, roles, combos, sim_counts, state):
    """Count one chunk of records by label and flow-rate class. Returns the rows counted.

    combos gets one count for each (label, duration class, bytes class,
    packets class) combination. sim_counts gets one count for each
    (label, SimillarHTTP value) pair, up to MAX_SIMHTTP_KEYS distinct pairs.
    Nothing is changed and no row is removed.
    """
    raw_label = column_of(batch, roles["label"])
    frame = pd.DataFrame({
        "label": raw_label,
        "duration": classify_duration(column_of(batch, roles["duration"])),
        "bytes": classify_rate(column_of(batch, roles["bytes"])),
        "packets": classify_rate(column_of(batch, roles["packets"])),
    })
    for (label, duration, rate_bytes, rate_packets), count in frame.value_counts(sort=False).items():
        combos[(label, str(duration), str(rate_bytes), str(rate_packets))] += int(count)

    if "simhttp" in roles:
        pairs = pd.DataFrame({
            "label": raw_label,
            "value": column_of(batch, roles["simhttp"]),
        })
        for (label, value), count in pairs.value_counts(sort=False).items():
            key = (label, value)
            if key not in sim_counts and len(sim_counts) >= MAX_SIMHTTP_KEYS:
                state["simhttp_overflow"] = True
                continue
            sim_counts[key] += int(count)

    return len(batch)


def scan_file(item, chunk_size):
    """Read ONE raw CSV once, read-only, and count its flow-rate values by label.

    The file is opened in binary read mode and is never written. The counts
    are returned as a dictionary. It is saved as a checkpoint and used by the
    reports and the Phase 1 cross-checks.
    """
    path = item["path"]
    dataset = dataset_name(item["group"])
    file_key = item["key"]
    started = time.time()
    errors = []
    lines = None
    counts = {"records": 0, "blank_rows": 0, "malformed_rows": 0, "csv_error_rows": 0}
    combos = Counter()
    sim_counts = Counter()
    state = {"simhttp_overflow": False}

    result = {
        "dataset": dataset,
        "file": file_key,
        "script_version": SCRIPT_VERSION,
        "status": "failed",
        "failure_detail": "",
        "size_bytes": 0,
        "modified_unix": 0.0,
        "sha256": "",
        "bom_found": False,
        "header": [],
        "roles": {},
        "has_simhttp": False,
        "simhttp_overflow": False,
        "raw_line_count": 0,
        "records_after_header": 0,
        "blank_rows": 0,
        "malformed_rows": 0,
        "csv_error_rows": 0,
        "rows_read": 0,
        "chunks": 0,
        "lines_match": False,
        "flush_match": False,
        "combos": [],
        "simhttp": [],
        "errors": errors,
        "seconds": 0.0,
    }

    try:
        stat = path.stat()
        result["size_bytes"] = stat.st_size
        result["modified_unix"] = stat.st_mtime
        with path.open("rb") as handle:
            lines = RawLines(handle, file_key, dataset, errors)
            reader = csv.reader(lines)

            # The first record is the header. Names are kept exactly as written.
            try:
                header = next(reader)
            except StopIteration:
                raise ValueError("the file is empty (no header line)")

            roles = find_roles(header)
            result["header"] = header
            result["roles"] = roles
            result["has_simhttp"] = "simhttp" in roles
            missing = [role for role in REQUIRED_ROLES if role not in roles]
            if missing:
                raise ValueError("column(s) not found: " + ", ".join(missing))

            batch = []
            rows_read = 0
            rows_counted = 0
            for record in iter_records(reader, len(header), errors, file_key, dataset, counts):
                rows_read += 1
                batch.append(record)
                if len(batch) >= chunk_size:
                    rows_counted += flush_batch(batch, roles, combos, sim_counts, state)
                    result["chunks"] += 1
                    batch = []
            if batch:
                rows_counted += flush_batch(batch, roles, combos, sim_counts, state)
                result["chunks"] += 1
                batch = []

            # ---- Checks: do the counts add up? ----
            # Every line is the header or one record (this assumes no record
            # is split over several lines), as in Phase 1.
            result["lines_match"] = (1 + counts["records"] == lines.line_count)
            result["flush_match"] = (rows_counted == rows_read)
            result["rows_read"] = rows_read
            result["sha256"] = lines.hasher.hexdigest()
            result["combos"] = [[label, duration, rate_bytes, rate_packets, count]
                                for (label, duration, rate_bytes, rate_packets), count
                                in sorted(combos.items())]
            result["simhttp"] = [[label, value, count]
                                 for (label, value), count in sorted(sim_counts.items())]
            result["status"] = "ok"

    except Exception as problem:
        # Anything unexpected stops this file only. The other files still run.
        result["failure_detail"] = str(problem)[:EXCERPT_LENGTH]
        errors.append(make_error(file_key, dataset, 0, "file not finished", problem))

    if lines is not None:
        result["raw_line_count"] = lines.line_count
        result["bom_found"] = lines.bom_found
    result["records_after_header"] = counts["records"]
    result["blank_rows"] = counts["blank_rows"]
    result["malformed_rows"] = counts["malformed_rows"]
    result["csv_error_rows"] = counts["csv_error_rows"]
    result["simhttp_overflow"] = state["simhttp_overflow"]
    result["seconds"] = round(time.time() - started, 1)
    return result


# ----------------------------------------------------------------
# Totals and comparisons with Phase 1
# ----------------------------------------------------------------

# Columns of per_file_checks.csv, in order.
FILE_CHECK_COLUMNS = [
    "dataset", "file", "status", "failure_detail", "size_bytes",
    "sha256_phase3", "sha256_phase1", "sha256_check",
    "rows_read", "parsed_rows_phase1", "rows_check",
    "lines_match", "flush_match",
    "blank_rows", "malformed_rows", "csv_error_rows",
    "has_simhttp", "simhttp_overflow",
    "rows_zero_duration",
    "bytes_nan", "bytes_plus_inf", "bytes_minus_inf",
    "packets_nan", "packets_plus_inf", "packets_minus_inf",
    "rows_non_finite_any", "benign_rows", "benign_rows_non_finite",
    "phase1_rate_check", "phase1_label_check",
    "count_identity_holds", "all_checks_passed",
]

ERROR_COLUMNS = ["dataset", "file", "csv_line_number", "error_type", "detail"]

# The rate classes written to flow_rates_by_label.csv (names from RATE_NAMES).
RATE_REPORT_CLASSES = ["nan", "plus_inf", "minus_inf", "finite", "text"]


def yes_no(flag):
    return "yes" if flag else "no"


def is_benign(label):
    """'yes' if the raw label text is one of the benign labels in config.yaml."""
    return yes_no(label.strip() in BENIGN_LABELS)


def show(label):
    """A label for the summary. Labels with spaces at the ends are shown in quotes."""
    return label if label == label.strip() else repr(label)


def fmt_count(number):
    return format(int(number), ",")


def fmt_share(part, whole):
    if not whole:
        return "n/a"
    return format(100 * part / whole, ".4f") + "%"


def n_of(part, whole):
    """Text such as '4 of 6 rows (66.6667%)' for the summary."""
    return fmt_count(part) + " of " + fmt_count(whole) + " rows (" + fmt_share(part, whole) + ")"


def parses_as_number(text):
    try:
        float(text)
    except ValueError:
        return False
    return True


def rows_of(combos, dataset=None):
    """(label, duration, bytes, packets, count) rows, for one dataset or for all."""
    for (ds, label, duration, rate_bytes, rate_packets), count in combos.items():
        if dataset is None or ds == dataset:
            yield label, duration, rate_bytes, rate_packets, count


def tally(rows):
    """Add up (label, duration, bytes, packets, count) rows into one set of totals.

    A non-finite value is NaN, +inf or -inf. 'zero' means Flow Duration = 0.
    """
    c = Counter()
    for label, duration, rate_bytes, rate_packets, count in rows:
        zero = duration == "zero"
        bytes_nf = rate_bytes in NONFINITE
        packets_nf = rate_packets in NONFINITE
        any_nf = bytes_nf or packets_nf
        c["rows"] += count
        c["duration_" + duration] += count
        c["bytes_" + RATE_NAMES[rate_bytes]] += count
        c["packets_" + RATE_NAMES[rate_packets]] += count
        if bytes_nf:
            c["bytes_nonfinite"] += count
            if zero:
                c["bytes_nonfinite_zero"] += count
        if packets_nf:
            c["packets_nonfinite"] += count
            if zero:
                c["packets_nonfinite_zero"] += count
        if any_nf:
            c["any_nonfinite"] += count
            if zero:
                c["any_nonfinite_zero"] += count
        # Zero duration should force a non-finite rate (x/0 or 0/0).
        # A finite rate on a zero-duration row is a contradiction.
        if zero and (rate_bytes == "finite" or rate_packets == "finite"):
            c["zero_with_finite_rate"] += count
        if label.strip() in BENIGN_LABELS:
            c["benign_rows"] += count
            if any_nf:
                c["benign_any_nonfinite"] += count
    return c


def tally_by_label(combos):
    """Totals for each (dataset, label) pair."""
    groups = defaultdict(list)
    for (dataset, label, duration, rate_bytes, rate_packets), count in combos.items():
        groups[(dataset, label)].append((label, duration, rate_bytes, rate_packets, count))
    return {key: tally(rows) for key, rows in groups.items()}


def compare(ours, theirs):
    """'yes' or 'NO' against a Phase 1 value, or 'not available' if there is none."""
    if theirs is None or theirs == "":
        return "not available"
    return "yes" if ours == theirs else "NO"


def combine_checks(values):
    """'NO' if any check failed, 'yes' if all passed, otherwise 'not available'."""
    if "NO" in values:
        return "NO"
    if values and all(value == "yes" for value in values):
        return "yes"
    return "not available"


def phase1_checkpoint(profile_dir, key):
    """The saved Phase 1 result for one raw file, or None if it is not there."""
    path = checkpoint_file(profile_dir, key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def phase1_column(p1, position, name):
    """One Phase 1 count for a column (position is 0-based), or None if it is not there."""
    columns = p1.get("column_stats", [])
    if position is None or position >= len(columns):
        return None
    return columns[position].get(name)


def per_file_row(result, inventory, profile_dir):
    """One row of per_file_checks.csv: the integrity checks and counts for one file."""
    key = result["file"]
    ok = result["status"] == "ok"
    p1_row = inventory.get(key)
    p1 = phase1_checkpoint(profile_dir, key) if p1_row is not None else None
    p1_ok = p1 is not None and p1.get("status") == "ok"

    row = {column: "" for column in FILE_CHECK_COLUMNS}
    row.update({
        "dataset": result["dataset"],
        "file": key,
        "status": result["status"],
        "failure_detail": result["failure_detail"],
        "size_bytes": result["size_bytes"],
        "sha256_phase3": result["sha256"],
        "sha256_phase1": p1_row["sha256"] if p1_row else "",
        "rows_read": result["rows_read"],
        "parsed_rows_phase1": p1_row["parsed_rows"] if p1_row else "",
        "lines_match": yes_no(result["lines_match"]),
        "flush_match": yes_no(result["flush_match"]),
        "blank_rows": result["blank_rows"],
        "malformed_rows": result["malformed_rows"],
        "csv_error_rows": result["csv_error_rows"],
        "has_simhttp": yes_no(result["has_simhttp"]),
        "simhttp_overflow": yes_no(result["simhttp_overflow"]),
    })

    p1_rows = None
    if p1_row and p1_row["parsed_rows"].strip().isdigit():
        p1_rows = int(p1_row["parsed_rows"])
    row["sha256_check"] = (compare(result["sha256"], p1_row["sha256"] if p1_row else None)
                           if ok else "not available")
    row["rows_check"] = compare(result["rows_read"], p1_rows) if ok else "not available"
    row["phase1_rate_check"] = "not available"
    row["phase1_label_check"] = "not available"

    if ok:
        counts = tally(result["combos"])
        row["rows_zero_duration"] = counts["duration_zero"]
        row["bytes_nan"] = counts["bytes_nan"]
        row["bytes_plus_inf"] = counts["bytes_plus_inf"]
        row["bytes_minus_inf"] = counts["bytes_minus_inf"]
        row["packets_nan"] = counts["packets_nan"]
        row["packets_plus_inf"] = counts["packets_plus_inf"]
        row["packets_minus_inf"] = counts["packets_minus_inf"]
        row["rows_non_finite_any"] = counts["any_nonfinite"]
        row["benign_rows"] = counts["benign_rows"]
        row["benign_rows_non_finite"] = counts["benign_any_nonfinite"]
        # Observed in Phase 1: bytes NaN + bytes +inf = packets +inf. Reported only.
        row["count_identity_holds"] = yes_no(
            counts["bytes_nan"] + counts["bytes_plus_inf"] == counts["packets_plus_inf"])

        if p1_ok:
            pairs = []
            for column in ("bytes", "packets"):
                position = result["roles"][column]
                pairs.append((counts[column + "_nan"], phase1_column(p1, position, "missing")))
                pairs.append((counts[column + "_plus_inf"], phase1_column(p1, position, "inf_pos")))
                pairs.append((counts[column + "_minus_inf"], phase1_column(p1, position, "inf_neg")))
            row["phase1_rate_check"] = combine_checks(
                [compare(ours, theirs) for ours, theirs in pairs])

            label_totals = Counter()
            for label, _duration, _rate_bytes, _rate_packets, count in result["combos"]:
                label_totals[label] += count
            p1_labels = p1.get("label_counts", {}).get(str(result["roles"]["label"] + 1))
            row["phase1_label_check"] = compare(dict(label_totals), p1_labels)

    failed = [row[name] for name in ("sha256_check", "rows_check",
                                     "phase1_rate_check", "phase1_label_check")]
    row["all_checks_passed"] = yes_no(ok and result["lines_match"]
                                      and result["flush_match"] and "NO" not in failed)
    return row

# ----------------------------------------------------------------
# Report files
# ----------------------------------------------------------------

def write_duration_report(table, path):
    """Flow Duration classes for each dataset and label."""
    columns = (["dataset", "label", "label_is_benign", "rows"]
               + ["duration_" + name for name in DURATION_CLASSES]
               + ["zero_duration_share"])
    rows = []
    for (dataset, label), counts in sorted(table.items()):
        row = {
            "dataset": dataset,
            "label": label,
            "label_is_benign": is_benign(label),
            "rows": counts["rows"],
            "zero_duration_share": share(counts["duration_zero"], counts["rows"]),
        }
        for name in DURATION_CLASSES:
            row["duration_" + name] = counts["duration_" + name]
        rows.append(row)
    write_csv(path, columns, rows)


def write_rate_report(table, path):
    """Flow Bytes/s and Flow Packets/s classes for each dataset and label."""
    columns = ["dataset", "label", "label_is_benign", "rows"]
    for column in ("bytes", "packets"):
        columns += [column + "_" + name for name in RATE_REPORT_CLASSES]
        columns.append(column + "_nonfinite_share")
    rows = []
    for (dataset, label), counts in sorted(table.items()):
        total = counts["rows"]
        row = {"dataset": dataset, "label": label,
               "label_is_benign": is_benign(label), "rows": total}
        for column in ("bytes", "packets"):
            for name in RATE_REPORT_CLASSES:
                row[column + "_" + name] = counts[column + "_" + name]
            nonfinite = sum(counts[column + "_" + name] for name in ("nan", "plus_inf", "minus_inf"))
            row[column + "_nonfinite_share"] = share(nonfinite, total)
        rows.append(row)
    write_csv(path, columns, rows)


def write_crosstab(combos, path):
    """Rows for each yes/no combination of: zero duration, non-finite bytes, non-finite packets."""
    flags = Counter()
    label_totals = Counter()
    for (dataset, label, duration, rate_bytes, rate_packets), count in combos.items():
        key = (dataset, label,
               yes_no(duration == "zero"),
               yes_no(rate_bytes in NONFINITE),
               yes_no(rate_packets in NONFINITE))
        flags[key] += count
        label_totals[(dataset, label)] += count
    columns = ["dataset", "label", "label_is_benign", "duration_is_zero",
               "bytes_is_nonfinite", "packets_is_nonfinite", "rows", "share_of_label_rows"]
    rows = []
    for (dataset, label, dz, bn, pn), count in sorted(flags.items()):
        rows.append({
            "dataset": dataset, "label": label, "label_is_benign": is_benign(label),
            "duration_is_zero": dz, "bytes_is_nonfinite": bn, "packets_is_nonfinite": pn,
            "rows": count, "share_of_label_rows": share(count, label_totals[(dataset, label)]),
        })
    write_csv(path, columns, rows)


def write_simhttp_reports(sim, table, label_path, totals_path):
    """SimillarHTTP values per label, and per dataset. Most frequent first."""
    label_columns = ["dataset", "label", "label_is_benign", "simillarhttp_value",
                     "rows", "share_of_label_rows"]
    label_rows = []
    for (dataset, label, value), count in sorted(
            sim.items(), key=lambda item: (item[0][0], item[0][1], -item[1], item[0][2])):
        label_total = table.get((dataset, label), Counter())["rows"]
        label_rows.append({
            "dataset": dataset, "label": label, "label_is_benign": is_benign(label),
            "simillarhttp_value": value, "rows": count,
            "share_of_label_rows": share(count, label_total),
        })
    write_csv(label_path, label_columns, label_rows)

    per_value = Counter()
    for (dataset, _label, value), count in sim.items():
        per_value[(dataset, value)] += count
    counted = Counter()
    for (dataset, _value), count in per_value.items():
        counted[dataset] += count
    total_columns = ["dataset", "simillarhttp_value", "parses_as_number",
                     "rows", "share_of_counted_rows"]
    total_rows = []
    for (dataset, value), count in sorted(
            per_value.items(), key=lambda item: (item[0][0], -item[1], item[0][1])):
        total_rows.append({
            "dataset": dataset, "simillarhttp_value": value,
            "parses_as_number": yes_no(parses_as_number(value)),
            "rows": count, "share_of_counted_rows": share(count, counted[dataset]),
        })
    write_csv(totals_path, total_columns, total_rows)

# ----------------------------------------------------------------
# Summary text
# ----------------------------------------------------------------

def explain_verdict(c):
    """Whether the counts support 'zero duration causes the non-finite rates'."""
    if c["bytes_nonfinite"] == 0 and c["packets_nonfinite"] == 0:
        return "no non-finite rate values in these rows, so nothing to explain"
    if (c["bytes_nonfinite"] == c["bytes_nonfinite_zero"]
            and c["packets_nonfinite"] == c["packets_nonfinite_zero"]
            and c["zero_with_finite_rate"] == 0):
        return "SUPPORTED by these counts (rows occur together; this is not proof of cause)"
    return "NOT FULLY SUPPORTED: see A to D above"


def summary_part_1(results, skipped, combos, table, file_rows, datasets):
    """Sections 1 to 4 of summary.txt."""
    lines = []
    add = lines.append
    overall = tally(rows_of(combos))
    ok_results = [r for r in results if r["status"] == "ok"]

    add("PHASE 3 SUMMARY - zero flow duration and non-finite flow rates")
    add("Read-only check: no raw file was changed, cleaned, dropped or replaced.")
    add("")
    add("Files: " + str(len(results)) + " | read to the end: " + str(len(ok_results))
        + " | skipped: " + str(len(skipped)))
    add("Rows analysed: " + fmt_count(overall["rows"])
        + " (same row rule as Phase 1 'parsed_rows')")
    for result in skipped:
        add("  SKIPPED: " + result["file"] + " - " + result["failure_detail"])
    add("")

    add("1. ZERO FLOW DURATION (Flow Duration = 0)")
    for dataset in datasets:
        c = tally(rows_of(combos, dataset))
        add("   " + dataset + ": " + n_of(c["duration_zero"], c["rows"]))
    add("   All datasets: " + n_of(overall["duration_zero"], overall["rows"]))
    add("   Counts per label: duration_by_label.csv")
    add("")

    add("2. NON-FINITE FLOW RATES (number of rows)")
    for dataset in datasets:
        c = tally(rows_of(combos, dataset))
        add("   " + dataset + " (rows: " + fmt_count(c["rows"]) + ")")
        add("     Flow Bytes/s:   NaN " + fmt_count(c["bytes_nan"])
            + " | +inf " + fmt_count(c["bytes_plus_inf"])
            + " | -inf " + fmt_count(c["bytes_minus_inf"]))
        add("     Flow Packets/s: NaN " + fmt_count(c["packets_nan"])
            + " | +inf " + fmt_count(c["packets_plus_inf"])
            + " | -inf " + fmt_count(c["packets_minus_inf"]))
    add("   Counts per label: flow_rates_by_label.csv")
    add("")

    identity_yes = sum(1 for row in file_rows if row["count_identity_holds"] == "yes")
    identity_files = len(ok_results)
    add("3. DOES ZERO DURATION EXPLAIN THE NON-FINITE VALUES?")
    add("   Non-finite = NaN, +inf or -inf. If zero duration causes them, every non-finite")
    add("   row should have zero duration (tests A and B), and no zero-duration row should")
    add("   have a finite rate (test C).")
    for dataset in datasets:
        c = tally(rows_of(combos, dataset))
        add("   " + dataset)
        add("     A. non-finite Flow Bytes/s rows with zero duration: "
            + n_of(c["bytes_nonfinite_zero"], c["bytes_nonfinite"]))
        add("     B. non-finite Flow Packets/s rows with zero duration: "
            + n_of(c["packets_nonfinite_zero"], c["packets_nonfinite"]))
        add("     C. zero-duration rows with a finite rate (expected 0): "
            + fmt_count(c["zero_with_finite_rate"]))
        add("     D. non-finite rows (either column) with non-zero duration: "
            + fmt_count(c["any_nonfinite"] - c["any_nonfinite_zero"]))
        add("     Verdict: " + explain_verdict(c))
    add("   Count identity seen in Phase 1 (bytes NaN + bytes +inf = packets +inf) holds in "
        + str(identity_yes) + " of " + str(identity_files) + " files.")
    add("")

    add("4. BENIGN ROWS AND LABELS")
    benign_share = {}
    for dataset in datasets:
        c = tally(rows_of(combos, dataset))
        add("   " + dataset + ": benign rows " + fmt_count(c["benign_rows"])
            + "; benign rows with a non-finite rate: "
            + n_of(c["benign_any_nonfinite"], c["benign_rows"]))
        if c["benign_rows"]:
            benign_share[dataset] = c["benign_any_nonfinite"] / c["benign_rows"]
        ranked = sorted(
            [(key, counts) for key, counts in table.items()
             if key[0] == dataset and counts["any_nonfinite"] > 0],
            key=lambda item: -item[1]["any_nonfinite"])[:5]
        for (_dataset, label), counts in ranked:
            kind = "benign" if is_benign(label) == "yes" else "non-benign"
            add("     " + show(label) + " (" + kind + "): "
                + n_of(counts["any_nonfinite"], counts["rows"]) + " affected")
    add("")
    return lines, benign_share

def summary_part_2(results, sim, file_rows, benign_share, datasets):
    """Sections 5 to 8 of summary.txt."""
    lines = []
    add = lines.append

    add("5. SIMILLARHTTP (distinct values and how often they occur)")
    sim_totals = Counter()
    for (dataset, _label, value), count in sim.items():
        sim_totals[(dataset, value)] += count
    overflow = sorted({r["dataset"] for r in results if r["simhttp_overflow"]})
    any_simhttp = False
    for dataset in datasets:
        if not any(r["has_simhttp"] for r in results
                   if r["dataset"] == dataset and r["status"] == "ok"):
            continue
        any_simhttp = True
        values = sorted(
            [(value, count) for (ds, value), count in sim_totals.items() if ds == dataset],
            key=lambda item: -item[1])
        counted = sum(count for _value, count in values)
        odd = [(value, count) for value, count in values if not parses_as_number(value)]
        add("   " + dataset + ": distinct values " + fmt_count(len(values))
            + "; rows counted " + fmt_count(counted)
            + "; values that do not parse as numbers: " + fmt_count(len(odd))
            + " distinct, " + fmt_count(sum(count for _value, count in odd)) + " rows")
        add("     Top 10 values (value: rows):")
        for value, count in values[:10]:
            add("       " + repr(value) + ": " + fmt_count(count)
                + " (" + fmt_share(count, counted) + ")")
    if not any_simhttp:
        add("   No SimillarHTTP column was found in any file.")
    if overflow:
        add("   WARNING: distinct-value counting stopped early for: " + ", ".join(overflow)
            + ". The list is incomplete for these datasets.")
    add("   Full lists: simillarhttp_totals.csv and simillarhttp_by_label.csv")
    add("")

    add("6. INTEGRITY CHECKS")
    checks = [
        ("sha256_check", "SHA-256 of each raw file vs Phase 1"),
        ("rows_check", "rows read vs Phase 1 parsed_rows"),
        ("phase1_rate_check", "NaN/+inf/-inf counts vs Phase 1 (per column)"),
        ("phase1_label_check", "label counts vs Phase 1"),
    ]
    for column, text in checks:
        counts = Counter(row[column] for row in file_rows)
        add("   " + text + ": yes " + str(counts["yes"]) + " | NO " + str(counts["NO"])
            + " | not available " + str(counts["not available"]))
        bad = [row["file"] for row in file_rows if row[column] == "NO"]
        if bad:
            add("     NO for: " + ", ".join(bad))
    internal = sum(1 for row in file_rows
                   if row["lines_match"] == "yes" and row["flush_match"] == "yes")
    add("   Line counts and row counts agree inside this script: "
        + str(internal) + " of " + str(len(file_rows)) + " files")
    add("   'not available' means no Phase 1 result exists for that file or column.")
    add("   Raw files were opened in read-only binary mode. Nothing was written to the raw folder.")
    add("")

    add("7. OPTIONS FOR DECISION 15 (non-finite flow rates). Nothing has been applied.")
    add("   A. Keep these rows and values as they are in the raw files. Handle the values")
    add("      inside preprocessing, after the train/test split, using training data only.")
    add("   B. Drop every row with a non-finite Flow Bytes/s or Flow Packets/s value.")
    add("      Simple, but it removes rows from every label that has them.")
    add("   C. Keep every row. Turn non-finite values into missing values (NaN), then fill")
    add("      them using statistics from the training split only. Document the fill rule.")
    add("")
    too_many = [dataset for dataset, value in sorted(benign_share.items()) if value > 0.05]
    if too_many:
        add("   Provisional recommendation: more than 5% of benign rows have a non-finite rate in")
        add("   " + ", ".join(too_many) + ". Option B would remove a noticeable share of them there.")
        add("   Prefer A or C for those datasets until the per-label tables have been reviewed.")
    else:
        add("   Provisional recommendation: no dataset has more than 5% of benign rows affected,")
        add("   so option B would remove few benign rows. It is still your decision. Option C")
        add("   keeps every row.")
    add("   The 5% level is a review threshold chosen for this summary, not a value from the paper.")
    add("")

    add("8. LIMITATIONS")
    add("   Counts describe the raw files as they were read here. Nothing was corrected.")
    add("   Zero duration and non-finite rates occur together. The tests above show consistency,")
    add("   not cause.")
    add("   The Phase 1 comparison uses the same definitions as this script. It shows that both")
    add("   read the same values the same way. It cannot detect a wrong source file.")
    add("   Labels are grouped by exact text (spaces and capitals kept), as in Phase 1.")
    add("   Label-file mismatches found in Phase 1 are not corrected here.")
    add("   Distinct SimillarHTTP pairs are capped per run; see the warning in section 5 if it applied.")
    add("   Text cells in other columns (Flow ID, IPs, Timestamp) are not analysed.")
    return lines


def summary_text(results, skipped, combos, sim, table, file_rows):
    """The whole of summary.txt. Every number in it is computed from the data read."""
    datasets = sorted({r["dataset"] for r in results})
    lines, benign_share = summary_part_1(results, skipped, combos, table, file_rows, datasets)
    lines += summary_part_2(results, sim, file_rows, benign_share, datasets)
    return "\n".join(lines) + "\n"

# ----------------------------------------------------------------
# Running the whole check
# ----------------------------------------------------------------

def build_reports(results, report_dir, profile_dir, inventory):
    """Add up the counts, compare them with Phase 1, and write every report.

    Returns the summary text, the skipped files, and the checks that did not match.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    skipped = [r for r in results if r["status"] != "ok"]

    combos = Counter()
    sim = Counter()
    for result in results:
        if result["status"] != "ok":
            continue
        for label, duration, rate_bytes, rate_packets, count in result["combos"]:
            combos[(result["dataset"], label, duration, rate_bytes, rate_packets)] += count
        for label, value, count in result["simhttp"]:
            sim[(result["dataset"], label, value)] += count

    table = tally_by_label(combos)
    file_rows = [per_file_row(result, inventory, profile_dir) for result in results]

    write_duration_report(table, report_dir / "duration_by_label.csv")
    write_rate_report(table, report_dir / "flow_rates_by_label.csv")
    write_crosstab(combos, report_dir / "zero_duration_crosstab.csv")
    write_simhttp_reports(sim, table, report_dir / "simillarhttp_by_label.csv",
                          report_dir / "simillarhttp_totals.csv")
    write_csv(report_dir / "per_file_checks.csv", FILE_CHECK_COLUMNS, file_rows)
    write_csv(report_dir / "scan_errors.csv", ERROR_COLUMNS,
              [error for result in results for error in result["errors"]])

    text = summary_text(results, skipped, combos, sim, table, file_rows)
    (report_dir / "summary.txt").write_text(text, encoding="utf-8")

    problems = [row for row in file_rows
                if "NO" in (row["sha256_check"], row["rows_check"],
                            row["phase1_rate_check"], row["phase1_label_check"])]
    return text, skipped, problems


def run(args):
    """Do the whole job. Returns 0 if everything passed, 2 if a file was skipped or a check did not match, 1 on a setup error."""
    started = time.time()
    raw_root = Path(args.raw_root).resolve()
    results_dir = Path(args.results).resolve()
    profile_dir = Path(args.profile).resolve()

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
        safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.only)
        report_dir = results_dir / ("only_" + safe_name)
        print("Test run: checking " + str(len(selected)) + " file(s). Reports go to: "
              + str(report_dir))

    if not (profile_dir / "file_inventory.csv").exists():
        print("NOTE: no Phase 1 results at " + str(profile_dir)
              + ". Comparisons with Phase 1 will show 'not available'.")
    inventory = read_phase1(profile_dir)

    results = []
    for number, item in enumerate(selected, start=1):
        prefix = "[" + str(number) + "/" + str(len(selected)) + "] " + item["key"]
        saved = None if args.fresh else load_checkpoint(results_dir, item)
        if saved is not None:
            print(prefix + " - using saved result (add --fresh to read it again)")
            results.append(saved)
            continue
        print(prefix + " - reading ...", flush=True)
        result = scan_file(item, args.chunk_size)
        save_checkpoint(results_dir, result)
        print("    rows=" + fmt_count(result["rows_read"]) + "  status=" + result["status"]
              + "  seconds=" + str(result["seconds"]), flush=True)
        results.append(result)

    text, skipped, problems = build_reports(results, report_dir, profile_dir, inventory)

    print("")
    print(text)
    print("Reports written to: " + str(report_dir))
    print("Time taken: " + str(round((time.time() - started) / 60, 1)) + " minutes")
    if skipped:
        print("Files that could not be read to the end: " + str(len(skipped)))
    if problems:
        print("Checks that did NOT match (see per_file_checks.csv): " + str(len(problems)))
    return 0 if not skipped and not problems else 2


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: read-only check of Flow Duration and flow-rate values. "
                    "The raw files are never changed.")
    parser.add_argument("--raw-root", default=str(DEFAULT_RAW_ROOT),
                        help="folder with the raw data (default: data\\raw in the project)")
    parser.add_argument("--results", default=str(DEFAULT_RESULTS),
                        help="folder for the reports (default: results\\phase3 in the project)")
    parser.add_argument("--profile", default=str(DEFAULT_PROFILE),
                        help="folder with the Phase 1 reports, used for comparisons "
                             "(default: results\\profile in the project)")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="records held in memory at once (default 200000)")
    parser.add_argument("--only", default="",
                        help="test run: check only files whose path contains this text, "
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

