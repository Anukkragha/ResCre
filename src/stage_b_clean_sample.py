"""
Stage B: clean the 36 raw CSV files and draw the reproduction sample.

What this script does. It reads every raw file ONCE, read-only, in chunks of
200,000 records:

  1. Removes repeated header rows (decision 16).
  2. Removes benign rows with a negative Flow Duration (decision 17).
     Excluded attack labels are skipped and counted per label (binary task only).
  3. Drops identifier columns (decision 3), the approved constant columns
     (decision 21, read from results/stage_a/constant_columns.csv) and the
     second Fwd Header Length copy in CICIDS2017 after a full-row check
     (decision 20). SimillarHTTP stays in the cleaned data but is not a model
     input (decision 18).
  4. Replaces +inf with NaN (decision 15). NaN is kept. The median fill comes
     later, after the split.
  5. Draws the sample: 10,000 benign + 10,000 DDoS per dataset, seed 42
     (decisions 6 and 13, approval A). The DDoS labels share the 10,000 rows
     equally; small labels are taken whole.
  6. Counts duplicate rows in the sample and reports conflicting labels.
     Nothing is removed (decision 19; duplicates are checked in the sample only).

Only the sample is saved, not the full cleaned data.

How the sample is drawn in one pass (explained for beginners):
  Every row gets a fixed pseudo-random number ("priority") computed from the
  seed, its file name and its line number. For each group (benign, or one
  DDoS label) the script keeps the 10,000 rows with the smallest priority.
  When the pass is finished the label counts are known, so each label's quota
  is worked out, and the quota is taken from the front of its group. Every
  quota is at most 10,000, so the kept rows are always enough. The result is
  a uniform random sample that is the same on every run, whatever the chunk size.

Run from the project folder in VS Code's PowerShell terminal:
    python src\\stage_b_clean_sample.py

Exit codes: 0 = PASS, 1 = setup problem (nothing was processed),
            2 = FAIL or stopped (the reports are written; no sample is saved).
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

# Stop Python from writing __pycache__ into the src folder.
sys.dont_write_bytecode = True

# The same raw-file reader and label rules as Phases 1-3 and Stage A.
from profile_full import (
    CHUNK_SIZE,
    DEFAULT_RAW_ROOT,
    PROJECT_ROOT,
    RawLines,
    discover_files,
    write_csv,
)
from stage_a_audit import (
    DATASET_ORDER,
    DEFAULT_CONFIG,
    EXPECTED_NEGATIVE_BENIGN,
    EXPECTED_ROLE_ROWS,
    EXPECTED_ROWS,
    LAYOUT,
    ROLE_BENIGN,
    ROLE_DDOS,
    ROLE_EXCLUDED,
    ROLE_HEADER,
    UnknownLabel,
    build_label_roles,
    classify_cells,
    column_keys,
    find_one,
    fmt,
    iter_numbered_records,
    label_like,
    load_config,
    negative_mask,
    resolve_label,
)


# ----------------------------------------------------------------
# Settings
# ----------------------------------------------------------------

SCRIPT_VERSION = "1"                       # change if the meaning of a saved result changes
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"
DEFAULT_CONSTANTS = DEFAULT_RESULTS_ROOT / "stage_a" / "constant_columns.csv"

# Folder names for the saved outputs (data/processed/<folder>/ and results/<folder>/).
FOLDER_OF = {"CICIDS2017": "cicids2017", "CICIDS2018": "cicids2018", "CICDDoS2019": "cicddos2019"}
GROUP_TO_DATASET = {"cicids2017": "CICIDS2017", "cicids2018": "CICIDS2018",
                    "cicddos2019": "CICDDoS2019"}

# Stage A's constant-column list must have exactly these counts (approved 2026-12-26).
EXPECTED_CONSTANTS = {"CICIDS2017": 8, "CICIDS2018": 8, "CICDDoS2019": 12}

# Names that are the same column in different years (lower case, spaces trimmed).
IDENTIFIER_ALIASES = {"src ip": "source ip", "dst ip": "destination ip",
                      "src port": "source port", "dst port": "destination port"}
SIMHTTP = "simillarhttp"
FWD_COPY = "fwd header length"             # the only repeated name approved (decision 20)
FWD_DATASET = "CICIDS2017"

MAX_LOG_ROWS = 200_000                     # safety limit for the removed-rows log
MAX_TEXT_EXAMPLES = 3                      # example text cells kept per column
LINE_LIMIT = 2 ** 32                       # line numbers must fit in the priority key


class StopRun(Exception):
    """Stage B stops at once for a problem that has no approved rule. Reports are still written."""


# ----------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------

def yes(flag):
    return "yes" if flag else "no"


def splitmix64(values):
    """A fixed scrambling function for 64-bit numbers. The same input always gives the same output.

    The overflow past 64 bits is intended. numpy wraps it around silently for arrays.
    """
    with np.errstate(over="ignore"):
        z = values + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def seed_mix(seed):
    """The seed turned into one mixed 64-bit number."""
    return splitmix64(np.array([seed], dtype=np.uint64))[0]


def row_priorities(rowkeys, mixed_seed):
    """One priority per row. Smaller = picked earlier. Depends only on the seed, file and line."""
    return splitmix64(rowkeys ^ mixed_seed)


def normalize_approved(name):
    """'Fwd Header Length (second copy)' -> 'fwd header length (copy 2)', to match column_keys()."""
    suffix = " (second copy)"
    if name.endswith(suffix):
        return name[: -len(suffix)].strip().lower() + " (copy 2)"
    return name.strip().lower()


def load_constants(path):
    """Read Stage A's constant-column list. Returns {dataset: {key: display name}}."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    approved = {name: {} for name in DATASET_ORDER}
    for row in rows:
        dataset = row["dataset"].strip()
        if dataset not in approved:
            raise ValueError("unknown dataset in constant_columns.csv: " + ascii(dataset))
        name = row["column_name"].strip()
        key = normalize_approved(name)
        if key in approved[dataset]:
            raise ValueError("column listed twice in constant_columns.csv: " + ascii(name))
        approved[dataset][key] = name
    return approved


def water_fill(counts, total):
    """Share `total` sample rows between labels (approval A).

    Labels are sorted by count (ties by name). A label whose count fits inside
    the even share of what is left is taken whole. At the first label that does
    not fit, all labels still left share the remaining rows evenly, and the
    extra rows go to the first of them in alphabetical order.
    Returns a list of (label, quota, method).
    """
    order = sorted(counts, key=lambda name: (counts[name], name))
    remaining = total
    steps = []
    for index, name in enumerate(order):
        left = len(order) - index
        share = remaining // left
        if counts[name] <= share:
            steps.append((name, counts[name], "taken whole"))
            remaining -= counts[name]
            continue
        rest = sorted(order[index:])
        base, extra = divmod(remaining, len(rest))
        for position, rest_name in enumerate(rest):
            if position < extra:
                steps.append((rest_name, base + 1, "even share, +1 extra"))
            else:
                steps.append((rest_name, base, "even share"))
        break
    return steps


def new_stats():
    """Empty counters for one column, over the kept rows only."""
    return {"missing": 0, "plus_inf": 0, "minus_inf": 0, "text": 0, "finite": 0,
            "min": None, "max": None, "text_examples": []}


def add_stats(stats, cls, kept):
    """Add one chunk's counts for the kept rows. Returns this chunk's inf and text counts."""
    chunk = {"plus_inf": int((cls["plus_inf"] & kept).sum()),
             "minus_inf": int((cls["minus_inf"] & kept).sum()),
             "text": int((cls["text"] & kept).sum())}
    stats["missing"] += int((cls["missing"] & kept).sum())
    stats["plus_inf"] += chunk["plus_inf"]
    stats["minus_inf"] += chunk["minus_inf"]
    stats["text"] += chunk["text"]
    finite = cls["finite"] & kept
    stats["finite"] += int(finite.sum())
    if finite.any():
        low = float(cls["number"][finite].min())
        high = float(cls["number"][finite].max())
        stats["min"] = low if stats["min"] is None else min(stats["min"], low)
        stats["max"] = high if stats["max"] is None else max(stats["max"], high)
    if chunk["text"] and len(stats["text_examples"]) < MAX_TEXT_EXAMPLES:
        for value in cls["stripped"][cls["text"] & kept][:20]:
            text = str(value)[:200]
            if text not in stats["text_examples"] and len(stats["text_examples"]) < MAX_TEXT_EXAMPLES:
                stats["text_examples"].append(text)
    return chunk


def constant_ok(stats):
    """Stage A's rule: no text, and at most one numeric value (or none at all)."""
    return stats["text"] == 0 and (stats["finite"] == 0 or stats["min"] == stats["max"])


def add_removed(run, file_key, line_no, action, reason, label, duration_text):
    """One row for removed_rows_log.csv (capped, with an overflow flag)."""
    if len(run["removed"]) >= MAX_LOG_ROWS:
        run["removed_overflow"] = True
        return
    run["removed"].append({"file": file_key, "physical_line": int(line_no), "action": action,
                           "reason": reason, "label": str(label),
                           "flow_duration_text": str(duration_text)[:200]})


def label_entry(ds, label, role):
    """Counters for one label text in one dataset (created on first use)."""
    entry = ds["labels"].get(label)
    if entry is None:
        entry = {"role": role, "rows": 0, "negative": 0, "removed": 0, "kept": 0,
                 "excluded": 0, "trimmed": False}
        ds["labels"][label] = entry
    return entry


def run_group(raw_label, role_of):
    """The group a kept row belongs to: 'benign', or the DDoS label without its spaces at the ends."""
    role, _trimmed = role_of[raw_label]
    return "benign" if role == ROLE_BENIGN else raw_label.strip()


# ----------------------------------------------------------------
# Deciding what happens to each column of one file
# ----------------------------------------------------------------

def plan_columns(header, ds_name, identifier_names, approved_keys, file_key):
    """Work out the role of each column in one file. Columns are matched by name, not by position.

    Any repeated column name other than the approved Fwd Header Length copy stops the run.
    An approved constant column that is also an identifier also stops the run.
    """
    label_positions = [p for p, name in enumerate(header) if name.strip().lower() == "label"]
    if len(label_positions) != 1:
        raise StopRun(file_key + ": expected exactly one Label column, found "
                      + str(len(label_positions)))
    duration_pos = find_one(header, "flow duration")
    if duration_pos is None:
        raise StopRun(file_key + ": column 'Flow Duration' not found")
    keys, names, pairs = column_keys(header)
    simhttp_pos = find_one(header, SIMHTTP)

    dup_later = {}
    for later_key, first, later in pairs:
        base = later_key.rsplit(" (copy ", 1)[0]
        if base != FWD_COPY or ds_name != FWD_DATASET:
            raise StopRun(file_key + ": repeated column name not approved: '" + names[later]
                          + "' (columns " + str(first + 1) + " and " + str(later + 1) + ")")
        dup_later[later_key] = (first, later)

    missing = [key for key in approved_keys if key not in keys]
    if missing:
        raise StopRun(file_key + ": approved constant column(s) not found: "
                      + ", ".join(approved_keys[k] for k in missing))

    columns = []
    for position, key in enumerate(keys):
        if position == label_positions[0]:
            role, reason = "label (target)", "Label column; becomes the binary label"
        elif (position == 0 and key in ("", "unnamed: 0")) or \
                IDENTIFIER_ALIASES.get(key, key) in identifier_names:
            role, reason = "identifier (dropped)", "config identifier_columns (decisions 3 and E)"
        elif key in dup_later:
            role, reason = "repeated column (dropped)", "decision 20: second copy, full-row check passed"
        elif key in approved_keys:
            role, reason = "constant (dropped)", "approved list from Stage A (decision 21)"
        elif position == simhttp_pos:
            role, reason = "SimillarHTTP (cleaned data only)", "decision 18: not a model input"
        else:
            role, reason = "model input", ""
        columns.append({"position": position, "key": key, "name": names[position],
                        "role": role, "reason": reason})

    for column in columns:
        if column["key"] in approved_keys and column["role"] != "constant (dropped)":
            raise StopRun(file_key + ": approved constant '" + approved_keys[column["key"]]
                          + "' is also treated as " + column["role"] + ". Stopped to be safe.")

    return {
        "label_pos": label_positions[0],
        "duration_pos": duration_pos,
        "simhttp_pos": simhttp_pos,
        "columns": columns,
        "features": [c for c in columns if c["role"] == "model input"],
        "constants": {c["key"]: c["position"] for c in columns if c["role"] == "constant (dropped)"},
        "dups": [(key, first, later) for key, (first, later) in dup_later.items()],
        "identifiers": [c["name"] for c in columns if c["role"] == "identifier (dropped)"],
        "dropped_repeats": [c["name"] for c in columns if c["role"] == "repeated column (dropped)"],
    }


# ----------------------------------------------------------------
# Counting and cleaning one chunk
# ----------------------------------------------------------------

def process_chunk(batch, batch_lines, fctx, ds, fs, run):
    """Clean and count one chunk of up to 200,000 records, and keep the sample candidates."""
    n = len(batch)
    columns = list(zip(*batch))                    # one tuple of text cells per column
    header = fctx["header"]
    label_cells = np.array(columns[fctx["label_pos"]], dtype=object)

    # 1. Repeated header rows (decision 16).
    exact = np.fromiter((record == header for record in batch), dtype=bool, count=n)
    label_copy = pd.Series(label_cells, dtype=object).str.strip().str.lower().eq("label").to_numpy()
    header_copy = exact | label_copy

    # 2. Role of each label text, from config.yaml. An unknown label stops the run.
    role_of = {}
    for value in pd.unique(label_cells[~header_copy]):
        role, trimmed = resolve_label(value, run["roles"])
        if role is None:
            first = int(np.flatnonzero((label_cells == value) & ~header_copy)[0])
            raise UnknownLabel(value, batch_lines[first])
        role_of[value] = (role, trimmed)
    row_role = np.array([ROLE_HEADER if hc else role_of[v][0]
                         for v, hc in zip(label_cells, header_copy)], dtype=object)

    # 3. Negative Flow Duration (finite numbers below zero).
    duration_cells = columns[fctx["duration_pos"]]
    negative = negative_mask(classify_cells(pd.Series(duration_cells, dtype=object)))
    is_benign = row_role == ROLE_BENIGN
    is_ddos = row_role == ROLE_DDOS
    is_excluded = row_role == ROLE_EXCLUDED
    neg_benign = is_benign & negative                       # decision 17: removed
    neg_ddos = is_ddos & negative
    if neg_ddos.any():                                       # no approved rule: stop and ask
        i = int(np.flatnonzero(neg_ddos)[0])
        raise StopRun(fs["file"] + " line " + str(batch_lines[i])
                      + ": negative Flow Duration in a DDoS row (no approved rule): "
                      + repr(duration_cells[i]))
    kept = (is_benign | is_ddos) & ~neg_benign
    removed = header_copy | neg_benign

    # 4. Counts per label, and per file and dataset.
    table = pd.DataFrame({"label": label_cells, "negative": negative, "removed": removed,
                          "kept": kept, "excluded": is_excluded})
    sums = table.groupby("label", sort=False)[["negative", "removed", "kept", "excluded"]].sum()
    sizes = table.groupby("label", sort=False).size()
    for label, size in sizes.items():
        if label_like(label):
            role, trimmed = ROLE_HEADER, False
        else:
            role, trimmed = role_of[label]
        entry = label_entry(ds, label, role)
        entry["rows"] += int(size)
        entry["negative"] += int(sums.at[label, "negative"])
        entry["removed"] += int(sums.at[label, "removed"])
        entry["kept"] += int(sums.at[label, "kept"])
        entry["excluded"] += int(sums.at[label, "excluded"])
        if trimmed:
            entry["trimmed"] = True
    ds["rows_by_role"][ROLE_BENIGN] += int(is_benign.sum())
    ds["rows_by_role"][ROLE_DDOS] += int(is_ddos.sum())
    ds["rows_by_role"][ROLE_EXCLUDED] += int(is_excluded.sum())
    ds["rows_by_role"][ROLE_HEADER] += int(header_copy.sum())
    ds["negative_benign"] += int(neg_benign.sum())
    ds["excluded_rows"] += int(is_excluded.sum())
    fs["benign_rows"] += int(is_benign.sum())
    fs["ddos_rows"] += int(is_ddos.sum())
    fs["excluded_rows"] += int(is_excluded.sum())
    fs["header_copies"] += int(header_copy.sum())
    fs["negative_benign"] += int(neg_benign.sum())
    fs["kept_rows"] += int(kept.sum())

    # 5. Log the removed rows (header copies and negative benign rows).
    for i in np.flatnonzero(header_copy):
        reason = "exact copy of the header" if exact[i] else "Label cell says Label"
        add_removed(run, fs["file"], batch_lines[i], "removed (decision 16)", reason,
                    label_cells[i], duration_cells[i])
    for i in np.flatnonzero(neg_benign):
        add_removed(run, fs["file"], batch_lines[i], "removed (decision 17)",
                    "negative Flow Duration in a benign row", label_cells[i], duration_cells[i])

    # 6. Model inputs: +inf becomes NaN (decision 15). -inf or text stops the run (no approved rule).
    m = len(fctx["feature_pos"])
    cleaned = np.empty((n, m), dtype=float)
    for j, key in enumerate(ds["features"]):
        cls = classify_cells(pd.Series(columns[fctx["feature_pos"][j]], dtype=object))
        chunk = add_stats(ds["stats"][key], cls, kept)
        if chunk["minus_inf"]:
            i = int(np.flatnonzero(cls["minus_inf"] & kept)[0])
            raise StopRun(fs["file"] + " line " + str(batch_lines[i]) + ": -inf in '"
                          + ds["feature_names"][j] + "' (no approved rule)")
        if chunk["text"]:
            i = int(np.flatnonzero(cls["text"] & kept)[0])
            raise StopRun(fs["file"] + " line " + str(batch_lines[i]) + ": text in '"
                          + ds["feature_names"][j] + "': " + repr(cls["stripped"][i])[:80]
                          + " (no approved rule)")
        cleaned[:, j] = np.where(cls["finite"], cls["number"], np.nan)

    # 7. Constant columns: checked on the kept rows (verification only; they are dropped).
    for key, pos in fctx["constants"].items():
        cls = classify_cells(pd.Series(columns[pos], dtype=object))
        add_stats(ds["constant_stats"][key], cls, kept)

    # 8. The second Fwd Header Length copy must equal the first on every data row (decision 20).
    for key, first, later in fctx["dups"]:
        a = pd.Series(columns[first], dtype=object).str.strip().to_numpy()
        b = pd.Series(columns[later], dtype=object).str.strip().to_numpy()
        check_rows = ~header_copy
        differ = check_rows & (a != b)
        fs["repeat_rows_checked"] += int(check_rows.sum())
        fs["repeat_rows_differ"] += int(differ.sum())
        if differ.any():
            i = int(np.flatnonzero(differ)[0])
            raise StopRun(fs["file"] + " line " + str(batch_lines[i]) + ": the two '"
                          + key.rsplit(" (copy ", 1)[0] + "' copies differ ("
                          + repr(a[i])[:60] + " vs " + repr(b[i])[:60]
                          + "). Stopped, as approved (decision 20).")

    # 9. Sample candidates. Keep only rows that could still be in a group's first `cap` by priority.
    kept_idx = np.flatnonzero(kept)
    if kept_idx.size == 0:
        return
    line_numbers = np.asarray(batch_lines, dtype=np.int64)
    rowkeys = (np.uint64(fs["file_hash"]) << np.uint64(32)) | line_numbers.astype(np.uint64)
    priorities = row_priorities(rowkeys, run["seed_mix"])
    kept_groups = np.array([run_group(label_cells[i], role_of) for i in kept_idx], dtype=object)
    cap = run["cap"]
    simhttp_values = (np.array(columns[fctx["simhttp_pos"]], dtype=object)
                      if fctx["simhttp_pos"] is not None else None)
    for group in pd.unique(kept_groups):
        sel = kept_idx[kept_groups == group]
        slot = ds["groups"].setdefault(group, {"count": 0, "frame": None})
        slot["count"] += int(sel.size)
        frame = slot["frame"]
        if frame is not None and len(frame) >= cap:
            sel = sel[priorities[sel] <= frame["prio"].iloc[-1]]
        if sel.size > cap:
            order = np.lexsort((rowkeys[sel], priorities[sel]))
            sel = sel[order[:cap]]
        if sel.size == 0:
            continue
        cand = pd.DataFrame({
            "prio": priorities[sel],
            "rowkey": rowkeys[sel],
            "file": [fs["file"]] * sel.size,
            "line": line_numbers[sel],
            "original_label": label_cells[sel],
            "binary": is_ddos[sel].astype(np.int8),
            "simhttp": simhttp_values[sel] if simhttp_values is not None else [None] * sel.size,
        })
        for j in range(m):
            cand[f"f{j:03d}"] = cleaned[sel, j]
        merged = cand if frame is None else pd.concat([frame, cand], ignore_index=True)
        slot["frame"] = (merged.sort_values(["prio", "rowkey"], kind="mergesort")
                         .head(cap).reset_index(drop=True))


# ----------------------------------------------------------------
# Reading one whole file
# ----------------------------------------------------------------

def scan_file(item, ds, run, chunk_size):
    """Read ONE raw CSV once, read-only, and clean it chunk by chunk. Returns the file's counts."""
    started = time.time()
    path, key = item["path"], item["key"]
    errors = []
    fs = {"file": key, "dataset": ds["name"], "folder": item["group"] + "/" + item["subfolder"],
          "size_bytes": path.stat().st_size, "file_hash": zlib.crc32(key.encode("utf-8")),
          "benign_rows": 0, "ddos_rows": 0, "excluded_rows": 0, "header_copies": 0,
          "negative_benign": 0, "kept_rows": 0, "repeat_rows_checked": 0,
          "repeat_rows_differ": 0, "raw_columns": 0, "status": "failed", "detail": "",
          "sha256": "", "raw_line_count": "", "lines_match": False, "records": 0,
          "blank_rows": 0, "malformed_rows": 0, "csv_error_rows": 0}
    counts = Counter()
    try:
        with path.open("rb") as handle:
            lines = RawLines(handle, key, ds["name"], errors)
            reader = csv.reader(lines)
            try:
                header = next(reader)
            except StopIteration:
                raise StopRun(key + ": the file is empty (no header line)")
            fs["raw_columns"] = len(header)

            plan = plan_columns(header, ds["name"], run["identifier_names"],
                                run["approved"][ds["name"]], key)
            feature_keys = [c["key"] for c in plan["features"]]
            if ds["features"] is None:                       # the first file sets the layout
                ds["features"] = feature_keys
                ds["feature_names"] = [c["name"] for c in plan["features"]]
                ds["stats"] = {k: new_stats() for k in feature_keys}
            elif set(feature_keys) != set(ds["features"]):
                only_here = sorted(set(feature_keys) - set(ds["features"]))
                only_first = sorted(set(ds["features"]) - set(feature_keys))
                raise StopRun(key + ": model input columns differ from the first file of "
                              + ds["name"] + ". Only in this file: " + str(only_here)
                              + ". Only in the first file: " + str(only_first))
            for column in plan["columns"]:                   # for the column plan report
                row = ds["plan_files"].setdefault(column["key"], {
                    "name": column["name"], "role": column["role"],
                    "reason": column["reason"], "files": 0})
                row["files"] += 1
            position = {c["key"]: c["position"] for c in plan["features"]}
            fctx = {"header": header, "label_pos": plan["label_pos"],
                    "duration_pos": plan["duration_pos"], "simhttp_pos": plan["simhttp_pos"],
                    "feature_pos": [position[k] for k in ds["features"]],
                    "constants": plan["constants"], "dups": plan["dups"]}

            batch, batch_lines = [], []
            for record, line_no in iter_numbered_records(
                    reader, len(header), errors, key, ds["name"], counts):
                if line_no >= LINE_LIMIT:
                    raise StopRun(key + ": line number too large for the priority key")
                batch.append(record)
                batch_lines.append(line_no)
                if len(batch) >= chunk_size:
                    process_chunk(batch, batch_lines, fctx, ds, fs, run)
                    batch, batch_lines = [], []
            if batch:
                process_chunk(batch, batch_lines, fctx, ds, fs, run)

        fs["sha256"] = lines.hasher.hexdigest()
        fs["raw_line_count"] = lines.line_count
        fs["lines_match"] = (1 + counts["records"] == lines.line_count)
        fs["status"] = "ok"
        fs["plan"] = plan
    except StopRun as problem:
        fs["status"] = "STOPPED"
        fs["detail"] = str(problem)[:400]
        raise
    except UnknownLabel as problem:
        fs["status"] = "STOPPED"
        fs["detail"] = "unknown label " + ascii(problem.label) + " at line " + str(problem.line_no)
        raise
    except Exception as problem:
        fs["status"] = "FAILED"
        fs["detail"] = str(problem)[:400]
        raise
    finally:
        fs["records"] = counts["records"]
        fs["blank_rows"] = counts["blank_rows"]
        fs["malformed_rows"] = counts["malformed_rows"]
        fs["csv_error_rows"] = counts["csv_error_rows"]
        fs["seconds"] = round(time.time() - started, 1)
        run["errors"].extend(errors)
        run["files"].append(fs)
        ds["records"] += counts["records"]
        ds["skipped_rows"] += counts["malformed_rows"] + counts["blank_rows"] + counts["csv_error_rows"]
    return fs


# ----------------------------------------------------------------
# After the pass: quotas, sample, duplicates and checks
# ----------------------------------------------------------------

def add_check(checks, name, expected, found, ok, note=""):
    """One row for the validation table. ok=None means 'not compared' (test mode)."""
    status = "SKIPPED" if ok is None else ("PASS" if ok else "FAIL")
    checks.append({"check": name, "expected": expected, "found": found,
                   "status": status, "note": note})


def draw_sample(ds, per_class, checks):
    """Work out the quotas, take the rows, and return (sample, allocation, quotas) or (None, ...)."""
    benign = ds["groups"].get("benign", {"count": 0, "frame": None})
    ddos_counts = {g: v["count"] for g, v in ds["groups"].items() if g != "benign"}
    total_ddos = sum(ddos_counts.values())
    add_check(checks, ds["name"] + ": benign rows available",
              "at least " + fmt(per_class), fmt(benign["count"]), benign["count"] >= per_class)
    add_check(checks, ds["name"] + ": DDoS rows available",
              "at least " + fmt(per_class), fmt(total_ddos), total_ddos >= per_class)
    if not ddos_counts or benign["count"] < per_class or total_ddos < per_class:
        return None, [], []

    steps = water_fill(ddos_counts, per_class)
    allocation = [{"dataset": ds["name"], "label": label, "kept_pool_count": ddos_counts[label],
                   "quota": quota, "method": method} for label, quota, method in steps]
    quotas = [("benign", per_class, "benign pool, 10,000 rows by priority")] + \
             [(label, quota, method) for label, quota, method in steps]

    parts = []
    for group, quota, method in quotas:
        frame = ds["groups"][group]["frame"] if group in ds["groups"] else None
        available = 0 if frame is None else len(frame)
        add_check(checks, ds["name"] + ": '" + group + "' has enough rows for its quota",
                  quota, available, available >= quota)
        if frame is None or available < quota:
            return None, allocation, quotas
        take = frame.head(quota).copy()
        take["allocation_group"] = group
        take["group_quota"] = quota
        take["allocation_method"] = method
        parts.append(take)
    sample = pd.concat(parts, ignore_index=True).sort_values(["file", "line"], kind="mergesort")
    sample = sample.reset_index(drop=True)
    sample.insert(0, "sample_id", np.arange(1, len(sample) + 1))
    return sample, allocation, quotas


def sample_outputs(ds, sample):
    """The table saved as data/processed/<folder>/sample_cleaned.csv (the sample only)."""
    out = pd.DataFrame({
        "sample_id": sample["sample_id"].to_numpy(),
        "source_file": sample["file"].to_numpy(),
        "source_line": sample["line"].to_numpy(),
        "original_label": sample["original_label"].to_numpy(),
        "binary_label": sample["binary"].to_numpy(),
    })
    for j, name in enumerate(ds["feature_names"]):
        out[name] = sample["f" + format(j, "03d")].to_numpy()
    if ds["has_simhttp"]:
        out["SimillarHTTP"] = sample["simhttp"].to_numpy()
    return out


def sample_duplicates(ds, sample):
    """Duplicates and conflicts in the sample (approved definition, decision 19).

    Duplicate = the same model inputs (NaN equals NaN, after +inf became NaN).
    Duplicates with different binary labels are conflicts. Nothing is removed.
    """
    feature_cols = ["f" + format(j, "03d") for j in range(len(ds["feature_names"]))]
    any_dup = sample.duplicated(subset=feature_cols, keep=False)
    extra = sample.duplicated(subset=feature_cols, keep="first")
    summary = {"dataset": ds["name"], "sample_rows": len(sample),
               "rows_in_duplicate_groups": int(any_dup.sum()),
               "extra_copies": int(extra.sum()), "duplicate_groups": 0,
               "conflict_groups": 0, "conflict_rows": 0, "attack_label_differs_groups": 0}
    conflict_rows = []
    if any_dup.any():
        dup = sample.loc[any_dup].copy()
        dup["group"] = dup.groupby(feature_cols, dropna=False, sort=False).ngroup()
        summary["duplicate_groups"] = int(dup["group"].nunique())
        per_group = dup.groupby("group")
        binary_counts = per_group["binary"].nunique()
        label_counts = per_group["original_label"].nunique()
        conflict = binary_counts[binary_counts > 1].index
        summary["conflict_groups"] = int(len(conflict))
        summary["conflict_rows"] = int(dup["group"].isin(conflict).sum())
        summary["attack_label_differs_groups"] = int((label_counts > 1).sum())
        for _, row in dup[dup["group"].isin(conflict)].iterrows():
            conflict_rows.append({"dataset": ds["name"], "sample_id": int(row["sample_id"]),
                                  "source_file": row["file"], "source_line": int(row["line"]),
                                  "original_label": row["original_label"],
                                  "binary_label": int(row["binary"]),
                                  "duplicate_group": int(row["group"])})
    return summary, conflict_rows


def dataset_summary_lines(sample, sample_dup):
    """Short lines for the Gate 1 report."""
    lines = ["  sample rows: " + fmt(len(sample)) + " (benign "
             + fmt(int((sample["binary"] == 0).sum())) + ", DDoS "
             + fmt(int((sample["binary"] == 1).sum())) + ")"]
    for group, count in sample.groupby("allocation_group", sort=False).size().items():
        lines.append("    " + group + ": " + fmt(count))
    lines.append("  duplicate rows in the sample: " + fmt(sample_dup["extra_copies"])
                 + " extra copies, " + fmt(sample_dup["rows_in_duplicate_groups"])
                 + " rows in " + fmt(sample_dup["duplicate_groups"]) + " duplicate groups")
    lines.append("  conflicting labels in the sample: " + fmt(sample_dup["conflict_groups"])
                 + " groups, " + fmt(sample_dup["conflict_rows"]) + " rows")
    return lines


def finish_samples(run, per_class, checks):
    """Draw the sample for each dataset that has files, and check it. Returns the sample tables."""
    samples = {}
    for dataset in DATASET_ORDER:
        ds = run["datasets"][dataset]
        if ds["file_count"] == 0:
            continue
        sample, allocation, quotas = draw_sample(ds, per_class, checks)
        ds["allocation"] = allocation
        ds["quotas"] = quotas
        if sample is None:
            ds["summary_lines"] = ["  sample not drawn (see the validation checks)"]
            continue
        sample_dup, conflicts = sample_duplicates(ds, sample)
        run["sample_dup_rows"].append(sample_dup)
        run["conflict_rows"].extend(conflicts)
        ds["summary_lines"] = dataset_summary_lines(sample, sample_dup)

        n_benign = int((sample["binary"] == 0).sum())
        n_ddos = int((sample["binary"] == 1).sum())
        add_check(checks, dataset + ": sample rows = 2 x " + fmt(per_class),
                  fmt(2 * per_class), fmt(len(sample)), len(sample) == 2 * per_class)
        add_check(checks, dataset + ": benign / DDoS rows in the sample",
                  fmt(per_class) + " / " + fmt(per_class), fmt(n_benign) + " / " + fmt(n_ddos),
                  n_benign == per_class and n_ddos == per_class)
        for group, quota, _method in quotas:
            found = int((sample["allocation_group"] == group).sum())
            add_check(checks, dataset + ": sample rows for '" + group + "' equal the quota",
                      quota, found, found == quota)
        add_check(checks, dataset + ": each (file, line) appears once in the sample",
                  "no repeats", "repeats: " + str(int(sample.duplicated(["file", "line"]).sum())),
                  not sample.duplicated(["file", "line"]).any())
        limits = {fs["file"]: fs["raw_line_count"] for fs in run["files"] if fs["status"] == "ok"}
        inside = all(int(line) <= limits.get(f, 0) for f, line in zip(sample["file"], sample["line"]))
        add_check(checks, dataset + ": every sampled line number lies inside its file",
                  "yes", yes(inside), inside)
        out = sample_outputs(ds, sample)
        values = out[ds["feature_names"]].to_numpy(dtype=float)
        infs = int(np.isinf(values).sum())
        add_check(checks, dataset + ": no infinite values in the sample features", 0, infs, infs == 0)

        index = pd.DataFrame({
            "sample_id": sample["sample_id"], "source_file": sample["file"],
            "source_line": sample["line"], "original_label": sample["original_label"],
            "binary_label": sample["binary"], "allocation_group": sample["allocation_group"],
            "group_quota": sample["group_quota"], "allocation_method": sample["allocation_method"]})
        samples[dataset] = (out, index, FOLDER_OF[dataset])
    return samples


def add_run_checks(run, checks, stopped, test_mode, approved):
    """The checks that come from the full pass (file level and dataset level)."""
    add_check(checks, "folder layout and file count", "36", str(run["files_total"]), True)
    counts_ok = all(len(approved[d]) == EXPECTED_CONSTANTS[d] for d in DATASET_ORDER)
    add_check(checks, "constant-column list counts (Stage A: 8 / 8 / 12)",
              "8 / 8 / 12", " / ".join(str(len(approved[d])) for d in DATASET_ORDER),
              None if test_mode else counts_ok)
    if stopped:
        add_check(checks, "run completed without a stop", "no stop", stopped[:200], False)
        return
    for fs in run["files"]:
        add_check(checks, "lines match, header + records = raw lines: " + fs["file"],
                  "yes", yes(fs["lines_match"]), bool(fs["lines_match"]))
    repeat_checked = sum(fs["repeat_rows_checked"] for fs in run["files"])
    repeat_differ = sum(fs["repeat_rows_differ"] for fs in run["files"])
    if repeat_checked:
        add_check(checks, "Fwd Header Length: both copies equal on every data row (CICIDS2017)",
                  "0 differences", fmt(repeat_differ) + " differences of " + fmt(repeat_checked)
                  + " rows checked", repeat_differ == 0)
    for dataset in DATASET_ORDER:
        ds = run["datasets"][dataset]
        if ds["file_count"] == 0:
            continue
        add_check(checks, dataset + ": records after header (includes header copies)",
                  fmt(EXPECTED_ROWS[dataset]), fmt(ds["records"]),
                  None if test_mode else ds["records"] == EXPECTED_ROWS[dataset])
        add_check(checks, dataset + ": negative benign rows removed",
                  EXPECTED_NEGATIVE_BENIGN[dataset], ds["negative_benign"],
                  None if test_mode else ds["negative_benign"] == EXPECTED_NEGATIVE_BENIGN[dataset])
        add_check(checks, dataset + ": model input columns checked against the first file",
                  "same in every file", "same in every file", True,
                  note=str(len(ds["features"])) + " model inputs")
        for key, stats in ds["constant_stats"].items():
            add_check(checks, dataset + ": still constant on kept rows: " + ds["approved_names"][key],
                      "one value or none", "text " + str(stats["text"]) + ", min " + str(stats["min"])
                      + ", max " + str(stats["max"]), constant_ok(stats))
    if not test_mode:
        totals = Counter()
        for ds in run["datasets"].values():
            totals.update(ds["rows_by_role"])
        for label, role_key in [("benign", ROLE_BENIGN), ("positive_ddos", ROLE_DDOS),
                                ("excluded_attacks", ROLE_EXCLUDED), ("header_copy", ROLE_HEADER)]:
            add_check(checks, "all datasets: " + label + " rows", fmt(EXPECTED_ROLE_ROWS[label]),
                      fmt(totals[role_key]), totals[role_key] == EXPECTED_ROLE_ROWS[label])


def write_all(run, results_root, processed_root, checks, status, samples):
    """Write every report (always) and, only on PASS, the sample files."""
    reports = results_root / "stage_b"
    reports.mkdir(parents=True, exist_ok=True)
    datasets = [ds for ds in run["datasets"].values() if ds["file_count"] > 0]

    # 1. Files.
    file_rows = []
    for f in run["files"]:
        file_rows.append({
            "dataset": f["dataset"], "file": f["file"], "folder": f["folder"],
            "size_bytes": f["size_bytes"], "sha256": f["sha256"], "raw_columns": f["raw_columns"],
            "records": f["records"], "benign_rows": f["benign_rows"], "ddos_rows": f["ddos_rows"],
            "excluded_rows": f["excluded_rows"], "header_copies": f["header_copies"],
            "negative_benign": f["negative_benign"], "kept_rows": f["kept_rows"],
            "malformed_rows": f["malformed_rows"], "blank_rows": f["blank_rows"],
            "csv_error_rows": f["csv_error_rows"], "raw_line_count": f["raw_line_count"],
            "lines_match": yes(f["lines_match"]), "repeat_rows_checked": f["repeat_rows_checked"],
            "repeat_rows_differ": f["repeat_rows_differ"], "status": f["status"],
            "seconds": f["seconds"], "detail": f["detail"]})
    write_csv(reports / "file_counts.csv", list(file_rows[0].keys()) if file_rows else ["file"],
              file_rows)

    # 2. Labels, allocation and sample quotas.
    label_rows, alloc_rows, quota_rows = [], [], []
    for ds in datasets:
        for label, entry in sorted(ds["labels"].items()):
            label_rows.append({"dataset": ds["name"], "label": label, "role": entry["role"],
                               "matched_after_trimming_spaces": yes(entry["trimmed"]),
                               "rows": entry["rows"], "negative_duration_rows": entry["negative"],
                               "removed_rows": entry["removed"],
                               "excluded_skipped_rows": entry["excluded"],
                               "kept_rows": entry["kept"]})
        alloc_rows.extend(ds.get("allocation", []))
        for group, quota, method in ds.get("quotas", []):
            quota_rows.append({"dataset": ds["name"], "allocation_group": group,
                               "quota": quota, "method": method})
    write_csv(reports / "label_counts.csv",
              ["dataset", "label", "role", "matched_after_trimming_spaces", "rows",
               "negative_duration_rows", "removed_rows", "excluded_skipped_rows", "kept_rows"],
              label_rows)
    write_csv(reports / "allocation.csv",
              ["dataset", "label", "kept_pool_count", "quota", "method"], alloc_rows)
    write_csv(reports / "sample_quotas.csv",
              ["dataset", "allocation_group", "quota", "method"], quota_rows)

    # 3. Column statistics: missing, +inf replaced, -inf, text, and the constant check.
    stat_rows = []
    for ds in datasets:
        for name, key in zip(ds["feature_names"], ds["features"]):
            stats = ds["stats"][key]
            stat_rows.append(stat_row(ds, name, "model input", stats, ""))
        for key, stats in ds["constant_stats"].items():
            stat_rows.append(stat_row(ds, ds["approved_names"][key], "constant (dropped)", stats,
                                      "PASS" if constant_ok(stats) else "FAIL"))
    write_csv(reports / "column_stats.csv",
              ["dataset", "column", "role", "nan_or_empty_cells", "plus_inf_replaced_with_nan",
               "minus_inf_cells", "text_cells", "numeric_cells_kept", "min", "max",
               "constant_check"], stat_rows)

    # 4. Column plan and feature counts.
    plan_rows, feature_rows = [], []
    for ds in datasets:
        for info in ds["plan_files"].values():
            plan_rows.append({"dataset": ds["name"], "column": info["name"], "role": info["role"],
                              "reason": info["reason"], "files_with_column": info["files"],
                              "files_in_dataset": ds["file_count"]})
        feature_rows.append({"dataset": ds["name"], "files": ds["file_count"],
                             "raw_columns_min": ds["raw_columns_min"],
                             "raw_columns_max": ds["raw_columns_max"],
                             "identifiers_dropped": ds["identifiers_text"] or "none",
                             "constants_dropped": len(ds["approved_names"]),
                             "repeated_columns_dropped": ds["repeats_text"] or "none",
                             "simillarhttp_in_clean_data": yes(ds["has_simhttp"]),
                             "label_columns": 1, "model_inputs": len(ds["features"])})
    write_csv(reports / "column_plan.csv",
              ["dataset", "column", "role", "reason", "files_with_column", "files_in_dataset"],
              plan_rows)
    write_csv(reports / "feature_counts.csv",
              ["dataset", "files", "raw_columns_min", "raw_columns_max", "identifiers_dropped",
               "constants_dropped", "repeated_columns_dropped", "simillarhttp_in_clean_data",
               "label_columns", "model_inputs"], feature_rows)

    # 5. Removed and skipped rows, and scan problems.
    write_csv(reports / "removed_rows_log.csv",
              ["file", "physical_line", "action", "reason", "label", "flow_duration_text"],
              run["removed"])
    write_csv(reports / "scan_errors.csv",
              ["dataset", "file", "csv_line_number", "error_type", "detail"], run["errors"])

    # 6. Sample duplicates and conflicts.
    write_csv(reports / "sample_duplicates.csv",
              ["dataset", "sample_rows", "rows_in_duplicate_groups", "extra_copies",
               "duplicate_groups", "conflict_groups", "conflict_rows",
               "attack_label_differs_groups"], run["sample_dup_rows"])
    write_csv(reports / "sample_conflicts.csv",
              ["dataset", "sample_id", "source_file", "source_line", "original_label",
               "binary_label", "duplicate_group"], run["conflict_rows"])

    # 7. Validation checks.
    write_csv(reports / "validation_checks.csv", ["check", "expected", "found", "status", "note"],
              checks)

    # 8. Run information.
    info = {"script_version": SCRIPT_VERSION, "status": status,
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "seed": run["seed"], "sample_rows_per_class": run["cap"],
            "chunk_size": run["chunk_size"], "config_sha256": run["config_sha"],
            "constants_file_sha256": run["constants_sha"], "raw_root": str(run["raw_root"]),
            "test_mode": run["test_mode"], "files_read_ok": sum(1 for f in run["files"] if f["status"] == "ok"),
            "files_total": run["files_total"], "seconds": round(time.time() - run["started"], 1),
            "samples_written": bool(samples), "stopped_at": run.get("stopped_at", "")}
    (reports / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # 9. The sample files (only on PASS).
    for dataset, (frame, index_frame, folder) in samples.items():
        out_dir = processed_root / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_dir / "sample_cleaned.csv", index=False, na_rep="", encoding="utf-8",
                     lineterminator="\n")
        index_dir = results_root / folder
        index_dir.mkdir(parents=True, exist_ok=True)
        index_frame.to_csv(index_dir / "sample_index.csv", index=False, encoding="utf-8",
                           lineterminator="\n")

    # 10. The Gate 1 report, in plain text.
    lines = ["STAGE B REPORT (Gate 1). Status: " + status, "=" * 60, ""]
    lines.append("Run: script version " + SCRIPT_VERSION + ", seed " + str(run["seed"])
                 + ", " + fmt(run["cap"]) + " rows per class, chunk size " + fmt(run["chunk_size"]))
    lines.append("config.yaml SHA-256: " + run["config_sha"])
    lines.append("Constant-column list SHA-256: " + run["constants_sha"])
    if run["test_mode"]:
        lines.append("TEST MODE: totals were not compared with Stage A. Not valid for the real data.")
    lines.append("")
    lines.append("1. Files")
    lines.append("   files read to the end: " + str(info["files_read_ok"]) + " of "
                 + str(info["files_total"]) + " (each read once, read-only)")
    if run.get("stopped_at"):
        lines.append("   STOPPED at: " + run["stopped_at"])
    for ds in datasets:
        lines.append("   " + ds["name"] + ": records " + fmt(ds["records"])
                     + ", benign rows read " + fmt(ds["rows_by_role"][ROLE_BENIGN])
                     + ", DDoS rows read " + fmt(ds["rows_by_role"][ROLE_DDOS])
                     + ", excluded-attack rows skipped " + fmt(ds["excluded_rows"])
                     + ", header copies removed " + fmt(ds["rows_by_role"][ROLE_HEADER])
                     + ", negative benign removed " + fmt(ds["negative_benign"])
                     + ", malformed/blank/unreadable skipped " + fmt(ds["skipped_rows"]))
    lines.append("")
    lines.append("2. Feature counts per dataset")
    for ds in datasets:
        lines.append("   " + ds["name"] + ": model inputs " + str(len(ds["features"]))
                     + " (raw columns " + str(ds["raw_columns_min"]) + " to " + str(ds["raw_columns_max"]) + ")")
        lines.append("     identifiers dropped: " + (ds["identifiers_text"] or "none"))
        lines.append("     constants dropped: " + str(len(ds["approved_names"])))
        lines.append("     repeated columns dropped: " + (ds["repeats_text"] or "none"))
        lines.append("     SimillarHTTP kept in clean data only: " + yes(ds["has_simhttp"]))
    lines.append("")
    lines.append("3. Sample distribution, duplicates and conflicts (sample only, decision D)")
    for ds in datasets:
        lines.append("  " + ds["name"])
        lines.extend(ds.get("summary_lines", ["  (not drawn)"]))
    lines.append("")
    lines.append("4. Validation checks")
    for row in checks:
        note = ("  (" + row["note"] + ")") if row["note"] else ""
        lines.append("   [" + row["status"] + "] " + row["check"] + " | expected " + str(row["expected"])
                     + ", found " + str(row["found"]) + note)
    lines.append("")
    lines.append("5. Not done in Stage B (by design)")
    lines.append("   - No duplicate removal, and no duplicate count over the full data (decisions 19 and D).")
    lines.append("   - No median fill, scaling, PCA, SMOTE or model training (later stages).")
    lines.append("   - The full cleaned data was not saved; only the sample was.")
    (reports / "stage_b_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def stat_row(ds, name, role, stats, constant_check):
    """One row for column_stats.csv."""
    return {"dataset": ds["name"], "column": name, "role": role,
            "nan_or_empty_cells": stats["missing"], "plus_inf_replaced_with_nan": stats["plus_inf"],
            "minus_inf_cells": stats["minus_inf"], "text_cells": stats["text"],
            "numeric_cells_kept": stats["finite"],
            "min": "" if stats["min"] is None else stats["min"],
            "max": "" if stats["max"] is None else stats["max"], "constant_check": constant_check}


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------

def parse_args(argv):
    parser = argparse.ArgumentParser(description="Stage B: clean the raw files and draw the sample.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--constants", type=Path, default=DEFAULT_CONSTANTS,
                        help="Stage A's constant_columns.csv (the approved list)")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE,
                        help="records per chunk (does not change the results)")
    parser.add_argument("--test-mode", action="store_true",
                        help="synthetic test data only: skips comparisons with the Stage A totals")
    parser.add_argument("--sample-per-class", type=int, default=None,
                        help="test mode only: rows per class instead of config.yaml's value")
    return parser.parse_args(argv)


def setup_problem(text):
    print("SETUP PROBLEM (nothing was processed):")
    print("  - " + text)
    sys.exit(1)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    started = time.time()
    if args.sample_per_class is not None and not args.test_mode:
        setup_problem("--sample-per-class is only allowed together with --test-mode")
    if args.test_mode:
        print("*** TEST MODE: synthetic data only. Totals are not compared with Stage A. ***")

    # Settings and labels.
    if not args.config.exists():
        setup_problem("config.yaml not found: " + str(args.config))
    settings, config_sha = load_config(args.config)
    seed = int(settings["seed"])
    if seed != 42:
        setup_problem("config.yaml seed is " + str(seed) + "; the approved seed is 42")
    per_class = args.sample_per_class or int(settings["sampling"]["max_rows_per_class"])
    if not args.test_mode and per_class != 10000:
        setup_problem("config.yaml sampling.max_rows_per_class is " + str(per_class)
                      + "; the approved value is 10000")
    roles = build_label_roles(settings)
    identifier_names = {n.strip().lower() for n in settings["identifier_columns"]}

    # Folders and files.
    if not args.raw_root.exists():
        setup_problem("raw data folder not found: " + str(args.raw_root))
    found = discover_files(args.raw_root)
    folder_counts = Counter((item["group"], item["subfolder"]) for item in found)
    for group, folder, expected in LAYOUT:
        if folder_counts.get((group, folder), 0) != expected:
            setup_problem("folder '" + (group + "/" + folder).rstrip("/") + "': expected "
                          + str(expected) + " CSV files, found "
                          + str(folder_counts.get((group, folder), 0)))
    if len(found) != sum(count for _, _, count in LAYOUT):
        setup_problem("unexpected CSV files: " + str(len(found)) + " found in total")
    checksums = {}
    for item in found:
        crc = zlib.crc32(item["key"].encode("utf-8"))
        if crc in checksums:
            setup_problem("two file names give the same checksum: " + checksums[crc] + " and " + item["key"])
        checksums[crc] = item["key"]
    found.sort(key=lambda item: item["key"])

    # The approved constant list (written by Stage A).
    if not args.constants.exists():
        setup_problem("constant_columns.csv not found: " + str(args.constants)
                      + ". Stage A writes it to results\\stage_a. Run Stage A first.")
    approved = load_constants(args.constants)
    constants_sha = hashlib.sha256(args.constants.read_bytes()).hexdigest()
    if not args.test_mode:
        for dataset in DATASET_ORDER:
            if len(approved[dataset]) != EXPECTED_CONSTANTS[dataset]:
                setup_problem("constant_columns.csv lists " + str(len(approved[dataset])) + " "
                              + dataset + " columns; the approved count is "
                              + str(EXPECTED_CONSTANTS[dataset]))

    # Run state.
    run = {"roles": roles, "identifier_names": identifier_names, "approved": approved,
           "seed": seed, "seed_mix": seed_mix(seed), "cap": per_class,
           "chunk_size": args.chunk_size, "config_sha": config_sha, "constants_sha": constants_sha,
           "raw_root": args.raw_root, "test_mode": args.test_mode, "started": started,
           "files": [], "errors": [], "removed": [], "removed_overflow": False,
           "files_total": len(found), "sample_dup_rows": [], "conflict_rows": [],
           "datasets": {}}
    for dataset in DATASET_ORDER:
        run["datasets"][dataset] = {
            "name": dataset, "features": None, "feature_names": None, "stats": {},
            "constant_stats": {k: new_stats() for k in approved[dataset]},
            "approved_names": approved[dataset], "labels": {}, "groups": {},
            "rows_by_role": Counter(), "negative_benign": 0, "excluded_rows": 0,
            "records": 0, "skipped_rows": 0, "file_count": 0, "raw_columns_min": None,
            "raw_columns_max": None, "has_simhttp": False, "identifiers_text": "",
            "repeats_text": "", "plan_files": {}}

    # One pass over every file.
    print("Reading " + str(len(found)) + " files, one pass, chunks of " + fmt(args.chunk_size) + " records.")
    stopped = None
    try:
        for number, item in enumerate(found, start=1):
            ds = run["datasets"][GROUP_TO_DATASET[item["group"]]]
            ds["file_count"] += 1
            print("  [" + str(number) + "/" + str(len(found)) + "] " + item["key"], flush=True)
            fs = scan_file(item, ds, run, args.chunk_size)
            plan = fs["plan"]
            ds["raw_columns_min"] = fs["raw_columns"] if ds["raw_columns_min"] is None else min(ds["raw_columns_min"], fs["raw_columns"])
            ds["raw_columns_max"] = fs["raw_columns"] if ds["raw_columns_max"] is None else max(ds["raw_columns_max"], fs["raw_columns"])
            ds["has_simhttp"] = ds["has_simhttp"] or plan["simhttp_pos"] is not None
            ds["identifiers_text"] = ", ".join(sorted(
                {t for t in ds["identifiers_text"].split(", ") if t} | set(plan["identifiers"])))
            ds["repeats_text"] = ", ".join(sorted(
                {t for t in ds["repeats_text"].split(", ") if t} | set(plan["dropped_repeats"])))
            print("       done: " + fmt(fs["records"]) + " records in " + str(fs["seconds"]) + " s, "
                  + ("line count matches" if fs["lines_match"] else "LINE COUNT MISMATCH"), flush=True)
    except Exception as problem:            # StopRun, UnknownLabel or any unexpected error
        stopped = str(problem)
        run["stopped_at"] = stopped
        print("STOPPED: " + stopped, flush=True)

    checks = []
    add_run_checks(run, checks, stopped, args.test_mode, approved)
    samples = {}
    if stopped is None:
        samples = finish_samples(run, per_class, checks)
    status = "FAIL" if (stopped is not None or any(c["status"] == "FAIL" for c in checks)) else "PASS"
    if status != "PASS":
        samples = {}

    write_all(run, args.results_root, args.processed_root, checks, status, samples)
    print("")
    print("STAGE B RESULT: " + status)
    print("Report: " + str(args.results_root / "stage_b" / "stage_b_summary.txt"))
    if status == "PASS":
        print("Sample files saved: data\\processed\\<dataset>\\sample_cleaned.csv (60,000 rows in total).")
    else:
        print("No sample was saved. Send back the report files before doing anything else.")
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
