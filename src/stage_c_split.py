"""
Stage C: split each dataset's 20,000-row sample 70/30, stratified on the full label.

What this script does. For each dataset it reads the Stage B sample, then:

  1. Checks the sample against Stage B's own outputs (row count, binary counts,
     per-label quotas, and that the two sample files agree row by row).
  2. Splits the sample once, with seed 42 and test size 0.30 (config.yaml).
     Stratified on the full label: Benign plus each DDoS label, so every
     label keeps about the same share in train and test. The model target stays
     binary (Benign = 0, DDoS = 1). The attack label is used only for the split
     and for per-label reporting.
  3. Counts the test rows whose model inputs match a training row (decision 19,
     definition approved 2026-12-26). It reports them and removes nothing.
     Removal is a Gate 2 decision.
  4. Saves the split as row ids and sets. No feature values are copied.

Nothing after this stage may use test rows. Stage D reads only the training ids.

Run from the project folder in VS Code's PowerShell terminal:
    python src\\stage_c_split.py

Outputs:
  results\\<dataset>\\split_seed42.csv   row id, label and set (train or test)
  results\\stage_c\\                    split report, counts, duplicate matches, checks

Exit codes: 0 = PASS, 1 = setup problem (nothing was split),
            2 = FAIL (the reports are written; no split file is saved).
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

from profile_full import PROJECT_ROOT, write_csv
from stage_a_audit import fmt, load_config

SCRIPT_VERSION = "1"
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

# (dataset name, folder name), in the order used everywhere else.
DATASETS = [("CICIDS2017", "cicids2017"), ("CICIDS2018", "cicids2018"), ("CICDDoS2019", "cicddos2019")]

# Columns of the Stage B sample that are not model inputs.
META_COLUMNS = ["sample_id", "source_file", "source_line", "original_label", "binary_label"]
NOT_FEATURES = {"SimillarHTTP"}          # kept in the clean data, not a model input (decision 18)

PER_CLASS = 10_000                       # Stage B sample: 10,000 benign and 10,000 DDoS per dataset
TEST_SHARE_TOLERANCE = 1.0               # a label's test count may differ from 30% of its rows by at most 1


class StopRun(Exception):
    """A problem that stops the split. The reports are still written."""


def yes(flag):
    return "yes" if flag else "no"


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_problem(text):
    print("SETUP PROBLEM (nothing was split):")
    print("  - " + text)
    sys.exit(1)


def add_check(checks, name, expected, found, ok, note=""):
    """One row for the validation table. ok=None means 'not compared' (test mode)."""
    status = "SKIPPED" if ok is None else ("PASS" if ok else "FAIL")
    checks.append({"check": name, "expected": expected, "found": found, "status": status, "note": note})


def feature_columns(columns):
    """The model inputs: every column that is not metadata and not SimillarHTTP."""
    return [c for c in columns if c not in META_COLUMNS and c not in NOT_FEATURES]


def row_keys(frame, features):
    """One text key per row for exact comparison. NaN becomes the text 'nan', so NaN equals NaN.

    Built from the float values one row at a time. (astype(str) in pandas 3 keeps missing
    values as NaN, so it cannot be joined into a key.)
    """
    values = frame[features].to_numpy(dtype=float)
    return pd.Series(["|".join(repr(float(v)) for v in row) for row in values], dtype=object)


def load_sample(name, folder, processed_root, results_root, checks, test_mode, quotas):
    """Read one dataset's Stage B sample and check it against Stage B's own outputs."""
    sample_path = processed_root / folder / "sample_cleaned.csv"
    index_path = results_root / folder / "sample_index.csv"
    sample = pd.read_csv(sample_path, dtype={"source_file": str, "original_label": str})
    index = pd.read_csv(index_path, dtype={"source_file": str, "original_label": str,
                                           "allocation_group": str})

    add_check(checks, name + ": rows in sample_cleaned.csv and sample_index.csv",
              len(sample), len(index), len(sample) == len(index))
    same_ids = (len(sample) == len(index) and bool(index["sample_id"].is_unique)
                and set(sample["sample_id"]) == set(index["sample_id"]))
    add_check(checks, name + ": the same sample_id values in both sample files", "yes",
              yes(same_ids), same_ids)
    if not same_ids:
        raise StopRun(name + ": sample_id values differ between sample_cleaned.csv and sample_index.csv")
    # Put the index rows in the same order as the sample rows, so row i is the same sample row in both.
    index = index.set_index("sample_id").loc[sample["sample_id"].to_numpy()].reset_index()
    agree = (bool((sample["source_file"].to_numpy() == index["source_file"].to_numpy()).all())
             and bool((sample["source_line"].to_numpy() == index["source_line"].to_numpy()).all())
             and bool((sample["original_label"].to_numpy() == index["original_label"].to_numpy()).all())
             and bool((sample["binary_label"].to_numpy() == index["binary_label"].to_numpy()).all()))
    add_check(checks, name + ": the two sample files agree row by row (file, line, label, binary)",
              "yes", yes(agree), agree)

    n = len(sample)
    binary = sample["binary_label"].value_counts()
    add_check(checks, name + ": benign and DDoS rows in the sample",
              fmt(PER_CLASS) + " / " + fmt(PER_CLASS),
              fmt(int(binary.get(0, 0))) + " / " + fmt(int(binary.get(1, 0))),
              None if test_mode else (int(binary.get(0, 0)) == PER_CLASS and int(binary.get(1, 0)) == PER_CLASS))
    add_check(checks, name + ": sample ids unique", "yes", yes(sample["sample_id"].is_unique),
              sample["sample_id"].is_unique)

    # Per-label counts must equal Stage B's quotas.
    counts = index["allocation_group"].value_counts().to_dict()
    expected = {g: q for g, q in quotas.items()}
    add_check(checks, name + ": rows per allocation group equal Stage B's quotas",
              fmt(sum(expected.values())), fmt(sum(counts.values())),
              counts == expected and sum(counts.values()) == n,
              note="" if counts == expected else "groups differ from results/stage_b/sample_quotas.csv")

    # Model inputs must be numbers or empty cells (the same rule as Stage B).
    features = feature_columns(list(sample.columns))
    bad_cells = 0
    for column in features:
        numbers = pd.to_numeric(sample[column], errors="coerce")
        bad_cells += int((sample[column].notna() & numbers.isna()).sum())
    add_check(checks, name + ": model inputs contain only numbers or empty cells",
              0, bad_cells, bad_cells == 0)
    return sample, index, features


def split_one(name, sample, index, features, checks, test_mode, seed, test_size):
    """Stratified 70/30 split on the full label. Returns the split table and the counts."""
    from sklearn.model_selection import train_test_split

    strata = index["allocation_group"].to_numpy()
    positions = np.arange(len(sample))
    train_pos, test_pos = train_test_split(positions, test_size=test_size, stratify=strata,
                                           random_state=seed, shuffle=True)
    sets = np.empty(len(sample), dtype=object)
    sets[train_pos] = "train"
    sets[test_pos] = "test"

    n_test = len(test_pos)
    n_train = len(train_pos)
    add_check(checks, name + ": train and test rows cover the sample exactly once",
              len(sample), n_train + n_test, n_train + n_test == len(sample)
              and len(set(train_pos) & set(test_pos)) == 0)

    expected_test = round(len(sample) * test_size)
    add_check(checks, name + ": test rows = 30% of the sample",
              fmt(expected_test), fmt(n_test), None if test_mode else n_test == expected_test)

    binary = index["binary_label"].to_numpy()
    for value, label in [(0, "benign"), (1, "DDoS")]:
        in_test = int(((binary == value) & (sets == "test")).sum())
        in_train = int(((binary == value) & (sets == "train")).sum())
        add_check(checks, name + ": " + label + " rows in test (expected 3,000 of 10,000)",
                  "3,000", fmt(in_test), None if test_mode else in_test == 3000)
        add_check(checks, name + ": " + label + " rows in train (expected 7,000 of 10,000)",
                  "7,000", fmt(in_train), None if test_mode else in_train == 7000)

    # Each label keeps about 30% in test.
    worst = 0.0
    per_label = []
    for label in sorted(set(strata)):
        mask = strata == label
        size = int(mask.sum())
        in_test = int((mask & (sets == "test")).sum())
        target = size * test_size
        gap = abs(in_test - target)
        worst = max(worst, gap)
        per_label.append({"dataset": name, "allocation_group": label, "sample_rows": size,
                          "train_rows": int((mask & (sets == "train")).sum()), "test_rows": in_test,
                          "test_share": round(in_test / size, 6) if size else "",
                          "expected_test_rows": round(target, 2),
                          "within_one_row": yes(gap <= TEST_SHARE_TOLERANCE)})
    add_check(checks, name + ": each label's test count within 1 row of 30%",
              "all labels", "largest gap " + str(round(worst, 2)) + " rows",
              worst <= TEST_SHARE_TOLERANCE)

    # Duplicate matches: test rows whose model inputs equal a training row (decision 19). Count only.
    keys = row_keys(sample, features).to_numpy()
    train_map = {}
    for key, value in zip(keys[train_pos], binary[train_pos]):
        train_map.setdefault(key, set()).add(int(value))
    match_flag = np.full(len(sample), "", dtype=object)
    conflict_flag = np.full(len(sample), "", dtype=object)
    dup_rows = []
    for position in test_pos:
        key = keys[position]
        if key in train_map:
            match_flag[position] = "yes"
            conflict = any(value != int(binary[position]) for value in train_map[key])
            conflict_flag[position] = yes(conflict)
        else:
            match_flag[position] = "no"
            conflict_flag[position] = "no"
    test_frame = pd.DataFrame({"allocation_group": strata[test_pos],
                               "matched": match_flag[test_pos],
                               "conflict": conflict_flag[test_pos]})
    for label, group in test_frame.groupby("allocation_group", sort=True):
        dup_rows.append({"dataset": name, "allocation_group": label, "test_rows": len(group),
                         "test_rows_matching_a_training_row": int((group["matched"] == "yes").sum()),
                         "matches_with_a_different_binary_label": int((group["conflict"] == "yes").sum())})
    total_matched = int((match_flag[test_pos] == "yes").sum())
    total_conflicts = int((conflict_flag[test_pos] == "yes").sum())

    split_table = pd.DataFrame({
        "sample_id": index["sample_id"].to_numpy(),
        "source_file": index["source_file"].to_numpy(),
        "source_line": index["source_line"].to_numpy(),
        "original_label": index["original_label"].to_numpy(),
        "allocation_group": strata,
        "binary_label": binary,
        "set": sets,
        "test_row_matches_training_row": match_flag,
        "match_has_different_binary_label": conflict_flag,
    })
    summary = {"dataset": name, "train_rows": n_train, "test_rows": n_test,
               "test_rows_matching_a_training_row": total_matched,
               "matches_with_a_different_binary_label": total_conflicts}
    return split_table, per_label, dup_rows, summary


def write_report(results_root, processed_root, status, checks, run, per_label_rows, dup_rows,
                 summaries, split_tables):
    reports = results_root / "stage_c"
    reports.mkdir(parents=True, exist_ok=True)
    write_csv(reports / "split_counts.csv",
              ["dataset", "allocation_group", "sample_rows", "train_rows", "test_rows", "test_share",
               "expected_test_rows", "within_one_row"], per_label_rows)
    write_csv(reports / "duplicate_matches.csv",
              ["dataset", "allocation_group", "test_rows", "test_rows_matching_a_training_row",
               "matches_with_a_different_binary_label"], dup_rows)
    write_csv(reports / "validation_checks.csv", ["check", "expected", "found", "status", "note"], checks)
    info = {"script_version": SCRIPT_VERSION, "status": status, "python": platform.python_version(),
            "pandas": pd.__version__, "numpy": np.__version__, "sklearn": run["sklearn"],
            "seed": run["seed"], "test_size": run["test_size"], "stratify_on": "full label",
            "config_sha256": run["config_sha"], "test_mode": run["test_mode"],
            "sample_sha256": run["sample_sha"], "seconds": round(time.time() - run["started"], 1),
            "split_files_written": status == "PASS"}
    (reports / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    lines = ["STAGE C REPORT (Gate 2 input). Status: " + status, "=" * 60, ""]
    lines.append("Seed " + str(run["seed"]) + ", test size " + str(run["test_size"])
                 + ", stratified on the full label (Benign plus each DDoS label), one split per dataset.")
    lines.append("scikit-learn " + str(run["sklearn"]) + "  (the split file is the record; keep it with this report)")
    lines.append("config.yaml SHA-256: " + run["config_sha"])
    if run["test_mode"]:
        lines.append("TEST MODE: exact counts were not compared. Not valid for the real data.")
    lines.append("")
    lines.append("1. Split sizes")
    for s in summaries:
        lines.append("   " + s["dataset"] + ": train " + fmt(s["train_rows"]) + ", test " + fmt(s["test_rows"]))
    lines.append("")
    lines.append("2. Duplicates between test and training rows (counted, not removed; decision 19)")
    for s in summaries:
        lines.append("   " + s["dataset"] + ": " + fmt(s["test_rows_matching_a_training_row"])
                     + " test rows have model inputs equal to a training row; "
                     + fmt(s["matches_with_a_different_binary_label"]) + " of those have a different binary label")
    lines.append("")
    lines.append("3. Validation checks")
    for row in checks:
        note = ("  (" + row["note"] + ")") if row["note"] else ""
        lines.append("   [" + row["status"] + "] " + row["check"] + " | expected " + str(row["expected"])
                     + ", found " + str(row["found"]) + note)
    lines.append("")
    lines.append("4. Not done in Stage C (by design)")
    lines.append("   - No duplicate removal (Gate 2 decides).")
    lines.append("   - No median fill, scaling, PCA, SMOTE or model training (Stages D to F).")
    (reports / "stage_c_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Stage C: split the sample 70/30, stratified on the full label.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--test-mode", action="store_true",
                        help="synthetic test data only: skips the exact counts of the real sample")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    started = time.time()
    if args.test_mode:
        print("*** TEST MODE: synthetic data only. Exact counts are not compared. ***")

    if not args.config.exists():
        setup_problem("config.yaml not found: " + str(args.config))
    settings, config_sha = load_config(args.config)
    seed = int(settings["seed"])
    test_size = float(settings["split"]["test_size"])
    if seed != 42:
        setup_problem("config.yaml seed is " + str(seed) + "; the approved seed is 42")
    if not args.test_mode and abs(test_size - 0.30) > 1e-9:
        setup_problem("config.yaml split.test_size is " + str(test_size) + "; the approved value is 0.30")
    if not bool(settings["split"]["stratify"]):
        setup_problem("config.yaml split.stratify must be true (approved: full-label stratification)")

    try:
        import sklearn
    except ImportError:
        setup_problem("scikit-learn is not installed. In VS Code's PowerShell terminal, run:"
                      "   python -m pip install scikit-learn")

    quotas_path = args.results_root / "stage_b" / "sample_quotas.csv"
    if not quotas_path.exists():
        setup_problem("Stage B's quota file not found: " + str(quotas_path)
                      + ". Stage B must have run and written results\\stage_b.")
    quota_table = pd.read_csv(quotas_path, dtype={"allocation_group": str})

    for name, folder in DATASETS:
        for path in [args.processed_root / folder / "sample_cleaned.csv",
                     args.results_root / folder / "sample_index.csv"]:
            if not path.exists():
                setup_problem("Stage B output not found: " + str(path))

    run = {"seed": seed, "test_size": test_size, "config_sha": config_sha, "started": started,
           "test_mode": args.test_mode, "sklearn": sklearn.__version__, "sample_sha": {}}
    checks, per_label_rows, dup_rows, summaries = [], [], [], []
    split_tables = {}
    status = "FAIL"
    try:
        for name, folder in DATASETS:
            quotas = {r.allocation_group: int(r.quota) for r in
                      quota_table[quota_table["dataset"] == name].itertuples(index=False)}
            run["sample_sha"][name] = sha256_of(args.processed_root / folder / "sample_cleaned.csv")
            sample, index, features = load_sample(name, folder, args.processed_root, args.results_root,
                                                  checks, args.test_mode, quotas)
            split_table, per_label, dups, summary = split_one(name, sample, index, features, checks,
                                                              args.test_mode, seed, test_size)
            split_tables[folder] = split_table
            per_label_rows.extend(per_label)
            dup_rows.extend(dups)
            summaries.append(summary)
    except Exception as problem:
        add_check(checks, "run completed without a stop", "no stop", str(problem)[:200], False)
        print("STOPPED: " + str(problem))

    status = "FAIL" if any(c["status"] == "FAIL" for c in checks) else "PASS"
    if status == "PASS":
        for folder, table in split_tables.items():
            out_dir = args.results_root / folder
            out_dir.mkdir(parents=True, exist_ok=True)
            table.to_csv(out_dir / "split_seed42.csv", index=False, encoding="utf-8", lineterminator="\n")

    write_report(args.results_root, args.processed_root, status, checks, run,
                 per_label_rows, dup_rows, summaries, split_tables)
    print("")
    print("STAGE C RESULT: " + status)
    print("Report: " + str(args.results_root / "stage_c" / "stage_c_summary.txt"))
    if status == "PASS":
        print("Split files saved: results\\<dataset>\\split_seed42.csv")
    else:
        print("No split file was saved. Send back the report before doing anything else.")
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
