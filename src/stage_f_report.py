"""
Stage F report rebuild: report only (approved 2026-12-29).

Rebuilds results\\stage_f\\stage_f_summary.txt and results\\stage_f\\validation_checks.csv from the Stage F
outputs that are already saved. Grading is NOT repeated:
  - it does not read scores_seed42.csv, and it does not refit or predict anything;
  - it does not write or change metrics_seed42.csv, per_label_recall_seed42.csv or any Stage E file;
  - it re-adds the saved counts and compares the saved rates with them (for example TN + FP + FN + TP
    = test rows). That is a check on the saved numbers, not a new grading.

What changes in the report:
  1. The Stage E warning check showed "expected 0, found 1" with status PASS, which reads like a failure.
     It now shows that the warning is reported. The status stays PASS.
  2. Stage F cut each warning to 300 characters again. Stage E already keeps only the first 300 characters
     of each warning (WARNING_TEXT_LIMIT in stage_e_models.py). The report now shows what Stage E stored and
     says so. The full warning text is not in the saved files.

The original report, validation checks and run_info.json are copied to results\\stage_f\\original_2026-12-29\\
with SHA-256 values. Every later rebuild starts from those copies and checks that they, and the metrics
files, have not changed since the first rebuild.

Run from the project folder in VS Code's PowerShell terminal:
    python src\\stage_f_report.py
    echo $LASTEXITCODE

Outputs:
  results\\stage_f\\stage_f_summary.txt        rebuilt report
  results\\stage_f\\validation_checks.csv      rebuilt validation checks
  results\\stage_f\\report_rebuild_info.json   what was checked, with SHA-256 values

Exit codes: 0 = PASS (files written),
            1 = setup problem (nothing written),
            2 = FAIL (nothing overwritten).
"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True

from profile_full import PROJECT_ROOT, write_csv
from stage_a_audit import fmt, load_config
from stage_c_split import DATASETS, add_check, sha256_of
from stage_f_grade import MODEL_COLUMNS, fmt4, safe_divide

SCRIPT_VERSION = "1"
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"
ORIGINAL_DIR = "original_2026-12-29"
ORIGINAL_FILES = ["stage_f_summary.txt", "validation_checks.csv", "run_info.json"]
HASH_RECORD = "sha256_at_first_rebuild.json"
CHECK_FIELDS = ["check", "expected", "found", "status", "note"]
CARRY_TEXT = "carries a Stage E warning into these results"
STAGE_E_LIMIT = 300               # WARNING_TEXT_LIMIT in stage_e_models.py
STAGE_E_NOTE = ("Stage E keeps the first 300 characters of each warning, so the stored text stops where that "
                "limit falls. The full message is not in the saved files.")
PER_CLASS = 3000
TOLERANCE = 1e-9
COUNT_FIELDS = ["TN", "FP", "FN", "TP"]


class StopRun(Exception):
    """A problem that stops the rebuild."""


def setup_problem(text):
    print("SETUP PROBLEM (nothing was written):")
    print("  - " + text)
    sys.exit(1)


def read_rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    """Equal within tolerance, or both undefined."""
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))
    return abs(float(a) - float(b)) <= TOLERANCE


def stored_warning(models, key):
    """(count, stored text) for one model from the Stage E table."""
    row = models[models["model"] == key]
    if len(row) != 1:
        return None, ""
    count = int(row["warnings_count"].iloc[0])
    text = row["warnings_text"].iloc[0]
    return count, (text if isinstance(text, str) else "")


def derived_checks(name, metrics, models, checks, test_mode):
    """Checks on the saved numbers only: re-add the counts and compare saved rates with them."""
    total = len(MODEL_COLUMNS)
    count_bad, rate_bad, warn_bad, size_bad = [], [], [], []
    for key, _, _ in MODEL_COLUMNS:
        row = metrics[metrics["model"] == key]
        if len(row) != 1:
            count_bad.append(key)
            continue
        r = row.iloc[0]
        n = int(r["test_rows"])
        tn, fp, fn, tp = (int(r[c]) for c in COUNT_FIELDS)
        if tn + fp + fn + tp != n:
            count_bad.append(key)
        rates_ok = (close(r["accuracy"], safe_divide(tp + tn, n))
                    and close(r["attack_precision"], safe_divide(tp, tp + fp))
                    and close(r["attack_recall"], safe_divide(tp, tp + fn)))
        if not rates_ok:
            rate_bad.append(key)
        count, _ = stored_warning(models, key)
        if count is None or count != int(r["stage_e_warnings_count"]):
            warn_bad.append(key)
        if not test_mode and (int(r["ddos_rows"]) != PER_CLASS or int(r["benign_rows"]) != PER_CLASS):
            size_bad.append(key)

    def found(bad):
        return str(total - len(bad)) + " of " + str(total) + " models"

    add_check(checks, name + ": report: counts add up to the test rows (saved counts)",
              "all models", found(count_bad), not count_bad)
    add_check(checks, name + ": report: accuracy, attack precision and attack recall equal their saved counts",
              "all models", found(rate_bad), not rate_bad)
    add_check(checks, name + ": report: warning counts in the metrics file match the Stage E table",
              "all models", found(warn_bad), not warn_bad)
    if test_mode:
        add_check(checks, name + ": report: DDoS and benign test rows are 3,000 each", "all models", "not compared",
                  None)
    else:
        add_check(checks, name + ": report: DDoS and benign test rows are 3,000 each", "all models",
                  found(size_bad), not size_bad)


def carry_row(row, models_by_dataset):
    """Rebuild one 'carries a Stage E warning' check from the Stage E table."""
    name = row["check"]
    dataset, rest = name.split(": ", 1)
    key = rest.split(" ")[0]
    models = models_by_dataset[dataset]
    count, text = stored_warning(models, key)
    if count is None:
        count = 0
    stored = text.replace("\n", " ")
    return {"check": name, "expected": "reported",
            "found": str(count) + " warning(s) reported",
            "status": "PASS" if count > 0 else "FAIL",
            "note": "reported as Stage E stored it (Gate 4 decision A, O12): " + stored}


def summary_lines(run_info, status, checks, metrics_by_dataset, models_by_dataset, rebuilt_at):
    lines = ["STAGE F REPORT (Gate 5 input). Status: " + status, "=" * 60, ""]
    lines.append("Report rebuilt from the saved Stage F outputs on " + rebuilt_at + ". Grading was not repeated, "
                 "and the metrics files were not changed. The original report is kept in "
                 "results\\stage_f\\" + ORIGINAL_DIR + "\\.")
    lines.append("")
    lines.append("Test rows only. Cut-off rules (approved 2026-12-29): probability above 0.5 for KNN, LR, DT and RF; "
                 "decision score above 0 for SVM. PR-AUC is computed from the raw scores (average precision).")
    lines.append("scikit-learn " + str(run_info["sklearn"]) + ". Stage F is run once per dataset.")
    lines.append("config.yaml SHA-256: " + run_info["config_sha256"])
    if run_info.get("test_mode"):
        lines.append("TEST MODE: exact counts were not compared. Not valid for the real data.")
    lines.append("")
    lines.append("1. Model warnings carried into these results (O12)")
    warning_lines = []
    cut_short = False
    for dataset, _ in DATASETS:
        for key, _, _ in MODEL_COLUMNS:
            count, text = stored_warning(models_by_dataset[dataset], key)
            if count:
                warning_lines.append(dataset + " " + key + ": " + str(count)
                                     + " warning(s) from Stage E, reported as Stage E stored it "
                                       "(Gate 4 decision A, O12): " + text.replace("\n", " "))
                cut_short = cut_short or len(text) >= STAGE_E_LIMIT
    if warning_lines:
        for w in warning_lines:
            lines.append("   " + w)
        if cut_short:
            lines.append("   " + STAGE_E_NOTE)
    else:
        lines.append("   None.")
    lines.append("")
    lines.append("2. Results on the test rows (per dataset and model)")
    for dataset, _ in DATASETS:
        m_rows = metrics_by_dataset[dataset]
        first = m_rows.iloc[0]
        lines.append("   " + dataset + ": test rows " + fmt(int(first["test_rows"])) + " (DDoS "
                     + fmt(int(first["ddos_rows"])) + ", benign " + fmt(int(first["benign_rows"])) + ")")
        for key, _, _ in MODEL_COLUMNS:
            r = m_rows[m_rows["model"] == key].iloc[0]
            warn = int(r["stage_e_warnings_count"])
            line = ("      " + key + " (" + str(r["cutoff_rule"]) + "): PR-AUC " + fmt4(r["pr_auc"])
                    + ", attack recall " + fmt4(r["attack_recall"]) + ", attack precision "
                    + fmt4(r["attack_precision"]) + ", attack F1 " + fmt4(r["attack_f1"]) + ", macro F1 "
                    + fmt4(r["macro_f1"]) + ", MCC " + fmt4(r["mcc"]) + ", accuracy " + fmt4(r["accuracy"])
                    + ", benign recall " + fmt4(r["benign_recall"])
                    + ". Confusion: TN " + fmt(int(r["TN"])) + ", FP " + fmt(int(r["FP"])) + ", FN "
                    + fmt(int(r["FN"])) + ", TP " + fmt(int(r["TP"])) + "."
                    + (" Stage E warning carried into this result, see O12 and section 1." if warn else ""))
            lines.append(line)
    lines.append("   Per-label attack recall: results\\<dataset>\\per_label_recall_seed42.csv")
    lines.append("")
    lines.append("3. Validation checks")
    for row in checks:
        note = ("  (" + row["note"] + ")") if row["note"] else ""
        lines.append("   [" + row["status"] + "] " + row["check"] + " | expected " + str(row["expected"])
                     + ", found " + str(row["found"]) + note)
    lines.append("")
    lines.append("4. Not done in Stage F (by design)")
    lines.append("   - No training, refitting or tuning. No model was changed after Stage E.")
    lines.append("   - No cut-off other than the approved defaults. No threshold search on the test rows.")
    lines.append("   - The report rebuild did not grade anything again and did not change any metrics file.")
    return lines


def rebuild(results_root, test_mode, checks):
    """Build the new report rows and lines. Returns (validation rows, summary lines, run info)."""
    stage_f_dir = results_root / "stage_f"
    original_dir = stage_f_dir / ORIGINAL_DIR
    metrics_by_dataset, models_by_dataset = {}, {}
    for name, folder in DATASETS:
        metrics_by_dataset[name] = pd.read_csv(results_root / folder / "metrics_seed42.csv")
        models_by_dataset[name] = pd.read_csv(results_root / folder / "models_seed42.csv")

    run_info = json.loads((original_dir / "run_info.json").read_text(encoding="utf-8"))
    original_rows = read_rows(original_dir / "validation_checks.csv")

    # 1. The original checks: no FAIL or REVIEW in the original run.
    bad_original = [r for r in original_rows if r["status"] in ("FAIL", "REVIEW")]
    add_check(checks, "report: the original run has no FAIL or REVIEW checks", "0",
              str(len(bad_original)), not bad_original)

    # 2. Every warning in the Stage E tables appears as a carry check, and the reverse.
    carry_rows = [r for r in original_rows if CARRY_TEXT in r["check"]]
    stage_e_with = set()
    for name, _ in DATASETS:
        for key, _, _ in MODEL_COLUMNS:
            count, _ = stored_warning(models_by_dataset[name], key)
            if count:
                stage_e_with.add((name, key))
    carry_with = set()
    for r in carry_rows:
        dataset, rest = r["check"].split(": ", 1)
        carry_with.add((dataset, rest.split(" ")[0]))
    matches = stage_e_with == carry_with
    add_check(checks, "report: every Stage E warning is listed in section 1 and has a carry check",
              str(len(stage_e_with)) + " warning(s)", str(len(carry_with)) + " carry check(s)", matches)

    # 3. Checks on the saved numbers only.
    for name, _ in DATASETS:
        derived_checks(name, metrics_by_dataset[name], models_by_dataset[name], checks, test_mode)

    # 4. Build the validation rows: original rows, with the carry checks rewritten.
    rebuilt = []
    for r in original_rows:
        if CARRY_TEXT in r["check"]:
            rebuilt.append(carry_row(r, models_by_dataset))
        else:
            rebuilt.append({k: r[k] for k in CHECK_FIELDS})
    rebuilt.extend(checks)
    return rebuilt, metrics_by_dataset, models_by_dataset, run_info


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Stage F report rebuild: report only, no grading.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--test-mode", action="store_true",
                        help="synthetic test data only: skips the exact counts of the real test set")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    started = time.time()
    if args.test_mode:
        print("*** TEST MODE: synthetic data only. Exact counts are not compared. ***")

    if not args.config.exists():
        setup_problem("config.yaml not found: " + str(args.config))
    settings, _ = load_config(args.config)
    if int(settings["seed"]) != 42:
        setup_problem("config.yaml seed is " + str(settings["seed"]) + "; the approved seed is 42")

    results_root = args.results_root
    stage_f_dir = results_root / "stage_f"
    original_dir = stage_f_dir / ORIGINAL_DIR
    saved_paths = []
    for name, folder in DATASETS:
        for fname in ["metrics_seed42.csv", "models_seed42.csv", "per_label_recall_seed42.csv"]:
            saved_paths.append(("saved:" + folder + "/" + fname, results_root / folder / fname))
            if not (results_root / folder / fname).exists():
                setup_problem("file not found: " + str(results_root / folder / fname)
                              + ". Stages E and F must have run first.")

    first_run = not original_dir.exists()
    if first_run:
        for fname in ORIGINAL_FILES:
            if not (stage_f_dir / fname).exists():
                setup_problem("file not found: " + str(stage_f_dir / fname) + ". Stage F must have run first.")
        original_dir.mkdir(parents=True)
        for fname in ORIGINAL_FILES:
            shutil.copy2(stage_f_dir / fname, original_dir / fname)
    else:
        for fname in ORIGINAL_FILES:
            if not (original_dir / fname).exists():
                setup_problem("file not found: " + str(original_dir / fname) + ". Restore it from the copy, "
                              "or ask before changing anything.")

    current = {"original:" + f: sha256_of(original_dir / f) for f in ORIGINAL_FILES}
    current.update({label: sha256_of(path) for label, path in saved_paths})
    record_path = original_dir / HASH_RECORD
    if first_run:
        record_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
        recorded = current
    else:
        recorded = json.loads(record_path.read_text(encoding="utf-8"))

    checks = []
    unchanged_original = all(current["original:" + f] == recorded.get("original:" + f) for f in ORIGINAL_FILES)
    add_check(checks, "report: the original Stage F report and run files have not changed since the first rebuild",
              "yes", "yes" if unchanged_original else "no", unchanged_original)
    unchanged_metrics = all(current[label] == recorded.get(label) for label, _ in saved_paths)
    add_check(checks, "report: the metrics and per-label files have not changed since the first rebuild",
              "yes", "yes" if unchanged_metrics else "no", unchanged_metrics)

    try:
        rebuilt, metrics_by_dataset, models_by_dataset, run_info = rebuild(results_root, args.test_mode, checks)
    except Exception as problem:
        print("STOPPED: " + str(problem))
        print("")
        print("STAGE F REPORT REBUILD RESULT: FAIL")
        print("Nothing was overwritten. Send back the console output before doing anything else.")
        return 2

    statuses = [r["status"] for r in rebuilt]
    status = "FAIL" if "FAIL" in statuses else ("REVIEW" if "REVIEW" in statuses else "PASS")
    print("")
    print("STAGE F REPORT REBUILD RESULT: " + status)
    if status == "FAIL":
        failed = [r["check"] for r in rebuilt if r["status"] == "FAIL"]
        for name in failed:
            print("  FAILED: " + name)
        print("Nothing was overwritten. Send back the console output before doing anything else.")
        return 2

    rebuilt_at = time.strftime("%Y-%m-%d %H:%M")
    write_csv(stage_f_dir / "validation_checks.csv", CHECK_FIELDS, rebuilt)
    lines = summary_lines(run_info, status, rebuilt, metrics_by_dataset, models_by_dataset, rebuilt_at)
    summary_path = stage_f_dir / "stage_f_summary.txt"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    info = {"script_version": SCRIPT_VERSION, "status": status, "rebuilt_at": rebuilt_at,
            "grading_repeated": False, "metrics_files_changed": False,
            "original_sha256": {f: current["original:" + f] for f in ORIGINAL_FILES},
            "saved_sha256": {label: current[label] for label, _ in saved_paths},
            "new_report_sha256": sha256_of(summary_path),
            "new_validation_sha256": sha256_of(stage_f_dir / "validation_checks.csv"),
            "seconds": round(time.time() - started, 1)}
    (stage_f_dir / "report_rebuild_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("Report: " + str(summary_path))
    print("Validation checks: " + str(stage_f_dir / "validation_checks.csv"))
    print("Original copies kept in: " + str(original_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
