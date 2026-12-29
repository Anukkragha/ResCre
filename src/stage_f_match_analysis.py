"""
Stage F extra: matched and unmatched test rows, CICDDoS2019 only.

Approved by the user on 2026-12-29. This is a descriptive, post hoc breakdown of the Stage F test
results. It does not change the main Stage F results.

What it does. Reads the saved Stage E scores and the Stage C split for CICDDoS2019, and splits the
6,000 test rows into three groups:
  all        every test row
  matched    test rows whose model inputs equal a training row (Stage C, decision 19, O10)
  unmatched  every other test row
For each group and each model it computes the confusion counts and the metrics, using the approved
Stage F cut-off rules (imported from stage_f_grade.py, not copied).

What it does not do. It does not train, refit or tune any model. It does not change a cut-off,
choose a model, or write metrics_seed42.csv or any other Stage F output. The 'all' rows are checked
against the saved Stage F metrics, so any difference in method shows up as a FAIL.

Run from the project folder in VS Code's PowerShell terminal:
    python src\\stage_f_match_analysis.py
    echo $LASTEXITCODE

Outputs:
  results\\cicddos2019\\match_analysis_seed42.csv   one row per group and model
  results\\stage_f_match\\                          report, validation checks, run_info.json

Exit codes: 0 = PASS (files saved),
            1 = setup problem (nothing written),
            2 = FAIL (report written, no table saved).
"""

import argparse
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
from stage_c_split import DATASETS, add_check, sha256_of, yes
from stage_f_grade import MODEL_COLUMNS, PROBABILITY_CUTOFF, SVM_CUTOFF, fmt4, predict_calls, safe_divide

SCRIPT_VERSION = "1"
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"
DATASET_NAME = "CICDDoS2019"
FOLDER = dict(DATASETS)[DATASET_NAME]
TEST_ROWS = 6000
PER_CLASS = 3000
EXPECTED_MATCHED = 2043           # Stage C count for CICDDoS2019 (O10)
GROUPS = ["all", "matched", "unmatched"]
COUNT_FIELDS = ["TN", "FP", "FN", "TP"]
METRIC_FIELDS = ["accuracy", "attack_precision", "attack_recall", "benign_recall", "attack_f1",
                 "benign_f1", "macro_f1", "mcc", "pr_auc"]
OUTPUT_FIELDS = (["dataset", "subset", "model", "score_type", "test_rows", "ddos_rows", "benign_rows"]
                 + COUNT_FIELDS + METRIC_FIELDS + ["note"])
TOLERANCE = 1e-9


class StopRun(Exception):
    """A problem that stops this analysis. The report is still written."""


def setup_problem(text):
    print("SETUP PROBLEM (nothing was written):")
    print("  - " + text)
    sys.exit(1)


def add_status(checks, name, expected, found, status, note=""):
    checks.append({"check": name, "expected": expected, "found": found, "status": status, "note": note})


def cell(value):
    """Blank for undefined values, so the table shows a gap rather than 'nan'."""
    if isinstance(value, float) and np.isnan(value):
        return ""
    return value


def close_or_both_nan(a, b):
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))
    return abs(float(a) - float(b)) <= TOLERANCE


def subset_metrics(y, pred, score, kind):
    """Confusion counts and metrics for one group. The formulas match stage_f_grade.metrics_for."""
    from sklearn.metrics import average_precision_score

    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    attack_f1 = safe_divide(2 * tp, 2 * tp + fp + fn)
    benign_f1 = safe_divide(2 * tn, 2 * tn + fn + fp)
    denominator = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else float("nan")
    if (y == 1).any() and (y == 0).any():
        pr_auc = float(average_precision_score(y, score))
        note = ""
    else:
        pr_auc = float("nan")
        note = "one class only in this group, so PR-AUC is not defined"
    return {"test_rows": len(y), "ddos_rows": int((y == 1).sum()), "benign_rows": int((y == 0).sum()),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "accuracy": safe_divide(tp + tn, len(y)),
            "attack_precision": safe_divide(tp, tp + fp),
            "attack_recall": safe_divide(tp, tp + fn),
            "benign_recall": safe_divide(tn, tn + fp),
            "attack_f1": attack_f1, "benign_f1": benign_f1,
            "macro_f1": (attack_f1 + benign_f1) / 2, "mcc": mcc, "pr_auc": pr_auc, "note": note}


def analyse(results_root, checks, test_mode):
    """Build the group metrics for CICDDoS2019. Returns one dict per group and model."""
    folder_dir = results_root / FOLDER
    scores = pd.read_csv(folder_dir / "scores_seed42.csv")
    split = pd.read_csv(folder_dir / "split_seed42.csv")
    metrics = pd.read_csv(folder_dir / "metrics_seed42.csv")

    test = split[split["set"] == "test"]
    ref = pd.DataFrame({
        "sample_id": test["sample_id"].to_numpy(),
        "ref_group": test["allocation_group"].astype(str).to_numpy(),
        "ref_binary": test["binary_label"].astype(int).to_numpy(),
        "matched": test["test_row_matches_training_row"].fillna("").astype(str).to_numpy(),
        "conflict": test["match_has_different_binary_label"].fillna("").astype(str).to_numpy(),
    })

    same_ids = (len(scores) == len(ref) and bool(scores["sample_id"].is_unique)
                and set(scores["sample_id"]) == set(ref["sample_id"]))
    add_check(checks, DATASET_NAME + ": the scores cover exactly the test rows of the split", "yes", yes(same_ids), same_ids)
    if not same_ids:
        raise StopRun("the score rows do not match the test rows of the split")

    merged = scores.merge(ref, on="sample_id", how="inner")
    labels_agree = bool((merged["binary_label"].astype(int).to_numpy() == merged["ref_binary"].to_numpy()).all()
                        and (merged["allocation_group"].astype(str).to_numpy() == merged["ref_group"].to_numpy()).all())
    add_check(checks, DATASET_NAME + ": binary and attack labels agree with the split", "yes", yes(labels_agree), labels_agree)
    if not labels_agree:
        raise StopRun("labels in the score file differ from the split")

    y = merged["binary_label"].to_numpy().astype(int)
    matched = (merged["matched"] == "yes").to_numpy()
    n_matched = int(matched.sum())
    n_unmatched = len(y) - n_matched
    conflicts = int((merged["conflict"] == "yes").sum())
    found_sizes = str(len(y)) + " / " + fmt(int((y == 1).sum())) + " / " + fmt(int((y == 0).sum()))
    add_check(checks, DATASET_NAME + ": test set has 6,000 rows: 3,000 DDoS and 3,000 benign",
              "6,000 / 3,000 / 3,000", found_sizes,
              None if test_mode else (len(y) == TEST_ROWS and int((y == 1).sum()) == PER_CLASS
                                      and int((y == 0).sum()) == PER_CLASS))
    add_check(checks, DATASET_NAME + ": matched test rows equal the Stage C count (O10)", EXPECTED_MATCHED, n_matched,
              None if test_mode else n_matched == EXPECTED_MATCHED)
    add_check(checks, DATASET_NAME + ": matched and unmatched groups add up to the test rows", len(y),
              n_matched + n_unmatched, n_matched + n_unmatched == len(y))
    add_check(checks, DATASET_NAME + ": no matched test row has a training row with a different label (O10)", 0, conflicts,
              None if test_mode else conflicts == 0)

    masks = {"all": np.ones(len(y), dtype=bool), "matched": matched, "unmatched": ~matched}
    cutoffs = {"probability": "probability above " + str(PROBABILITY_CUTOFF),
               "decision": "decision score above " + str(SVM_CUTOFF)}
    rows = []
    for group in GROUPS:
        mask = masks[group]
        for key, column, kind in MODEL_COLUMNS:
            score = merged[column].to_numpy(dtype=float)[mask]
            pred = predict_calls(score, kind)
            m = subset_metrics(y[mask], pred, score, kind)
            m.update({"dataset": DATASET_NAME, "subset": group, "model": key,
                      "score_type": kind, "cutoff": cutoffs[kind]})
            rows.append(m)

    # The 'all' group must reproduce the saved Stage F numbers for this dataset.
    saved = metrics[metrics["dataset"] == DATASET_NAME].set_index("model")
    for key, column, kind in MODEL_COLUMNS:
        row = [r for r in rows if r["subset"] == "all" and r["model"] == key][0]
        ref_row = saved.loc[key]
        same_counts = all(int(row[f]) == int(float(ref_row[f])) for f in COUNT_FIELDS)
        same_metrics = all(close_or_both_nan(row[f], ref_row[f]) for f in METRIC_FIELDS)
        ok = same_counts and same_metrics
        add_check(checks, DATASET_NAME + ": " + key + ", all test rows reproduce the saved Stage F counts and metrics",
                  "yes", yes(ok), ok)
    return rows


def group_sizes(rows):
    """Test rows, DDoS and benign per group, from the KNN rows (the same for every model)."""
    sizes = {}
    for r in rows:
        if r["model"] == MODEL_COLUMNS[0][0]:
            sizes[r["subset"]] = r
    return sizes


def write_report(results_root, status, checks, run, rows):
    reports = results_root / "stage_f_match"
    reports.mkdir(parents=True, exist_ok=True)
    write_csv(reports / "validation_checks.csv", ["check", "expected", "found", "status", "note"], checks)
    info = {"script_version": SCRIPT_VERSION, "status": status, "dataset": DATASET_NAME,
            "python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "sklearn": run["sklearn"], "probability_cutoff": PROBABILITY_CUTOFF, "svm_cutoff": SVM_CUTOFF,
            "config_sha256": run["config_sha"], "score_sha256": run["score_sha"], "test_mode": run["test_mode"],
            "seconds": round(time.time() - run["started"], 1), "table_written": status != "FAIL"}
    (reports / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    lines = ["STAGE F EXTRA: MATCHED AND UNMATCHED TEST ROWS, " + DATASET_NAME + ". Status: " + status,
             "=" * 60, ""]
    lines.append("Approved 2026-12-29. Descriptive and post hoc. It does not change the main Stage F results, "
                 "any cut-off, or any model choice.")
    lines.append("Matched = the test row's model inputs equal a training row (Stage C, decision 19, O10). "
                 "Unmatched = every other test row.")
    lines.append("Cut-off rules as in Stage F: probability above " + str(PROBABILITY_CUTOFF)
                 + " for KNN, LR, DT and RF; decision score above " + str(SVM_CUTOFF) + " for SVM.")
    lines.append("scikit-learn " + str(run["sklearn"]) + ". config.yaml SHA-256: " + run["config_sha"])
    if run["test_mode"]:
        lines.append("TEST MODE: exact counts were not compared. Not valid for the real data.")
    lines.append("")
    lines.append("1. Rows in each group")
    sizes = group_sizes(rows)
    if sizes:
        for group in GROUPS:
            r = sizes[group]
            lines.append("   " + group + ": " + fmt(r["test_rows"]) + " (DDoS " + fmt(r["ddos_rows"])
                         + ", benign " + fmt(r["benign_rows"]) + ")")
    else:
        lines.append("   Not computed. See the validation checks.")
    lines.append("")
    lines.append("2. Results per group and model")
    if rows:
        for group in GROUPS:
            lines.append("   " + group + ":")
            for r in [x for x in rows if x["subset"] == group]:
                line = ("      " + r["model"] + " (" + r["cutoff"] + "): PR-AUC " + fmt4(r["pr_auc"])
                        + ", attack recall " + fmt4(r["attack_recall"]) + ", attack precision "
                        + fmt4(r["attack_precision"]) + ", attack F1 " + fmt4(r["attack_f1"]) + ", macro F1 "
                        + fmt4(r["macro_f1"]) + ", MCC " + fmt4(r["mcc"]) + ", accuracy " + fmt4(r["accuracy"])
                        + ", benign recall " + fmt4(r["benign_recall"])
                        + ". Confusion: TN " + fmt(r["TN"]) + ", FP " + fmt(r["FP"]) + ", FN " + fmt(r["FN"])
                        + ", TP " + fmt(r["TP"]) + ".")
                if r["note"]:
                    line += " Note: " + r["note"] + "."
                lines.append(line)
    else:
        lines.append("   Not computed. See the validation checks.")
    lines.append("")
    lines.append("3. Validation checks")
    for row in checks:
        note = ("  (" + row["note"] + ")") if row["note"] else ""
        lines.append("   [" + row["status"] + "] " + row["check"] + " | expected " + str(row["expected"])
                     + ", found " + str(row["found"]) + note)
    lines.append("")
    lines.append("4. What this analysis is not")
    lines.append("   - Not a main result. The main Stage F results are in metrics_seed42.csv and are unchanged.")
    lines.append("   - No training, refitting or tuning. No cut-off was changed or searched.")
    lines.append("   - Small groups give unstable metrics. Compare the groups descriptively. No significance test is run.")
    lines.append("   - The other two datasets are not included. The approval covers CICDDoS2019 only.")
    (reports / "stage_f_match_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Stage F extra: matched and unmatched test rows, CICDDoS2019.")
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
    settings, config_sha = load_config(args.config)
    if int(settings["seed"]) != 42:
        setup_problem("config.yaml seed is " + str(settings["seed"]) + "; the approved seed is 42")
    try:
        import sklearn
    except ImportError:
        setup_problem("scikit-learn is not installed. In VS Code's PowerShell terminal, run:   python -m pip install scikit-learn")

    needed = [args.results_root / FOLDER / name
              for name in ["scores_seed42.csv", "split_seed42.csv", "metrics_seed42.csv"]]
    for path in needed:
        if not path.exists():
            setup_problem("file not found: " + str(path) + ". Stages C, E and F must have run first.")

    run = {"config_sha": config_sha, "started": started, "test_mode": args.test_mode,
           "sklearn": sklearn.__version__, "score_sha": sha256_of(needed[0])}
    checks, rows = [], []
    try:
        rows = analyse(args.results_root, checks, args.test_mode)
    except Exception as problem:
        add_status(checks, DATASET_NAME + ": the analysis completed without a stop", "no stop",
                   str(problem)[:200], "FAIL")
        print("STOPPED: " + str(problem))

    statuses = [c["status"] for c in checks]
    status = "FAIL" if "FAIL" in statuses else "PASS"
    if status != "FAIL":
        out_rows = [{field: cell(r[field]) for field in OUTPUT_FIELDS} for r in rows]
        write_csv(args.results_root / FOLDER / "match_analysis_seed42.csv", OUTPUT_FIELDS, out_rows)

    write_report(args.results_root, status, checks, run, rows)
    print("")
    print("STAGE F EXTRA RESULT: " + status)
    print("Report: " + str(args.results_root / "stage_f_match" / "stage_f_match_summary.txt"))
    if status == "PASS":
        print("Table saved: results\\cicddos2019\\match_analysis_seed42.csv")
    else:
        print("No table was saved. Send back the report before doing anything else.")
    return 2 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
