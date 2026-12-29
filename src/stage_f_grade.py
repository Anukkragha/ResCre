"""
Stage F: grade the test scores, once per dataset.

What this script does. For each dataset it reads the Stage E score file, the Stage E
model table (for warnings) and the Stage C split (to check the test rows). Then:

  1. Checks the scores against the split: the same test rows, the same binary and
     attack labels, one score column per model, finite scores, probabilities
     between 0 and 1, and (real data only) 3,000 DDoS and 3,000 benign test rows.
  2. Turns each score into a yes/no call with the approved cut-off rules
     (approved 2026-12-29). These are the scikit-learn default prediction rules:
       KNN, logistic regression, decision tree, random forest:
           DDoS if the probability is above 0.5
       SVM:
           DDoS if the decision score is above 0
  3. Computes the metrics on the test rows (plan, Stage F): the confusion matrix,
     attack recall, benign recall, attack precision, attack F1, benign F1, macro F1,
     MCC and accuracy (secondary, decision 12). PR-AUC is computed from the raw
     scores, with no cut-off. It is the average precision, the usual step-wise area
     under the precision-recall curve. Its baseline is the share of DDoS rows (0.5).
  4. Computes attack recall for each DDoS label (per-label reporting, approved
     2026-12-26). The label is used only for this reporting.
  5. Carries every model warning from Stage E into the report. Under Gate 4
     decision A (O12) the results are reported as they are, with the warning shown.

Stage F is run ONCE. If a dataset's metrics file already exists, the script stops
before grading, because grading the test set again would be a second look at it.

Stage F reads only the saved scores, the split and the Stage E model table. It does
not train, refit or tune any model. The test labels are used only to count results.

Run from the project folder in VS Code's PowerShell terminal:
    python src\\stage_f_grade.py
    echo $LASTEXITCODE

Outputs:
  results\\<folder>\\metrics_seed42.csv          one row per model: confusion counts and metrics
  results\\<folder>\\per_label_recall_seed42.csv attack recall for each DDoS label, per model
  results\\stage_f\\                             report, validation checks, run_info.json

Exit codes: 0 = PASS or REVIEW (files saved; REVIEW means read the report first),
            1 = setup problem, or a dataset was already graded (nothing was written),
            2 = FAIL (the reports are written; no metrics file is saved).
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

SCRIPT_VERSION = "1"
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"

PROBABILITY_CUTOFF = 0.5          # approved 2026-12-29: DDoS if probability is above 0.5
SVM_CUTOFF = 0.0                  # approved 2026-12-29: DDoS if decision score is above 0
PER_CLASS_TEST = 3_000            # Stage C split, real data only
WARNING_NOTE_LIMIT = 300

# (model name, column in the score file, kind of score)
MODEL_COLUMNS = [("KNN", "score_KNN", "probability"), ("LR", "score_LR", "probability"),
                 ("DT", "score_DT", "probability"), ("RF", "score_RF", "probability"),
                 ("SVM", "score_SVM", "decision")]


class StopRun(Exception):
    """A problem that stops Stage F. The reports are still written."""


def setup_problem(text):
    print("SETUP PROBLEM (nothing was written):")
    print("  - " + text)
    sys.exit(1)


def add_status(checks, name, expected, found, status, note=""):
    checks.append({"check": name, "expected": expected, "found": found, "status": status, "note": note})


def predict_calls(score, kind):
    """The yes/no call (1 = DDoS, 0 = benign) for a score array, under the approved rule."""
    cutoff = PROBABILITY_CUTOFF if kind == "probability" else SVM_CUTOFF
    return (np.asarray(score, dtype=float) > cutoff).astype(int)


def safe_divide(top, bottom):
    return float(top) / float(bottom) if bottom else float("nan")


def metrics_for(y, pred, score, kind):
    """Confusion counts and metrics. y and pred are 0/1 arrays; score is the raw score."""
    from sklearn.metrics import average_precision_score

    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    n = len(y)
    attack_precision = safe_divide(tp, tp + fp)
    attack_recall = safe_divide(tp, tp + fn)
    benign_precision = safe_divide(tn, tn + fn)
    benign_recall = safe_divide(tn, tn + fp)
    attack_f1 = safe_divide(2 * tp, 2 * tp + fp + fn)
    benign_f1 = safe_divide(2 * tn, 2 * tn + fn + fp)
    macro_f1 = (attack_f1 + benign_f1) / 2
    mcc_denominator = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else float("nan")
    pr_auc = float(average_precision_score(y, score))
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "accuracy": safe_divide(tp + tn, n),
            "attack_precision": attack_precision, "attack_recall": attack_recall,
            "benign_precision": benign_precision, "benign_recall": benign_recall,
            "attack_f1": attack_f1, "benign_f1": benign_f1, "macro_f1": macro_f1, "mcc": mcc,
            "pr_auc": pr_auc, "pr_auc_baseline": safe_divide(int((y == 1).sum()), n),
            "score_type": kind}


def grade_one(name, folder, results_root, checks, test_mode):
    """Grade one dataset. Returns the metrics rows, the per-label rows and a summary."""
    scores = pd.read_csv(results_root / folder / "scores_seed42.csv")
    split = pd.read_csv(results_root / folder / "split_seed42.csv")
    model_table = pd.read_csv(results_root / folder / "models_seed42.csv")

    # The scores must cover exactly the test rows of the split, with the same labels.
    test_split = split[split["set"] == "test"][["sample_id", "allocation_group", "binary_label"]]
    same_ids = (len(scores) == len(test_split) and bool(scores["sample_id"].is_unique)
                and set(scores["sample_id"]) == set(test_split["sample_id"]))
    add_check(checks, name + ": the scores cover exactly the test rows of the split", "yes", yes(same_ids), same_ids)
    if not same_ids:
        raise StopRun(name + ": the score rows do not match the test rows of the split")
    ref = test_split.rename(columns={"allocation_group": "ref_group", "binary_label": "ref_binary"})
    merged = scores.merge(ref, on="sample_id", how="inner")
    labels_agree = bool((merged["binary_label"].astype(int).to_numpy() == merged["ref_binary"].astype(int).to_numpy()).all()
                        and (merged["allocation_group"].astype(str).to_numpy() == merged["ref_group"].astype(str).to_numpy()).all())
    add_check(checks, name + ": binary and attack labels agree with the split", "yes", yes(labels_agree), labels_agree)
    if not labels_agree:
        raise StopRun(name + ": labels in the score file differ from the split")

    y = scores["binary_label"].to_numpy().astype(int)
    groups = scores["allocation_group"].astype(str).to_numpy()
    attack_rows = int((y == 1).sum())
    benign_rows = int((y == 0).sum())
    counts_ok = attack_rows == PER_CLASS_TEST and benign_rows == PER_CLASS_TEST
    add_check(checks, name + ": test set has 3,000 DDoS and 3,000 benign rows", "3,000 / 3,000",
              fmt(attack_rows) + " / " + fmt(benign_rows), None if test_mode else counts_ok)

    missing = [col for _, col, _ in MODEL_COLUMNS if col not in scores.columns]
    add_check(checks, name + ": one score column per model", "yes", yes(not missing), not missing,
              note=("missing: " + ", ".join(missing)) if missing else "")
    if missing:
        raise StopRun(name + ": score columns are missing")

    metrics_rows, label_rows, warning_lines = [], [], []
    summary_models = []
    labels_ddos = sorted(set(groups[y == 1]))
    for key, column, kind in MODEL_COLUMNS:
        score = scores[column].to_numpy(dtype=float)
        finite = bool(np.isfinite(score).all())
        add_check(checks, name + ": " + key + " scores are finite", "yes", yes(finite), finite)
        if kind == "probability":
            in_range = bool(((score >= 0) & (score <= 1)).all())
            add_check(checks, name + ": " + key + " probabilities are between 0 and 1", "yes", yes(in_range), in_range)
        pred = predict_calls(score, kind)
        m = metrics_for(y, pred, score, kind)
        cutoff_text = ("probability above " + str(PROBABILITY_CUTOFF)) if kind == "probability" \
            else ("decision score above " + str(SVM_CUTOFF))

        total = m["TN"] + m["FP"] + m["FN"] + m["TP"]
        add_check(checks, name + ": " + key + " confusion counts add up to the test rows", len(y), total, total == len(y))
        defined = all(not (isinstance(m[k], float) and np.isnan(m[k])) for k in
                      ["accuracy", "attack_precision", "attack_recall", "benign_recall", "attack_f1", "benign_f1", "mcc"])
        if not defined:
            add_status(checks, name + ": " + key + " metrics are defined", "yes", "no", "REVIEW",
                       note="a denominator is zero, so some metric is undefined (shown as nan)")
        else:
            add_check(checks, name + ": " + key + " metrics are defined", "yes", "yes", True)

        # Warnings from Stage E. They are reported with the result; they do not change the status.
        warn_row = model_table[model_table["model"] == key]
        warn_count = int(warn_row["warnings_count"].iloc[0]) if len(warn_row) else 0
        warn_text = str(warn_row["warnings_text"].iloc[0]) if len(warn_row) and isinstance(warn_row["warnings_text"].iloc[0], str) else ""
        if warn_count:
            add_status(checks, name + ": " + key + " carries a Stage E warning into these results", 0, warn_count,
                       "PASS", note="reported as is (Gate 4 decision A, O12): " + warn_text[:WARNING_NOTE_LIMIT])
            warning_lines.append(name + " " + key + ": " + str(warn_count) + " warning(s) from Stage E, reported as is (Gate 4 decision A, O12): " + warn_text[:WARNING_NOTE_LIMIT])

        metrics_rows.append({"dataset": name, "model": key, "score_type": kind, "cutoff_rule": cutoff_text,
                             "test_rows": len(y), "ddos_rows": attack_rows, "benign_rows": benign_rows,
                             "TN": m["TN"], "FP": m["FP"], "FN": m["FN"], "TP": m["TP"],
                             "accuracy": m["accuracy"], "attack_precision": m["attack_precision"],
                             "attack_recall": m["attack_recall"], "benign_recall": m["benign_recall"],
                             "attack_f1": m["attack_f1"], "benign_f1": m["benign_f1"], "macro_f1": m["macro_f1"],
                             "mcc": m["mcc"], "pr_auc": m["pr_auc"], "pr_auc_baseline": m["pr_auc_baseline"],
                             "stage_e_warnings_count": warn_count,
                             "stage_e_warnings_text": warn_text[:WARNING_NOTE_LIMIT]})

        per_label_total = 0
        for label in labels_ddos:
            mask = (y == 1) & (groups == label)
            size = int(mask.sum())
            per_label_total += size
            detected = int((pred[mask] == 1).sum())
            label_rows.append({"dataset": name, "model": key, "allocation_group": label, "test_rows": size,
                               "detected_as_ddos": detected, "recall": safe_divide(detected, size)})
        if not test_mode:
            add_check(checks, name + ": " + key + " per-label DDoS test rows add up to 3,000", 3000, per_label_total,
                      per_label_total == PER_CLASS_TEST)
        summary_models.append({"model": key, "score_type": kind, "cutoff": cutoff_text, "warnings": warn_count, **m})

    if not test_mode:
        add_check(checks, name + ": share of DDoS rows in the test set = 0.5 (PR-AUC baseline)", 0.5,
                  round(attack_rows / len(y), 6), abs(attack_rows / len(y) - 0.5) < 1e-12)
    summary = {"dataset": name, "test_rows": len(y), "ddos_rows": attack_rows, "benign_rows": benign_rows,
               "models": summary_models}
    return {"metrics": metrics_rows, "labels": label_rows, "summary": summary, "warnings": warning_lines}


def fmt4(value):
    return "undefined" if (isinstance(value, float) and np.isnan(value)) else format(float(value), ".4f")


def write_report(results_root, status, checks, run, summaries, warning_lines):
    reports = results_root / "stage_f"
    reports.mkdir(parents=True, exist_ok=True)
    write_csv(reports / "validation_checks.csv", ["check", "expected", "found", "status", "note"], checks)
    info = {"script_version": SCRIPT_VERSION, "status": status, "python": platform.python_version(),
            "pandas": pd.__version__, "numpy": np.__version__, "sklearn": run["sklearn"],
            "probability_cutoff": PROBABILITY_CUTOFF, "svm_cutoff": SVM_CUTOFF,
            "config_sha256": run["config_sha"], "score_sha256": run["score_sha"], "test_mode": run["test_mode"],
            "seconds": round(time.time() - run["started"], 1), "outputs_written": status != "FAIL"}
    (reports / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    lines = ["STAGE F REPORT (Gate 5 input). Status: " + status, "=" * 60, ""]
    lines.append("Test rows only. Cut-off rules (approved 2026-12-29): probability above 0.5 for KNN, LR, DT and RF; "
                 "decision score above 0 for SVM. PR-AUC is computed from the raw scores (average precision).")
    lines.append("scikit-learn " + str(run["sklearn"]) + ". Stage F is run once per dataset.")
    lines.append("config.yaml SHA-256: " + run["config_sha"])
    if run["test_mode"]:
        lines.append("TEST MODE: exact counts were not compared. Not valid for the real data.")
    lines.append("")
    lines.append("1. Model warnings carried into these results (O12)")
    if warning_lines:
        for w in warning_lines:
            lines.append("   " + w)
    else:
        lines.append("   None.")
    lines.append("")
    lines.append("2. Results on the test rows (per dataset and model)")
    for s in summaries:
        lines.append("   " + s["dataset"] + ": test rows " + fmt(s["test_rows"]) + " (DDoS "
                     + fmt(s["ddos_rows"]) + ", benign " + fmt(s["benign_rows"]) + ")")
        for m in s["models"]:
            lines.append("      " + m["model"] + " (" + m["cutoff"] + "): PR-AUC " + fmt4(m["pr_auc"])
                         + ", attack recall " + fmt4(m["attack_recall"]) + ", attack precision "
                         + fmt4(m["attack_precision"]) + ", attack F1 " + fmt4(m["attack_f1"]) + ", macro F1 "
                         + fmt4(m["macro_f1"]) + ", MCC " + fmt4(m["mcc"]) + ", accuracy " + fmt4(m["accuracy"])
                         + ", benign recall " + fmt4(m["benign_recall"])
                         + ". Confusion: TN " + fmt(m["TN"]) + ", FP " + fmt(m["FP"]) + ", FN " + fmt(m["FN"])
                         + ", TP " + fmt(m["TP"]) + "."
                         + (" Stage E warning carried into this result, see O12 and section 1." if m["warnings"] else ""))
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
    (reports / "stage_f_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Stage F: grade the test scores, once per dataset.")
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

    for name, folder in DATASETS:
        for path in [args.results_root / folder / "scores_seed42.csv",
                     args.results_root / folder / "split_seed42.csv",
                     args.results_root / folder / "models_seed42.csv"]:
            if not path.exists():
                setup_problem("file not found: " + str(path) + ". Stages C and E must have run first.")
        if (args.results_root / folder / "metrics_seed42.csv").exists():
            setup_problem("Stage F has already graded " + name + " (results\\" + folder + "\\metrics_seed42.csv exists). "
                          "The test set is graded once, and grading it again would be a second look at it. "
                          "Nothing was written. Ask before any re-run.")

    run = {"config_sha": config_sha, "started": started, "test_mode": args.test_mode,
           "sklearn": sklearn.__version__, "score_sha": {}}
    checks, summaries, outputs, warning_lines = [], [], {}, []
    try:
        for name, folder in DATASETS:
            run["score_sha"][name] = sha256_of(args.results_root / folder / "scores_seed42.csv")
            result = grade_one(name, folder, args.results_root, checks, args.test_mode)
            outputs[folder] = result
            summaries.append(result["summary"])
            warning_lines.extend(result["warnings"])
    except Exception as problem:
        add_status(checks, "run completed without a stop", "no stop", str(problem)[:200], "FAIL")
        print("STOPPED: " + str(problem))

    statuses = [c["status"] for c in checks]
    status = "FAIL" if "FAIL" in statuses else ("REVIEW" if "REVIEW" in statuses else "PASS")
    if status != "FAIL":
        for folder, result in outputs.items():
            results_dir = args.results_root / folder
            results_dir.mkdir(parents=True, exist_ok=True)
            write_csv(results_dir / "metrics_seed42.csv",
                      ["dataset", "model", "score_type", "cutoff_rule", "test_rows", "ddos_rows", "benign_rows",
                       "TN", "FP", "FN", "TP", "accuracy", "attack_precision", "attack_recall", "benign_recall",
                       "attack_f1", "benign_f1", "macro_f1", "mcc", "pr_auc", "pr_auc_baseline",
                       "stage_e_warnings_count", "stage_e_warnings_text"], result["metrics"])
            write_csv(results_dir / "per_label_recall_seed42.csv",
                      ["dataset", "model", "allocation_group", "test_rows", "detected_as_ddos", "recall"], result["labels"])

    write_report(args.results_root, status, checks, run, summaries, warning_lines)
    print("")
    print("STAGE F RESULT: " + status)
    print("Report: " + str(args.results_root / "stage_f" / "stage_f_summary.txt"))
    if status == "PASS":
        print("Metrics saved: results\\<dataset>\\metrics_seed42.csv and per_label_recall_seed42.csv")
    elif status == "REVIEW":
        print("REVIEW: metrics were saved. Read the report before going further.")
    else:
        print("No metrics were saved. Send back the report before doing anything else.")
    return 2 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
