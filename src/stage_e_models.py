"""
Stage E: train the five models on the training rows of each dataset (once per dataset).

What this script does. For each dataset it reads the Stage D files (the prepared
training rows and the prepared test rows). Then:

  1. Checks the inputs: the same PC columns in both files, the row counts, and
     that no test row appears among the training rows.
  2. Trains five models with the approved settings. The settings are fixed. Nothing
     is tuned and no model is selected here (decisions 10 and 11):
       KNN:                  5 neighbours
       Logistic regression:  lbfgs solver (scikit-learn default otherwise)
       Decision tree:        no depth limit, random seed 42
       Random forest:        100 trees, random seed 42
       SVM:                  RBF kernel, C = 1, no training cap
  3. Scores every test row with each model. KNN, logistic regression, decision
     tree and random forest give a probability of DDoS. The SVM gives a decision
     score, because it has no probability output by default. The scores are saved
     for Stage F.
  4. Records the fit time, the prediction time, every warning and the library
     versions.

Stage E computes NO evaluation metrics (no accuracy, F1, recall or PR-AUC). Stage F
does that. Test rows are used only to produce scores. They are never used to fit a
model, and the test labels are only copied into the score file, never given to a model.

A warning raised by any model sets the status to REVIEW. The files are still saved,
and you read the warnings before Stage F.

Run from the project folder in VS Code's PowerShell terminal:
    python src\\stage_e_models.py
    echo $LASTEXITCODE

Outputs:
  results\\<folder>\\models_seed42.csv   one row per model: fit time, prediction time,
                                       warnings, settings, library versions
  results\\<folder>\\scores_seed42.csv   one row per test row: sample_id, attack label,
                                       binary label, and one score column per model
  results\\stage_e\\                     report, validation checks, run_info.json

Exit codes: 0 = PASS or REVIEW (files saved; REVIEW means read the warnings first),
            1 = setup problem (nothing was written),
            2 = FAIL (the reports are written; no model or score file is saved).
"""

import argparse
import json
import platform
import sys
import time
import warnings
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
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

PER_CLASS_TRAIN = 7_000           # Stage C split, real rows only
PER_CLASS_TEST = 3_000
EXPECTED_PCS = 25                 # decision 8 (provisional), set in config.yaml
MODEL_ORDER = ["KNN", "LR", "DT", "RF", "SVM"]
WARNING_TEXT_LIMIT = 300          # characters kept per warning in the table


class StopRun(Exception):
    """A problem that stops Stage E. The reports are still written."""


def setup_problem(text):
    print("SETUP PROBLEM (nothing was written):")
    print("  - " + text)
    sys.exit(1)


def add_status(checks, name, expected, found, status, note=""):
    """A validation row with an explicit status (PASS, REVIEW or FAIL)."""
    checks.append({"check": name, "expected": expected, "found": found, "status": status, "note": note})


def build_models(seed, settings):
    """The five models, with the approved settings. Each entry: (model, kind of score)."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    knn_k = int(settings["knn_k"])
    rf_trees = int(settings["rf_trees"])
    lr_solver = str(settings["lr_solver"])
    return {
        "KNN": (KNeighborsClassifier(n_neighbors=knn_k), "probability",
                {"n_neighbors": knn_k}),
        "LR": (LogisticRegression(solver=lr_solver), "probability",
               {"solver": lr_solver}),
        "DT": (DecisionTreeClassifier(random_state=seed), "probability",
               {"random_state": seed}),
        "RF": (RandomForestClassifier(n_estimators=rf_trees, random_state=seed), "probability",
               {"n_estimators": rf_trees, "random_state": seed}),
        "SVM": (SVC(kernel="rbf", C=1.0), "decision_score",
                {"kernel": "rbf", "C": 1.0}),
    }


def score_rows(model, kind, X):
    """Probability of DDoS (class 1) or the SVM decision score, for every row of X."""
    if kind == "probability":
        classes = list(model.classes_)
        if classes != [0, 1]:
            raise StopRun("a model learned classes " + str(classes) + " instead of [0, 1]")
        return model.predict_proba(X)[:, classes.index(1)]
    return model.decision_function(X)


def run_one(name, folder, processed_root, checks, test_mode, seed, settings):
    """Train and score the five models for one dataset. Returns the tables and a summary."""
    train = pd.read_csv(processed_root / folder / "prep_train_seed42.csv")
    test = pd.read_csv(processed_root / folder / "prep_test_seed42.csv")

    pcs = [c for c in train.columns if c.startswith("PC")]
    test_pcs = [c for c in test.columns if c.startswith("PC")]
    same_inputs = pcs == test_pcs
    add_check(checks, name + ": training and test files have the same PC input columns", "yes",
              yes(same_inputs), same_inputs)
    if not same_inputs:
        raise StopRun(name + ": the PC columns differ between the training and test files")
    if not test_mode:
        add_check(checks, name + ": PC input columns = " + str(EXPECTED_PCS), EXPECTED_PCS, len(pcs),
                  len(pcs) == EXPECTED_PCS)

    real = train[train["is_synthetic"] == 0]
    synthetic_rows = int((train["is_synthetic"] == 1).sum())
    real_benign = int((real["binary_label"] == 0).sum())
    real_ddos = int((real["binary_label"] == 1).sum())
    test_benign = int((test["binary_label"] == 0).sum())
    test_ddos = int((test["binary_label"] == 1).sum())
    counts_ok = (real_benign == PER_CLASS_TRAIN and real_ddos == PER_CLASS_TRAIN
                 and test_benign == PER_CLASS_TEST and test_ddos == PER_CLASS_TEST)
    add_check(checks, name + ": training rows 7,000 per class, test rows 3,000 per class",
              "7,000 / 7,000 and 3,000 / 3,000",
              fmt(real_benign) + " / " + fmt(real_ddos) + " and " + fmt(test_benign) + " / " + fmt(test_ddos),
              None if test_mode else counts_ok)

    # No sample_id may be both a training row and a test row. This is the leakage check.
    train_ids = {int(v) for v in real["sample_id"]}
    test_ids = {int(v) for v in test["sample_id"]}
    overlap = len(train_ids & test_ids)
    add_check(checks, name + ": no sample_id is both a training row and a test row", 0, overlap, overlap == 0)
    if overlap:
        raise StopRun(name + ": " + str(overlap) + " sample_id values are in both the training and the test rows")

    X_train = train[pcs].to_numpy(dtype=float)
    y_train = train["binary_label"].to_numpy().astype(int)
    X_test = test[pcs].to_numpy(dtype=float)
    finite_inputs = bool(np.isfinite(X_train).all() and np.isfinite(X_test).all())
    add_check(checks, name + ": model inputs are finite", "yes", yes(finite_inputs), finite_inputs)
    if not finite_inputs:
        raise StopRun(name + ": a model input is NaN or infinite")

    # Every fit below receives the training frame only. Its sample_ids are recorded and
    # compared with the test ids, so a test row in a fit would be counted and reported.
    fit_ids = {int(v) for v in train["sample_id"].dropna()}
    test_rows_in_fit = len(fit_ids & test_ids)
    add_check(checks, name + ": no test row was used by any fit", 0, test_rows_in_fit, test_rows_in_fit == 0)
    if test_rows_in_fit:
        raise StopRun(name + ": a fit would use test rows")

    import sklearn
    models = build_models(seed, settings)
    scores = pd.DataFrame({"sample_id": test["sample_id"].to_numpy(),
                           "allocation_group": test["allocation_group"].to_numpy(),
                           "binary_label": test["binary_label"].to_numpy().astype(int)})
    model_rows = []
    for key in MODEL_ORDER:
        model, kind, params = models[key]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            model.fit(X_train, y_train)                    # training rows only
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            score = score_rows(model, kind, X_test)        # test rows: scores only, no metrics
            predict_seconds = time.perf_counter() - start
        warning_texts = [w.category.__name__ + ": " + str(w.message) for w in caught]

        finite_scores = bool(np.isfinite(score).all())
        add_check(checks, name + ": " + key + " gives one finite score per test row", len(test),
                  len(score), finite_scores and len(score) == len(test))
        if kind == "probability":
            in_range = bool(((score >= 0) & (score <= 1)).all())
            add_check(checks, name + ": " + key + " probabilities are between 0 and 1", "yes", yes(in_range), in_range)
        scores["score_" + key] = score

        if warning_texts:
            add_status(checks, name + ": " + key + " raised warnings", 0, len(warning_texts), "REVIEW",
                       note=warning_texts[0][:WARNING_TEXT_LIMIT])
        else:
            add_status(checks, name + ": " + key + " raised no warnings", 0, 0, "PASS")

        model_rows.append({
            "dataset": name, "model": key, "score_type": kind,
            "training_rows": int(len(train)), "synthetic_training_rows": synthetic_rows,
            "test_rows": int(len(test)), "test_rows_used_in_fit": int(test_rows_in_fit),
            "fit_seconds": round(fit_seconds, 3), "predict_seconds": round(predict_seconds, 3),
            "warnings_count": len(warning_texts),
            "warnings_text": " | ".join(t[:WARNING_TEXT_LIMIT] for t in warning_texts),
            "settings": json.dumps(params, sort_keys=True),
            "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "python": platform.python_version(),
        })

    summary = {"dataset": name, "training_rows": int(len(train)), "synthetic_training_rows": synthetic_rows,
               "test_rows": int(len(test)), "models": model_rows}
    return {"models": model_rows, "scores": scores, "summary": summary}


def write_report(results_root, status, checks, run, summaries):
    reports = results_root / "stage_e"
    reports.mkdir(parents=True, exist_ok=True)
    write_csv(reports / "validation_checks.csv", ["check", "expected", "found", "status", "note"], checks)
    info = {"script_version": SCRIPT_VERSION, "status": status, "python": platform.python_version(),
            "pandas": pd.__version__, "numpy": np.__version__, "sklearn": run["sklearn"], "seed": run["seed"],
            "config_sha256": run["config_sha"], "prep_sha256": run["prep_sha"], "test_mode": run["test_mode"],
            "seconds": round(time.time() - run["started"], 1), "outputs_written": status != "FAIL"}
    (reports / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    lines = ["STAGE E REPORT (Gate 4 input). Status: " + status, "=" * 60, ""]
    lines.append("Trained on the training rows only. Scores only for the test rows. No metrics are computed here (Stage F).")
    lines.append("Settings (decisions 10 and 11): KNN 5 neighbours; logistic regression lbfgs; decision tree and "
                 "random forest seed 42 (forest 100 trees); SVM RBF, C = 1, no training cap.")
    lines.append("scikit-learn " + str(run["sklearn"]) + ", seed " + str(run["seed"]))
    lines.append("config.yaml SHA-256: " + run["config_sha"])
    if run["test_mode"]:
        lines.append("TEST MODE: exact counts were not compared. Not valid for the real data.")
    lines.append("")
    lines.append("1. Per dataset and model (fit seconds, predict seconds, warnings)")
    for s in summaries:
        lines.append("   " + s["dataset"] + ": training rows " + fmt(s["training_rows"]) + " (synthetic "
                     + fmt(s["synthetic_training_rows"]) + "), test rows " + fmt(s["test_rows"]))
        for m in s["models"]:
            lines.append("      " + m["model"] + " (" + m["score_type"] + "): fit " + str(m["fit_seconds"])
                         + " s, predict " + str(m["predict_seconds"]) + " s, warnings " + str(m["warnings_count"]))
    lines.append("")
    lines.append("2. Validation checks")
    for row in checks:
        note = ("  (" + row["note"] + ")") if row["note"] else ""
        lines.append("   [" + row["status"] + "] " + row["check"] + " | expected " + str(row["expected"])
                     + ", found " + str(row["found"]) + note)
    lines.append("")
    lines.append("3. Not done in Stage E (by design)")
    lines.append("   - No evaluation metrics (accuracy, F1, recall, PR-AUC): Stage F.")
    lines.append("   - No tuning and no model selection: every setting is fixed in config.yaml.")
    (reports / "stage_e_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Stage E: train the five models on the training rows and save test scores.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--test-mode", action="store_true",
                        help="synthetic test data only: skips the exact counts of the real samples")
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
    models_settings = settings["models"]
    if seed != 42:
        setup_problem("config.yaml seed is " + str(seed) + "; the approved seed is 42")
    if models_settings.get("svm_max_train_rows") is not None:
        setup_problem("config.yaml models.svm_max_train_rows is set; decision 10 says no cap")
    if int(models_settings["knn_k"]) != 5:
        setup_problem("config.yaml models.knn_k is " + str(models_settings["knn_k"]) + "; the approved value is 5")
    if int(models_settings["rf_trees"]) != 100:
        setup_problem("config.yaml models.rf_trees is " + str(models_settings["rf_trees"]) + "; the approved value is 100")
    if str(models_settings["lr_solver"]) != "lbfgs":
        setup_problem("config.yaml models.lr_solver is " + str(models_settings["lr_solver"]) + "; the approved value is lbfgs")

    try:
        import sklearn
    except ImportError:
        setup_problem("scikit-learn is not installed. In VS Code's PowerShell terminal, run:   python -m pip install scikit-learn")

    for name, folder in DATASETS:
        for path in [args.processed_root / folder / "prep_train_seed42.csv",
                     args.processed_root / folder / "prep_test_seed42.csv",
                     args.results_root / folder / "prep_seed42.json"]:
            if not path.exists():
                setup_problem("Stage D output not found: " + str(path) + ". Stage D must have run first.")

    run = {"seed": seed, "config_sha": config_sha, "started": started, "test_mode": args.test_mode,
           "sklearn": sklearn.__version__, "prep_sha": {}}
    checks, summaries, outputs = [], [], {}
    try:
        for name, folder in DATASETS:
            run["prep_sha"][name] = {
                "train": sha256_of(args.processed_root / folder / "prep_train_seed42.csv"),
                "test": sha256_of(args.processed_root / folder / "prep_test_seed42.csv")}
            result = run_one(name, folder, args.processed_root, checks, args.test_mode, seed, models_settings)
            outputs[folder] = result
            summaries.append(result["summary"])
    except Exception as problem:
        add_status(checks, "run completed without a stop", "no stop", str(problem)[:200], "FAIL")
        print("STOPPED: " + str(problem))

    statuses = [c["status"] for c in checks]
    status = "FAIL" if "FAIL" in statuses else ("REVIEW" if "REVIEW" in statuses else "PASS")
    if status != "FAIL":
        for folder, result in outputs.items():
            results_dir = args.results_root / folder
            results_dir.mkdir(parents=True, exist_ok=True)
            write_csv(results_dir / "models_seed42.csv",
                      ["dataset", "model", "score_type", "training_rows", "synthetic_training_rows", "test_rows",
                       "test_rows_used_in_fit", "fit_seconds", "predict_seconds", "warnings_count", "warnings_text",
                       "settings", "sklearn", "numpy", "pandas", "python"], result["models"])
            result["scores"].to_csv(results_dir / "scores_seed42.csv", index=False, encoding="utf-8",
                                    lineterminator="\n")

    write_report(args.results_root, status, checks, run, summaries)
    print("")
    print("STAGE E RESULT: " + status)
    print("Report: " + str(args.results_root / "stage_e" / "stage_e_summary.txt"))
    if status == "PASS":
        print("Model and score files saved: results\\<dataset>\\models_seed42.csv and scores_seed42.csv")
    elif status == "REVIEW":
        print("REVIEW: model and score files were saved. Read the warnings in the report before Stage F.")
    else:
        print("No model or score file was saved. Send back the report before doing anything else.")
    return 2 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
