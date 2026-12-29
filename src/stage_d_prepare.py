"""
Stage D: prepare the features, using training rows only (once per dataset).

What this script does. For each dataset it reads the Stage B sample and the
Stage C split. Then, in this order (decision 7):

  1. Median fill (decision 15). Each missing value (NaN) is replaced with the
     median of its column over the TRAINING rows. Test rows get the same median.
  2. Scale. A standard scaler learns each column's mean and spread from the
     training rows, then applies them to the test rows.
  3. PCA with 25 components (decision 8, provisional). PCA learns its directions
     from the scaled training rows and applies them to the test rows. The share
     of variance kept is recorded.
  4. SMOTE (decision 9). Applied to the training components only, with library
     defaults and seed 42. The training set is already balanced (7,000 per
     class), so SMOTE should add 0 rows. Any added row sends the run to REVIEW.

Every learned number (median, mean, spread, PCA directions) comes from training
rows only. Test rows are only transformed with those numbers. This script does
not train a model and does not grade anything. Stage F grades the test rows.

Run from the project folder in VS Code's PowerShell terminal. Install the
SMOTE library once first:
    python -m pip install imbalanced-learn
    python src\\stage_d_prepare.py
    echo $LASTEXITCODE

Outputs:
  data\\processed\\<folder>\\prep_train_seed42.csv   training rows after preparation
  data\\processed\\<folder>\\prep_test_seed42.csv    test rows after preparation (not graded here)
  results\\<folder>\\prep_seed42.json                medians, means, spreads, variance kept,
                                                    SMOTE count, row counts per fit, versions
  results\\stage_d\\                                 report, validation checks, run_info.json

Exit codes: 0 = PASS or REVIEW (files saved; REVIEW means read the report first),
            1 = setup problem (nothing was written),
            2 = FAIL (the reports are written; no prepared data is saved).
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
from stage_c_split import DATASETS, add_check, feature_columns, sha256_of, yes

SCRIPT_VERSION = "1"
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "results"
DEFAULT_PROCESSED_ROOT = PROJECT_ROOT / "data" / "processed"

PER_CLASS_TRAIN = 7_000           # Stage C: 14,000 training rows, 7,000 per class
PER_CLASS_TEST = 3_000            # Stage C: 6,000 test rows, 3,000 per class
SMOTE_NEIGHBOURS = 5              # imbalanced-learn default, written out so the log shows it
TOLERANCE = 1e-9                  # allowed rounding error for the scaler check


class StopRun(Exception):
    """A problem that stops Stage D. The reports are still written."""


def setup_problem(text):
    print("SETUP PROBLEM (nothing was written):")
    print("  - " + text)
    sys.exit(1)


def add_status(checks, name, expected, found, status, note=""):
    """A validation row with an explicit status (PASS, REVIEW or FAIL)."""
    checks.append({"check": name, "expected": expected, "found": found, "status": status, "note": note})


def prepare_one(name, folder, processed_root, results_root, checks, test_mode, seed, n_components):
    """Prepare one dataset. Returns the three output tables and a summary for the report."""
    from imblearn.over_sampling import SMOTE
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    sample = pd.read_csv(processed_root / folder / "sample_cleaned.csv",
                         dtype={"source_file": str, "original_label": str})
    split = pd.read_csv(results_root / folder / "split_seed42.csv",
                        dtype={"source_file": str, "original_label": str, "allocation_group": str})

    # The split must describe exactly the same rows as the sample.
    same_ids = (len(sample) == len(split) and bool(sample["sample_id"].is_unique)
                and bool(split["sample_id"].is_unique)
                and set(sample["sample_id"]) == set(split["sample_id"]))
    add_check(checks, name + ": the split and the sample have the same sample_id values",
              "yes", yes(same_ids), same_ids)
    if not same_ids:
        raise StopRun(name + ": sample_id values differ between the sample and the split")
    # Put the split rows in the sample's order, so row i describes the same sample row.
    split = split.set_index("sample_id").loc[sample["sample_id"].to_numpy()].reset_index()

    binary = sample["binary_label"].to_numpy().astype(int)
    same_binary = bool((split["binary_label"].to_numpy().astype(int) == binary).all())
    add_check(checks, name + ": binary labels agree between the split and the sample",
              "yes", yes(same_binary), same_binary)
    if not same_binary:
        raise StopRun(name + ": binary labels differ between the split and the sample")

    sets = split["set"].to_numpy()
    is_train = sets == "train"
    is_test = sets == "test"
    if not bool(np.all(is_train | is_test)):
        add_check(checks, name + ": every row is marked train or test", "yes", "no", False)
        raise StopRun(name + ": a row is marked neither train nor test")
    add_check(checks, name + ": every row is marked train or test", "yes", "yes", True)

    train_benign = int((is_train & (binary == 0)).sum())
    train_ddos = int((is_train & (binary == 1)).sum())
    test_benign = int((is_test & (binary == 0)).sum())
    test_ddos = int((is_test & (binary == 1)).sum())
    split_ok = (train_benign == PER_CLASS_TRAIN and train_ddos == PER_CLASS_TRAIN
                and test_benign == PER_CLASS_TEST and test_ddos == PER_CLASS_TEST)
    add_check(checks, name + ": training rows 7,000 per class, test rows 3,000 per class",
              "7,000 / 7,000 and 3,000 / 3,000",
              fmt(train_benign) + " / " + fmt(train_ddos) + " and " + fmt(test_benign) + " / " + fmt(test_ddos),
              None if test_mode else split_ok)

    # Model inputs: numbers or empty cells only, and no infinite values (Stage B turned +inf into NaN).
    features = feature_columns(list(sample.columns))
    raw = sample[features]
    numbers = raw.apply(pd.to_numeric, errors="coerce")
    text_cells = int((raw.notna() & numbers.isna()).to_numpy().sum())
    add_check(checks, name + ": model inputs are numbers or empty cells", 0, text_cells, text_cells == 0)
    X = numbers.astype(float)
    inf_cells = int(np.isinf(X.to_numpy()).sum())
    add_check(checks, name + ": no infinite values in the model inputs", 0, inf_cells, inf_cells == 0)
    if text_cells or inf_cells:
        raise StopRun(name + ": model inputs contain text or infinite values")

    ids = sample["sample_id"].to_numpy()
    train_ids = ids[is_train]
    test_ids = ids[is_test]
    train_X = X[is_train]
    test_X = X[is_test]
    train_labels = binary[is_train]
    groups = split["allocation_group"].to_numpy()

    nan_train = train_X.isna().sum()
    nan_test = test_X.isna().sum()
    columns_with_nan = [c for c in features if nan_train[c] or nan_test[c]]

    # 1. Median fill. The medians are learned from training rows only.
    medians = train_X.median()
    no_median = [c for c in features if pd.isna(medians[c])]
    add_check(checks, name + ": every model input has a training median", "yes", yes(not no_median),
              not no_median, note=("no training value in: " + ", ".join(no_median)) if no_median else "")
    if no_median:
        raise StopRun(name + ": a model input has no training value, so no median can be learned")
    train_filled = train_X.fillna(medians)
    test_filled = test_X.fillna(medians)
    left = int(train_filled.isna().to_numpy().sum() + test_filled.isna().to_numpy().sum())
    add_check(checks, name + ": no missing values left after the median fill", 0, left, left == 0)

    # Record which sample ids each fit received, so the leakage check below can use them.
    fit_log = {"median": sample.loc[train_X.index, "sample_id"].to_numpy()}

    # 2. Scale. Mean and spread are learned from training rows only.
    scaler = StandardScaler()
    scaler.fit(train_filled.to_numpy(dtype=float))
    fit_log["scaler"] = sample.loc[train_filled.index, "sample_id"].to_numpy()
    train_scaled = scaler.transform(train_filled.to_numpy(dtype=float))
    test_scaled = scaler.transform(test_filled.to_numpy(dtype=float))
    zero_var = [features[i] for i, v in enumerate(scaler.var_) if v == 0]
    spread = scaler.var_ > 0
    mean_gap = float(np.abs(train_scaled.mean(axis=0)).max())
    std_gap = float(np.abs(train_scaled.std(axis=0)[spread] - 1).max()) if spread.any() else 0.0
    scaled_ok = mean_gap < TOLERANCE and std_gap < TOLERANCE
    add_check(checks, name + ": scaled training columns have mean 0 and spread 1", "0 and 1",
              "largest gaps " + format(mean_gap, ".1e") + ", " + format(std_gap, ".1e"), scaled_ok,
              note=("columns with no spread (left unscaled): " + ", ".join(zero_var)) if zero_var else "")

    # 3. PCA. The directions are learned from training rows only.
    pca = PCA(n_components=n_components, random_state=seed)
    pca.fit(train_scaled)
    fit_log["pca"] = sample.loc[train_filled.index, "sample_id"].to_numpy()
    train_pcs = pca.transform(train_scaled)
    test_pcs = pca.transform(test_scaled)
    variance_kept = float(pca.explained_variance_ratio_.sum())
    add_check(checks, name + ": PCA keeps " + str(n_components) + " components with a valid variance share",
              n_components, int(pca.n_components_),
              int(pca.n_components_) == n_components and 0.0 < variance_kept <= 1.0,
              note="variance kept: " + format(variance_kept, ".4f"))

    # Leakage check: no test row may appear in any fit, and each fit must use exactly the training rows.
    leaked = sum(int(np.isin(v, test_ids).sum()) for v in fit_log.values())
    used_only_train = all(set(v.tolist()) == set(train_ids.tolist()) for v in fit_log.values())
    add_check(checks, name + ": no test row was used by any fit", 0, leaked, leaked == 0)
    add_check(checks, name + ": each fit used exactly the training rows", "yes", yes(used_only_train),
              used_only_train)
    if leaked or not used_only_train:
        raise StopRun(name + ": a fit used test rows or not exactly the training rows")

    # 4. SMOTE on the training components only, library defaults, seed 42.
    n_train = len(train_labels)
    smote = SMOTE(sampling_strategy="auto", k_neighbors=SMOTE_NEIGHBOURS, random_state=seed)
    fit_log["smote"] = sample.loc[train_filled.index, "sample_id"].to_numpy()
    res_X, res_y = smote.fit_resample(train_pcs, train_labels)
    kept_first = bool(np.array_equal(res_X[:n_train], train_pcs) and np.array_equal(res_y[:n_train], train_labels))
    add_check(checks, name + ": SMOTE keeps the original training rows first and unchanged", "yes",
              yes(kept_first), kept_first)
    added = int(len(res_y) - n_train)
    after_benign = int((res_y == 0).sum())
    after_ddos = int((res_y == 1).sum())
    add_status(checks, name + ": rows added by SMOTE (decision 9 expects 0)", 0, added,
               "PASS" if added == 0 else "REVIEW",
               note="" if added == 0 else "SMOTE added rows although the training set should be balanced; read the report before Stage E")
    balanced = after_benign == after_ddos
    add_check(checks, name + ": training classes equal after SMOTE", "yes", yes(balanced), balanced)

    finite = bool(np.isfinite(res_X).all() and np.isfinite(test_pcs).all())
    add_check(checks, name + ": prepared values are finite (no NaN or infinity)", "yes", yes(finite), finite)

    # Output tables. Synthetic rows (if any) have no sample_id and no attack name.
    pc_names = ["PC" + str(i + 1) for i in range(n_components)]
    synthetic_flag = np.concatenate([np.zeros(n_train, dtype=int), np.ones(added, dtype=int)])
    ids_out = np.concatenate([train_ids.astype(object), np.full(added, None, dtype=object)])
    groups_out = np.concatenate([groups[is_train].astype(object), np.full(added, None, dtype=object)])
    train_out = pd.DataFrame({"sample_id": ids_out, "allocation_group": groups_out,
                              "binary_label": res_y.astype(int), "is_synthetic": synthetic_flag})
    train_out = pd.concat([train_out, pd.DataFrame(res_X, columns=pc_names)], axis=1)
    test_out = pd.DataFrame({"sample_id": test_ids, "allocation_group": groups[is_test],
                             "binary_label": binary[is_test], "is_synthetic": 0})
    test_out = pd.concat([test_out, pd.DataFrame(test_pcs, columns=pc_names)], axis=1)

    prep = {
        "dataset": name, "folder": folder, "seed": seed, "script_version": SCRIPT_VERSION,
        "features": features,
        "columns_with_missing_values": columns_with_nan,
        "missing_cells": {"train": {c: int(nan_train[c]) for c in columns_with_nan},
                          "test": {c: int(nan_test[c]) for c in columns_with_nan}},
        "medians": {c: float(medians[c]) for c in features},
        "means": {c: float(m) for c, m in zip(features, scaler.mean_)},
        "scales": {c: float(s) for c, s in zip(features, scaler.scale_)},
        "zero_variance_columns": zero_var,
        "pca": {"components": int(n_components),
                "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
                "variance_kept": variance_kept},
        "smote": {"sampling_strategy": "auto", "k_neighbors": SMOTE_NEIGHBOURS, "random_state": seed,
                  "training_rows_before": n_train, "benign_before": train_benign, "ddos_before": train_ddos,
                  "rows_added": added, "benign_after": after_benign, "ddos_after": after_ddos},
        "rows_per_fit": {k: int(len(v)) for k, v in fit_log.items()},
        "test_rows_in_any_fit": int(leaked),
    }
    summary = {"dataset": name, "train_rows_before_smote": n_train, "train_rows_after_smote": int(len(res_y)),
               "test_rows": int(is_test.sum()), "rows_added": added, "columns_filled": columns_with_nan,
               "missing_train": int(nan_train.sum()), "missing_test": int(nan_test.sum()),
               "variance_kept": variance_kept, "components": n_components, "zero_variance": zero_var}
    return {"files": (train_out, test_out, prep), "summary": summary}


def write_report(results_root, status, checks, run, summaries):
    reports = results_root / "stage_d"
    reports.mkdir(parents=True, exist_ok=True)
    write_csv(reports / "validation_checks.csv", ["check", "expected", "found", "status", "note"], checks)
    info = {"script_version": SCRIPT_VERSION, "status": status, "python": platform.python_version(),
            "pandas": pd.__version__, "numpy": np.__version__, "sklearn": run["sklearn"],
            "imbalanced_learn": run["imblearn"], "seed": run["seed"], "pca_components": run["components"],
            "config_sha256": run["config_sha"], "sample_sha256": run["sample_sha"],
            "split_sha256": run["split_sha"], "test_mode": run["test_mode"],
            "seconds": round(time.time() - run["started"], 1), "outputs_written": status != "FAIL"}
    (reports / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    lines = ["STAGE D REPORT (Gate 3 input). Status: " + status, "=" * 60, ""]
    lines.append("Seed " + str(run["seed"]) + ". Median fill from training rows. Standard scaler and PCA ("
                 + str(run["components"]) + " components) fitted on training rows. SMOTE with library defaults,"
                 + " seed " + str(run["seed"]) + ", on training components only.")
    lines.append("scikit-learn " + str(run["sklearn"]) + ", imbalanced-learn " + str(run["imblearn"]))
    lines.append("config.yaml SHA-256: " + run["config_sha"])
    if run["test_mode"]:
        lines.append("TEST MODE: exact counts were not compared. Not valid for the real data.")
    lines.append("")
    lines.append("1. Per dataset")
    for s in summaries:
        filled = ", ".join(s["columns_filled"]) if s["columns_filled"] else "none"
        zero = ", ".join(s["zero_variance"]) if s["zero_variance"] else "none"
        lines.append("   " + s["dataset"] + ": training rows " + fmt(s["train_rows_before_smote"])
                     + " before SMOTE, " + fmt(s["train_rows_after_smote"]) + " after; test rows " + fmt(s["test_rows"]))
        lines.append("      missing values filled: " + fmt(s["missing_train"]) + " in training, "
                     + fmt(s["missing_test"]) + " in test (columns: " + filled + ")")
        lines.append("      PCA: " + str(s["components"]) + " components keep " + format(s["variance_kept"], ".4f")
                     + " of the variance")
        lines.append("      SMOTE rows added: " + fmt(s["rows_added"]) + " (decision 9 expects 0)")
        lines.append("      columns with no spread (left unscaled): " + zero)
    lines.append("")
    lines.append("2. Validation checks")
    for row in checks:
        note = ("  (" + row["note"] + ")") if row["note"] else ""
        lines.append("   [" + row["status"] + "] " + row["check"] + " | expected " + str(row["expected"])
                     + ", found " + str(row["found"]) + note)
    lines.append("")
    lines.append("3. Not done in Stage D (by design)")
    lines.append("   - No model training and no test grading (Stages E and F).")
    lines.append("   - No duplicate removal (decision 19).")
    (reports / "stage_d_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Stage D: fill, scale, PCA and SMOTE, fitted on training rows only.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--test-mode", action="store_true",
                        help="synthetic test data only: skips the exact counts of the real samples")
    parser.add_argument("--pca-components", type=int, default=None,
                        help="synthetic test data only: overrides the PCA component count")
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
    transform = settings["transform"]
    if seed != 42:
        setup_problem("config.yaml seed is " + str(seed) + "; the approved seed is 42")
    if not args.test_mode:
        if str(transform["scaler"]) != "standard":
            setup_problem("config.yaml transform.scaler is " + str(transform["scaler"]) + "; the approved value is standard")
        if int(transform["pca_components"]) != 25:
            setup_problem("config.yaml transform.pca_components is " + str(transform["pca_components"]) + "; the approved value is 25")
        if str(transform["smote_target"]) != "auto":
            setup_problem("config.yaml transform.smote_target is " + str(transform["smote_target"]) + "; the approved value is auto")
    n_components = int(transform["pca_components"])
    if args.pca_components is not None:
        if not args.test_mode:
            setup_problem("--pca-components is for synthetic test data only")
        n_components = args.pca_components

    try:
        import sklearn
        import imblearn
    except ImportError:
        setup_problem("scikit-learn or imbalanced-learn is not installed. In VS Code's PowerShell terminal, run:"
                      "   python -m pip install imbalanced-learn")

    for name, folder in DATASETS:
        for path in [args.processed_root / folder / "sample_cleaned.csv",
                     args.results_root / folder / "split_seed42.csv"]:
            if not path.exists():
                setup_problem("file not found: " + str(path) + ". Stages B and C must have run first.")

    run = {"seed": seed, "components": n_components, "config_sha": config_sha, "started": started,
           "test_mode": args.test_mode, "sklearn": sklearn.__version__, "imblearn": imblearn.__version__,
           "sample_sha": {}, "split_sha": {}}
    checks, summaries = [], []
    outputs = {}
    try:
        for name, folder in DATASETS:
            run["sample_sha"][name] = sha256_of(args.processed_root / folder / "sample_cleaned.csv")
            run["split_sha"][name] = sha256_of(args.results_root / folder / "split_seed42.csv")
            result = prepare_one(name, folder, args.processed_root, args.results_root, checks,
                                 args.test_mode, seed, n_components)
            outputs[folder] = result["files"]
            summaries.append(result["summary"])
    except Exception as problem:
        add_status(checks, "run completed without a stop", "no stop", str(problem)[:200], "FAIL")
        print("STOPPED: " + str(problem))

    statuses = [c["status"] for c in checks]
    status = "FAIL" if "FAIL" in statuses else ("REVIEW" if "REVIEW" in statuses else "PASS")
    if status != "FAIL":
        for folder, (train_out, test_out, prep) in outputs.items():
            processed_dir = args.processed_root / folder
            results_dir = args.results_root / folder
            processed_dir.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            train_out.to_csv(processed_dir / "prep_train_seed42.csv", index=False, encoding="utf-8", lineterminator="\n")
            test_out.to_csv(processed_dir / "prep_test_seed42.csv", index=False, encoding="utf-8", lineterminator="\n")
            (results_dir / "prep_seed42.json").write_text(json.dumps(prep, indent=2), encoding="utf-8")

    write_report(args.results_root, status, checks, run, summaries)
    print("")
    print("STAGE D RESULT: " + status)
    print("Report: " + str(args.results_root / "stage_d" / "stage_d_summary.txt"))
    if status == "PASS":
        print("Prepared files saved: data\\<dataset>\\prep_train_seed42.csv and prep_test_seed42.csv")
    elif status == "REVIEW":
        print("REVIEW: prepared files were saved. Read the report before Stage E.")
    else:
        print("No prepared files were saved. Send back the report before doing anything else.")
    return 2 if status == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
