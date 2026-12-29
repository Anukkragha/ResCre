# Workflow

Frozen choices live in `decisions.md`. The step-by-step plan for Stages 2 to 7 is in `preprocessing_plan.md`. Run the stages in order. Each stage writes its output to `results/<dataset>/`, so the report can cite it.

Stage numbers here map to the lettered stages in `preprocessing_plan.md`: Stage 1 is Stage A; Stages 2 and 3 are Stage B (clean and sample); Stage 4 is Stage C (split); Stage 5 is Stage D; Stage 6 is Stage E; Stage 7 is Stage F; Stage 10 covers Stage G (report). Stages 8 and 9 are outside that plan.

## Stage 0: before any full run
- Fill in `decisions.md`.
- The old CICIDS2017 notebook is archived as a reference only (2026-12-23). Results come from the new scripts, so the audit is not a blocker. Check the order: split first, then fit.

## Stage 1: inspect (per file, no modelling)
- Row counts, exact column names, label counts, dtypes, NaN and inf counts, duplicate rows, constant columns, repeated header lines.
- Output: `results/<dataset>/inspection.csv`.

## Stage 2: clean (one function for all datasets)
- Strip spaces from column names. Map labels to binary. Replace +inf with NaN. Do not drop NaN rows; the median fill happens after the split (Stage 5, decision 15). Remove the repeated header rows and log each (decision 16). Remove negative-duration rows and log each (decision 17). Drop the repeated Fwd Header Length column in CICIDS2017 after a full-row check that both copies match, keeping the first (decision 20, approved 2026-12-26). Drop identifiers and the unnamed CICDDoS2019 index (decision 3). Drop the 28 constant columns listed by Stage A (decision 21, approved 2026-12-26). Keep SimillarHTTP in the cleaned data, out of the model inputs (decision 18). Count duplicate rows (definition approved 2026-12-26) and do not remove them until you review (decision 19).
- Log the rows removed at each step. The counts go in the report.

## Stage 3: sample
- 10,000 attack and 10,000 benign rows per dataset (20,000 per dataset, 60,000 in total), seed 42, drawn once after cleaning (decision 6). Save the row indices with file name and line number. Attack rows are shared equally across the DDoS labels, with small labels taken whole (approval A). CICDDoS2019 draws from both folders together (decision 5).
- Count duplicate rows in the sample, per dataset and label. Remove nothing.
- **Review gate 1:** you review the Stage 2 and 3 report before Stage 4.

## Stage 4: split first
- Stratified 70/30 on the full label (Benign plus each DDoS label), seed 42. One split only. Save the indices. The model target stays binary (Benign = 0, DDoS = 1); the attack label is used only for the split and per-label reporting.
- Count test rows whose model inputs match a training row, and report it (decision 19). Remove nothing.
- **Review gate 2:** you review the split report and decide on duplicates. If you choose removal, it is applied and the split is run again before Stage 5.
- CICDDoS2019: the 01-12 and 03-11 folders are combined before the split (decision 5, updated 2026-12-26). No folder-based experiment.
- Nothing after this stage may see test rows.

## Stage 5: fit on training data only
- Fill NaN with the training-split median (decision 15). Then the scaler, then PCA (keep the variance explained), then SMOTE on the training components.
- Apply the fitted objects to the test set. Never refit on test.

## Stage 6: models
- Five classifiers with scikit-learn defaults, no tuning in the reproduction (decision 11). Any later tuning uses cross-validation inside the training data only, never test.
- Record the SVM row cap, k, kernel, C, number of trees and LR solver.

## Stage 7: evaluate on the untouched test set
- Macro F1, attack-class precision and recall, PR-AUC, MCC. Accuracy goes in a secondary column.
- Confusion matrix per model. PR curve. For CICDDoS2019, recall per attack type.
- One fixed split, seed 42 (decision 13, changed 2026-12-26). Report the results on that split. No spread across seeds is reported, and the report says so.

## Stage 8: feature-selection study
- Compare MI, RFE, RF importance, the feature-count sweep, XGBoost and Extra Trees on each dataset, using the same pipeline.

## Stage 9: hybrid model (not started)
- Write the design in `decisions.md` before coding.
- Evaluate it on the same split and metrics as the baselines.

## Stage 10: compare and report
- One comparison table across the three datasets. Do not merge the datasets.
- Optional: train on CICIDS2017 and test on CICDDoS2019, using the feature names they share.

## Stage 11: review
- Review 1 slides: problem, datasets, pipeline in leakage-safe order, results per dataset, comparison with the paper, limitations.
- Likely questions: why PCA comes before SMOTE, why IPs and ports are dropped, why the combined CICDDoS2019 split does not test transfer between folders, why accuracy is not the headline metric, and why there is one split with no spread across seeds.
