# Preprocessing and reproduction plan

Status: **approved by you on 2026-12-23 (items A to L, section 5), with updates on 2026-12-26 marked in section 5. Stage A has been run on your PC (PASS). Stages B to G not started; they wait for your approval of this updated plan.**
Last updated: 2026-12-26
Related files: `docs/decisions.md` (decision numbers below), `docs/workflow.md`, `config.yaml`

---

## 1. The idea in plain words

Think of each dataset as a large question bank for an exam.

1. Check the bank for broken questions.
2. Pick a fair set of questions.
3. Split the set into practice questions and a final exam.
4. Use only the practice questions to set up the tools (cleaning rules, scales, PCA).
5. Train the five models on the practice questions.
6. Grade the models once on the final exam.

The final exam is not looked at until step 6. Every stage below follows this order. The most common mistake in this kind of work is letting the exam leak into the practice, which makes the results look better than they are.

---

## 2. What is already decided

| Decision | Status | Meaning |
|---|---|---|
| 3 Identifier columns | Approved (E); index drop approved 2026-12-26 | Drop Flow ID, IPs, ports and Timestamp; drop the unnamed CICDDoS2019 index as a non-feature column (Stage A found it is not a row number) |
| 4 Split | Approved (J); full-label stratification approved 2026-12-26 | One fixed stratified 70/30 split on the full label (Benign plus each DDoS label), seed 42; the 70/30 ratio matches the paper |
| 5 CICDDoS2019 split | Updated 2026-12-26 (your instruction) | Combine the 01-12 and 03-11 folders; stratified 70/30 split on the full label, seed 42. No folder-based experiment |
| 6 Sampling | Approved (A); 20,000 per dataset confirmed 2026-12-26 | 10,000 attack and 10,000 benign rows per dataset (60,000 in total), seed 42; attack rows shared equally across DDoS labels, small labels taken whole |
| 7 Order of steps | Approved (I) | Split first; scaler, PCA and SMOTE fitted on training data only; we follow the paper's text, not Fig. 1 |
| 8 PCA | Approved, provisional | 25 components; record the variance they keep |
| 9 SMOTE | Approved | Training split only, default settings |
| 10 SVM cap | Approved | No cap; record fit time |
| 11 Hyperparameters | Approved | Library defaults; record library versions |
| 13 Seed | Changed 2026-12-26 (your confirmation) | Seed 42 only: one fixed split and one run per model. The sample is drawn once with seed 42. Seeds 43 and 44 are removed |
| 15 NaN and +inf | Approved (option C) | +inf becomes NaN; NaN is filled with the training median; rows are kept |
| 16 Header copies | Approved | Remove the 59 repeated header rows; log each |
| 17 Negative durations | Approved | Remove the 129 benign rows; log file name and line number. DDoS rows with negative durations are flagged for review |
| 18 SimillarHTTP | Approved (B) | Kept in the cleaned data; left out of the model inputs (it holds text) |
| 19 Duplicate rows | Approved (D); removal decision updated 2026-12-26 | Counted and reported in the sample and across each split; not removed until you review. A full-data check was not done (stated limitation) |
| 20 Duplicate column | Approved (G); method approved 2026-12-26 | "Fwd Header Length" (CICIDS2017): keep the first copy and drop the second by position, after a full-row check that both match |
| 21 Constant columns | Approved (F); drop approved 2026-12-26 | Drop the 28 columns listed by Stage A (8 CICIDS2017, 8 CICIDS2018, 12 CICDDoS2019) |
| 22 Class mix | Approved (K) | Full dataset: natural mix. Balanced 10,000 + 10,000 only for the reproduction. Improvement runs: natural mix |
| Stage 0 | Approved | Old CICIDS2017 notebook is archived; new scripts are authoritative |
| Folder layout | Approved (L) | Checked by Stage A against the expected layout |
| O5 labels | Approved (H) | UDP-lag and UDPLag stay separate labels until observation O5 is resolved |

All items A to L are approved (section 5 records each answer). Decisions 4, 5, 13, 19, 20 and 21 were updated on 2026-12-26 (section 5). Decisions 12 and 14 are unchanged.

---

## 3. The stages

Each stage lists what it does, why, what it produces, and what is checked.

### Stage A: Count and check (reads all 36 files once, changes nothing)

**What it does.** Reads every row of every raw file, using the same reader as Phase 1, and counts:
- rows per file and per label;
- repeated header rows (expected 59, all in CICIDS2018);
- negative Flow Duration rows (expected 129, all benign);
- NaN and +inf counts per column;
- for each numeric column, the smallest and largest value, so we can list columns that never change ("constant columns").

It also builds the removal log. Each removed row gets its file name and its line number. Line 1 is the header line.

**Why.** We confirm the counts before anything is removed or sampled. Stage B relies on these counts to choose the sample fairly.

**Outputs** (in `results/stage_a/`, written by `src/stage_a_audit.py`): `stage_a_summary.txt`, `file_counts.csv`, `label_counts.csv`, `removed_rows_log.csv`, `column_summary.csv`, `constant_columns.csv` (the list approved for dropping on 2026-12-26), `duplicate_columns.csv`, `unnamed_index_check.csv`, `nonfinite_by_file_column.csv`, `simillarhttp_summary.csv`, `run_info.json`. The label check (`src/label_check.py`) writes `results/label_check/`.

**Checks.**
1. Rows per file equal the `rows_read` values in the Phase 1 output for all 36 files.
2. The removal log has 59 header rows and 129 negative-duration rows, matching the numbers already recorded.
3. Every label is either benign, DDoS, or excluded, as listed in `config.yaml`. If an unknown label appears, the run stops.

**Beginner note.** The files are read in chunks of 200,000 rows. Only one chunk is in memory at a time, so the laptop never loads a whole dataset.

### Stage B: Clean and sample (second full read; writes only the sample)

**What it does.** Reads the files again, in a fixed order (sorted file names, top to bottom). For each row:
- skip repeated header rows and negative-duration rows (decisions 16 and 17);
- map labels: BENIGN or Benign become 0; the 22 DDoS labels become 1; the excluded attack labels are not used in the binary task;
- replace +inf with NaN in the two flow-rate columns (decision 15). The row is kept;
- remove spaces from column names;
- drop identifier columns and the unnamed CICDDoS2019 index (approved, section 5, item E).
- drop the 28 constant columns listed by Stage A, after checking that each is still constant (approved, section 5, item F).
- CICIDS2017 only: check that both Fwd Header Length copies match on every row. Stop on any mismatch. Drop the second copy by position (approved, section 5, item G).
- keep SimillarHTTP in the cleaned data, out of the model inputs (decision 18).

Then it draws the sample. Each class has a known number of clean rows (from Stage A). The seed picks 10,000 random positions among the benign rows and 10,000 among the attack rows. The reader walks through the files again, in the fixed order, and keeps the rows whose position was picked. The same seed always gives the same rows. For CICDDoS2019 the draw uses both folders together (decision 5).

**Attack split across labels (approved, section 5, item A).** Each DDoS label gets an equal share of the 10,000. A label with fewer rows than its share gives all of its rows, and the rest is shared among the other labels. Example for CICIDS2018: the three DDoS labels have 686,012, 1,730 and 576,191 rows. The equal share is 3,333. The 1,730-row label gives all of its rows; the remaining 8,270 are split evenly, 4,135 each.

**Why.** Sampling gives a fair, balanced set that is small enough to run five models three times over, on a 16 GB laptop.

**Outputs.**
- `data/processed/<dataset>/sample_cleaned.csv` (20,000 rows per dataset; 60,000 in total)
- `results/<dataset>/sample_index.csv` (file name, line number, label, benign or attack)

**Checks.**
1. Exactly 10,000 benign and 10,000 attack rows per dataset.
2. No row chosen twice.
3. Label counts in the sample match the allocation.
4. Numeric conversion: the only non-numeric values allowed are the known ones (header copies and SimillarHTTP text). Any other text stops the run.
5. Duplicate rows are counted in the sample, per dataset and label, on model inputs (definition in section 5, item D). Nothing is removed.

**Review gate 1.** You review the Stage B report before Stage C starts.

**Beginner note.** "Random but reproducible" means the random number generator starts from the same fixed number (the seed) every time, so we get the same random choices on every run.

### Stage C: Split (once)

**What it does.** Splits each dataset's 20,000-row sample 70/30, stratified on the full label. Stratified on the full label means each part keeps the same share of Benign and of every DDoS label. With seed 42 there is one split per dataset: 14,000 training rows (7,000 per class) and 6,000 test rows (3,000 per class). Each attack label keeps about 30% of its sampled rows in the test set. The model target stays binary (Benign = 0, DDoS = 1). The attack label is used only for the split and for per-label reporting.

**Why.** Test rows are set aside here and are not used until Stage F. Everything after this point learns only from the training rows.

**Outputs.** `results/<dataset>/split_seed42.csv` (row id, label and set: train or test).

**Checks.** Counts are 7,000 and 3,000 per class. No row is in both sets. Each attack label's test count is about 30% of its sample count, and the printed counts are checked against that. The number of test rows whose model inputs match a training row is counted and reported (decision 19). Nothing is removed. The code for Stage D receives only the training row ids.

**Review gate 2.** You review the split report and decide on duplicates (section 5, item D). If you choose removal, it is applied to the sample, the split is run again, and only then does Stage D start.

### Stage D: Prepare, using training rows only (once)

Order of steps (decision 7, approved; see section 5, item I):

1. **Fill missing values.** Replace NaN in Flow Bytes/s and Flow Packets/s with the median of the training rows for that column. The median is computed from training rows only. Test rows get the same training median.
2. **Scale.** The standard scaler learns the mean and spread of each column from the training rows, then applies them to the test rows.
3. **PCA with 25 components.** PCA learns the main directions of the training rows and applies them to the test rows. The variance kept by the 25 components is recorded.
4. **SMOTE.** SMOTE creates synthetic attack rows, but only in the training set, and only until the classes are balanced. Our training set is already balanced (7,000 and 7,000), so SMOTE should add 0 rows. The log records that count.

**Why this order.** If the median, scaler or PCA saw the test rows, the test would be partly graded on rows the models had already seen the averages of. That is leakage, and it inflates the scores.

**Beginner note.** "Fit" means learning numbers from the data (a median, an average, a set of directions). "Apply" means using those learned numbers on other rows. We fit on training rows and apply to test rows. We never fit on test.

**Outputs.**
- `results/<dataset>/prep_seed42.json`: medians, means, scale values, PCA variance kept, SMOTE row count, library versions
- Transformed training and test matrices in `data/processed/<dataset>/`

**Checks.** The code shows which row ids each fit used, and the run stops if any test id appears. NaN counts are logged for train and test.

### Stage E: Train five models (once per dataset)

Models, with scikit-learn defaults (decision 11):
- **KNN:** k = 5 neighbours.
- **Logistic regression:** lbfgs solver.
- **Decision tree:** no depth limit.
- **Random forest:** 100 trees.
- **SVM:** RBF kernel, C = 1, no training cap (decision 10).

The random seed is set for the random forest and the decision tree. For PR-AUC, each model gives a score for every test row: a probability for KNN, logistic regression, decision tree and random forest; a decision score for the SVM.

**Outputs.** `results/<dataset>/models_seed42.csv`: fit time, prediction time, warnings, library versions.

**Checks.** Warnings are recorded, not hidden. A convergence warning from logistic regression, for example, appears in the log.

**Beginner note.** Library defaults are not the paper's settings, because the paper does not report its settings. Using defaults makes the run repeatable and easy to check.

### Stage F: Grade on the test set (once)

Metrics, computed on the 6,000 test rows of the split (per dataset):

- **Confusion matrix:** the four counts (true negatives, false positives, false negatives, true positives).
- **Attack recall:** of all real attacks in the test set, the share the model caught. This is the main safety measure for a DDoS detector.
- **Benign recall:** of all benign rows, the share that were correctly passed.
- **Attack precision:** of the rows the model flagged as attacks, the share that really were attacks.
- **F1 (attack):** a single number that balances precision and recall.
- **Macro F1:** the average of the attack F1 and the benign F1. Each class counts equally.
- **PR-AUC:** the area under the precision-recall curve. It shows how well the model ranks attacks above benign rows at every threshold. Decision 12 makes it a primary metric. In this sample the baseline is 0.5 (one half of the rows are attacks).
- **MCC:** one number that uses all four confusion-matrix counts. It is useful when classes are uneven.
- **Accuracy:** the share of all rows correct. It is reported as a secondary metric (decision 12).

**Outputs.** `results/<dataset>/metrics_seed42.csv` and the confusion matrices.

**Checks.** The test set is confirmed to contain 3,000 attack and 3,000 benign rows for each dataset.

### Stage G: Report

For each dataset, a table with our results on the single fixed split (seed 42), next to the paper's accuracy as printed. No spread across seeds is reported. The report says so, and gives the margin of error for recall, which depends on the number of test rows per label. We report accuracy too, so the comparison is like for like. The paper's test mix is unknown, so the comparison is indicative, not exact.

The report also lists: rows removed and why; sample counts; label allocation; fit times; library versions; and every warning.

**Output.** `results/reproduction_summary.md`.

---

## 4. Runtime, memory and safety

- **Two full reads** of the 36 files (Stages A and B). Each read is in chunks of 200,000 rows.
- **Checkpoints.** Each file's progress is saved, so a stopped run can resume. This is the same approach used in Phases 1 and 3.
- **Memory.** Only one chunk and the 20,000-row sample are in memory at a time.
- **Runtime.** Not measured yet. The first run will show the real time, and every stage prints its timing.
- **Model fits.** 1 split × 3 datasets × 5 models = 15 fits. The 20,000-row sample keeps this small.
- **Raw files.** Never changed, moved, or deleted. All outputs go to `data/processed/` and `results/`.

---

## 5. Your answers (approved 2026-12-23; updates 2026-12-26)

Each item was approved as recommended. The rules you set are at the end of this section.

**A. Attack split across labels.** Equal share per DDoS label. Small labels are taken whole, and the remaining places are shared among the other labels. WebDDoS keeps its share in the sample.

**B. SimillarHTTP.** Kept in the cleaned data. Left out of the model inputs for the reproduction, because it holds text. 99.99% of its values are "0".

**C. Seed.** The seed sets the train/test split and the model randomness. The sample is drawn once, with seed 42. Sampling variation is not measured, and the report will say so. Update 2026-12-26: seeds 43 and 44 are removed. One fixed split with seed 42 is used, and the report gives results on that split only.

**D. Duplicate rows.** Counted in the 20,000-row sample only. A full 89-million-row check was not done. Listed as a limitation. Update 2026-12-26: counted and reported in the sample and across each split; no removal until you review. Definition approved 2026-12-26. A row is a duplicate when its model inputs match another row exactly. Model inputs are the columns kept after the Stage B drops, excluding SimillarHTTP and the label. Values are compared after +inf becomes NaN and before the median fill; NaN equals NaN. Matching rows with different labels are reported as conflicts.

**E. Identifier columns.** Drop Flow ID, Source IP, Source Port, Destination IP, Destination Port and Timestamp. Drop the unnamed CICDDoS2019 index column only after Stage A confirms it is a row number. Update 2026-12-26: you approved dropping the index column as a non-feature column, although Stage A found it is not a row number.

**F. Constant columns.** Stage A lists them. Nothing is dropped until you approve the list. Update 2026-12-26: approved. Drop the 28 columns listed (8 CICIDS2017, 8 CICIDS2018, 12 CICDDoS2019).

**G. Duplicate column in CICIDS2017.** The "Fwd Header Length" column appears twice. Stage A compares the two copies on every row and reports the result. One copy is kept only if both columns match on every row. Update 2026-12-26: approved. Keep the first copy and drop the second by position, after a full-row check in cleaning that stops on any mismatch.

**H. UDP-lag and UDPLag.** Separate labels until observation O5 is resolved.

**I. Order of steps (decision 7).** Split first. Scaler, PCA and SMOTE are fitted on training data only. The paper's text puts the split before feature selection, while its Fig. 1 shows the reverse. We follow the text.

**J. Decision 4.** The 70/30 ratio matches the paper. Stratification and seed 42 are our choices. Update 2026-12-26: full-label stratification approved, with the binary target kept (Benign = 0, DDoS = 1); one fixed split.

**K. Class mix.** The full dataset keeps its natural mix. The balanced 10,000 + 10,000 sample is used only for the reproduction. Improvement runs use the natural mix.

**L. Folder layout.** Stage A checks that `data\raw` holds the expected folders and files (`cicids2017` with 8 files, `cicids2018` with 10, `cicddos2019\01-12` with 11 and `cicddos2019\03-11` with 7).

### Standing rules (from your approval)

1. Keep all original raw CSV files untouched.
2. Do not save the full cleaned dataset (89 million rows). Save only the reproduction samples: 20,000 rows per dataset, 60,000 in total (confirmed 2026-12-26).
3. Make cleaning and sampling reproducible and documented.
4. Do not start Stage B or any later stage until you have run Stage A and reviewed its complete output.
5. Stage A has been run on your PC and reviewed (PASS). Stage B waits for your approval of the updated plan.
6. Do not start Stage B until you approve the updated documents (2026-12-26).

---

## 6. Later (not in this plan)

These belong to the improvement stage, after the reproduction is done and approved:

- A test set with the natural class mix (about 5% attacks in CICIDS2017, about 99.8% in CICDDoS2019).
- A cross-dataset test: train on CICIDS2017, test on CICDDoS2019, using the features they share.
- A sensitivity run for CICIDS2018 with Wednesday-21-02 and Friday-16-02 excluded.
- The feature selection study (Stage 8 in `workflow.md`).

The combined model idea is parked. It is not planned.

---

## 7. Glossary

- **Flow:** one network conversation, described by one row of numbers.
- **Feature:** one column of numbers that describes a flow (for example, Flow Duration).
- **Label:** the answer for each row (benign or attack).
- **Train/test split:** separates the rows used for learning from the rows used for grading.
- **Stratified:** the split keeps the same class ratio in both parts.
- **Median:** the middle value when the numbers are sorted.
- **Scaler:** rescales each feature to a similar range, using training numbers only.
- **PCA:** combines many features into a smaller set of new features that keep most of the variation.
- **SMOTE:** creates synthetic minority-class rows, in the training set only.
- **Seed:** a fixed starting number for random choices, so results can be repeated.
- **Confusion matrix:** a 2×2 table of correct and wrong predictions.
- **Attack recall:** share of real attacks that were caught.
- **Precision:** share of predicted attacks that were real.
- **F1:** the balance of precision and recall in one number.
- **Macro F1:** the average F1 over both classes.
- **PR-AUC:** how well the model ranks attacks above benign rows, across all thresholds.
- **MCC:** one balanced score from all four confusion-matrix counts.
