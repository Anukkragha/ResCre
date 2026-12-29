# Stage G plan: report (for review, not approved, not started)

Status: proposed 2026-12-29. No Stage G code has been written and nothing has been run. Stage G starts only after you approve this plan.

Planned output: `results/reproduction_summary.md`, as set in `docs/preprocessing_plan.md` (Stage G).

## 1. Objectives

1. Give one report of the reproduction on the single fixed split (seed 42): our results for each dataset and model, next to the paper's printed accuracy.
2. Report the primary metrics (PR-AUC, macro F1, attack recall; decision 12) and the secondary metrics (accuracy, attack precision, benign recall, MCC).
3. Give a margin of error for attack recall, so the reader can see how much the numbers could move on a different test sample. The margin depends on the number of test rows per label, as the plan says.
4. List everything that affects how the numbers should be read: removed rows and why, sample counts, label allocation, duplicate and test-train match rates, fit times, library versions, every warning, and the open observations.
5. State clearly what is and is not comparable with the paper (see `docs/paper_comparison.md`).

Non-objectives: no new model fits, no new predictions, no new cut-offs, no new train/test split, no model selection, no feature selection, no SMOTE or PCA changes, no deduplication. Anything that needs these needs its own approval.

## 2. Inputs (saved outputs only)

- `config.yaml` (SHA-256 must match the approved file).
- Stage A: constant-column list, audit summary.
- Stage B: `results\stage_b\stage_b_summary.txt`, `allocation.csv`, `removed_rows_log.csv`, `sample_duplicates.csv`, `sample_conflicts.csv`.
- Stage C: `results\<dataset>\split_seed42.csv`, `results\stage_c\stage_c_summary.txt`, `duplicate_matches.csv`.
- Stage D: `results\stage_d\stage_d_summary.txt`, `results\<dataset>\prep_seed42.json`.
- Stage E: `results\<dataset>\models_seed42.csv` (fit times, warnings, versions), `run_info.json`.
- Stage F: `results\<dataset>\metrics_seed42.csv`, `per_label_recall_seed42.csv`, `results\stage_f\` (report, validation, run_info, rebuild info).
- Stage F extra: `results\cicddos2019\match_analysis_seed42.csv`, `results\stage_f_match\`.
- Paper comparison: `docs/paper_comparison.md`.

## 3. Workflow

1. **Collect and fingerprint inputs.** Check each file exists and record its SHA-256. Stop if any file is missing or if the config SHA-256 differs from the approved value.
2. **Main results table.** For each dataset and model: accuracy (four decimals), with the paper's printed accuracy and the difference in percentage points. Values are read from `metrics_seed42.csv`.
3. **Primary and secondary metrics table.** PR-AUC, macro F1 and attack recall first; attack precision, benign recall, MCC and accuracy after. Values are read from `metrics_seed42.csv`.
4. **Margin of error for attack recall.** A 95% Wilson score interval, using the 3,000 DDoS test rows of each dataset. Shown for each model. (Method to be approved; see section 6.)
5. **Per-label recall.** From `per_label_recall_seed42.csv`: test rows per DDoS label, detected rows, recall, and the same interval for each label. Labels with few test rows get wide intervals, and the report says so.
6. **Data and sample facts.** Rows removed and why (Stage B: repeated header rows, negative durations, excluded rows), sample counts, label allocation, Stage C split counts, duplicate and test-train match rates (O10), Stage D fill counts and PCA variance kept. Copied from the saved summaries, not retyped.
7. **Runtime and versions.** Fit and predict times and library versions from the run files. The report states that these are the laptop versions.
8. **Warnings.** Every Stage E warning and its carry in Stage F, with the 300-character cut stated (O15). Count of warnings must match the saved tables.
9. **Paper comparison section.** Summary of `docs/paper_comparison.md`: the accuracy table, the direction of the differences, and the listed reasons they may differ. The full tables are not repeated.
10. **Open observations.** O1 to O15 with their status, copied from `docs/decisions.md`.
11. **Limitations (fixed text).** Single split (seed 42), no spread across seeds, balanced test sets, the paper's test mix unknown, duplicates kept, SMOTE with no effect, LR convergence (O12), paper text and tables disagree (O13), 20,000-row sample rather than the full data.
12. **Write and repeat.** Write `results/reproduction_summary.md`, then run again and check the two files are identical.

## 4. Validation checks (planned)

**Numbers and traceability**
- Every number in the report comes from a saved file, except the paper's printed values. Those are checked by parsing the table lines from the PDF text and comparing them with the typed values. Any mismatch stops the run.
- The main table equals `metrics_seed42.csv` to four decimals, for all 15 model and dataset pairs.
- Counts per model: TN + FP + FN + TP = 6,000; DDoS = 3,000; benign = 3,000.
- Accuracy, precision and recall recomputed from the counts equal the saved values.
- The match analysis "all" rows equal the Stage F metrics (already checked in that step).

**Margin of error**
- Each interval contains its point estimate.
- Each interval is recomputed with an independent calculation (for example statsmodels, if installed) and agrees to 1e-9. If the library is not installed, the report says so and the check is skipped, rather than silently passing.

**Warnings and versions**
- The warning count in the report equals the sum of warnings in the Stage E table and in Stage F's carry checks.
- Every model with a warning appears in the warnings section.
- Library versions in the report match each stage's run file. A version change between stages stops the run.
- The config SHA-256 is the same in every stage's run file.

**Scope and wording**
- The report says "single split, seed 42, no spread across seeds" and gives the margin-of-error method.
- The report says the paper's test mix is unknown and the comparison is indicative.
- The report names the 300-character cut on warning text (O15).

**Non-changes**
- No file in `data\raw`, `data\processed` or `results\` is changed by Stage G. Their SHA-256 values are recorded before and after the run, and they must match.

**Repeatability and synthetic test**
- Two runs give identical output.
- The report is first run on the synthetic copy (same test-mode approach as the earlier stages). A real run needs approval after the synthetic tests pass.

## 5. Stage G status and results

- Not started. Results: none yet.
- Stage G real run will be done on the laptop, after your approval.

## 6. Decisions needed from you before Stage G starts

1. **Margin-of-error method.** Wilson 95% interval (proposed). Alternative: normal approximation (simpler but less accurate near 1.0, where our recalls sit).
2. **Secondary comparison with the paper.** Include the precision, recall and F1 comparison (secondary, attack class assumed), or accuracy only? The report can show both, with the assumption stated.
3. **Matched/unmatched breakdown for CICIDS2017 and CICIDS2018.** Not approved. Only CICDDoS2019 was approved. Do you want the same breakdown for the other two datasets (their matched counts are 98 and 258)?
4. **Output format.** Markdown, `results/reproduction_summary.md`, as set in the plan. Confirm, or ask for another format.
5. **Approval.** Approve this plan as written, or with changes.
