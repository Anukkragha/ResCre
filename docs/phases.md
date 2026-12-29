# Phases

Status as of 2026-12-26. Tick a box when its output file exists, not when the code runs.

The three datasets are on your laptop (D:\ResCre) or Google Drive, not in this workspace. Notebooks run in Colab or locally. CICDDoS2019 is too large for Colab RAM in full, so it runs on sampled row indices.

## Phase 0: freeze the plan

Goal: no open choices before any full run.

- [ ] Fill in `decisions.md` items 1 to 7: label scope, other attack types, identifier columns, main split, CICDDoS2019 split (decision 5), sampling caps, order of transforms.
- [ ] Record the file count and total size of each dataset in the log in `decisions.md`.
- [ ] Choose the runtime for each notebook (Colab with Drive mounted, or local). Note it in `notebooks/README.md`.

Done when: items 1 to 7 in `decisions.md` have a choice, not a TODO.

## Phase 1: inspect all three datasets

Goal: know the data before changing it.

- [ ] CICIDS2017: inspect every day file (rows, columns, label counts, NaN and inf counts, duplicates, repeated headers).
- [ ] CSE-CIC-IDS2018: same checks, plus repeated header lines and column or label names that differ from 2017.
- [ ] CICDDoS2019: extend Part 1 with label counts per attack type, for 01-12 and 03-11 separately.
- [ ] Save `results/<dataset>/inspection.csv` for each dataset.
- [ ] Write the naming differences between years in the log in `decisions.md`.

Done when: all three inspection files exist and the naming differences are recorded.

## Phase 2: clean and sample

Goal: one cleaning function for all three datasets.

- [ ] Stage B cleaning and sampling script (`preprocessing_plan.md`, Stage B), one function for all three datasets. Not started; it waits for your approval of the updated plan.
- [ ] Log the rows removed at each step, for each dataset.
- [ ] Set the sampling caps (`decisions.md` item 6). Save only the 20,000-row sample per dataset (60,000 in total) and its indices (`data/processed/<dataset>/sample_cleaned.csv` and `results/<dataset>/sample_index.csv`).

Output: the 20,000-row sample per dataset and a row-count log per dataset. The full cleaned data is not saved (standing rule).

Done when: each dataset passes through the same functions. Any special handling (repeated headers, column names) is logged.

## Phase 3: split and fit-on-train pipeline

Goal: the leakage-safe pipeline runs end to end once.

- [ ] Stratified 70/30 split on the full label, seed 42. Save the indices.
- [ ] CICDDoS2019: combine 01-12 and 03-11, then a stratified 70/30 split on the full label, seed 42 (decision 5). Save the indices.
- [ ] Scaler, PCA and SMOTE fitted on training data only.
- [ ] Leakage check: the scaler mean equals the training mean, and no test row appears in any fitted object. Save the check output.

Done when: the leakage check passes on one dataset.

## Phase 4: CICIDS2017 rerun under the frozen pipeline

- [ ] Finish the CICIDS2017 correctness audit, pending since 2026-12-06. Check that the split happens before any fit.
- [ ] Rerun the five models on the same fixed split (seed 42). No repeat seeds (decision 13, changed 2026-12-26).
- [ ] Save metrics, confusion matrices and PR curves.
- [ ] Compare the results with the paper's CICIDS2017 numbers (`paper_checks.md` item 1).

Output: `results/cicids2017/`. Done when: the metrics table reports the results on the fixed split.

## Phase 5: CICIDS2018 and CICDDoS2019 baselines

- [ ] CICIDS2018: the same five models and metrics as Phase 4.
- [ ] CICDDoS2019: stratified 70/30 split on the full label, on the combined folders (decision 5), five models, same metrics.
- [ ] CICDDoS2019: recall per attack type.

Output: `results/cicids2018/` and `results/cicddos2019/`.

## Phase 6: feature-selection study

- [ ] Run MI, RFE, RF importance, the feature-count sweep, XGBoost and Extra Trees on each dataset, with the same pipeline.
- [ ] Pick one selection method for the hybrid model. Write the reason in `decisions.md`.

Output: `results/<dataset>/feature_selection.csv`.

## Phase 7: hybrid model

- [ ] Write the design in `decisions.md` before coding: the selection method, the classifiers combined, and how they combine.
- [ ] Implement `src/hybrid.py`.
- [ ] Evaluate on the same split and metrics as the baselines.

Output: `results/<dataset>/hybrid.csv`.

## Phase 8: comparison and Review 1

- [ ] Build the comparison table in `results/comparison/`.
- [ ] Export the figures used on slides to `figures/`.
- [ ] Write the slide outline in `report/slides/`: problem, datasets, pipeline, results per dataset, comparison with the paper, limitations.
- [ ] Prepare answers to: why PCA comes before SMOTE, why IPs and ports are dropped, why the combined CICDDoS2019 split does not test transfer between folders, why accuracy is not the headline metric, and why there is one split with no spread across seeds.
- [ ] Add a slide on the paper's issues, taken from `paper_checks.md`.

Done when: every number on the slides traces to a file in `results/`.

## Phase 9: report after review

- [ ] Apply the faculty feedback.
- [ ] Write the report using only the files in `results/`.
