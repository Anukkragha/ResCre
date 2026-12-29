# src

Shared code. Every notebook imports these modules, so each dataset goes through the same steps.

> **Outdated entries (flagged 2026-12-26).** The "day-based split" for CICDDoS2019 is withdrawn and must not be used as the methodology. CICDDoS2019 now uses one combined, stratified 70/30 split on the full label, seed 42 (decision 5 in `docs/decisions.md`). The `clean.py` and `split.py` rows below are corrected to match decisions 15, 19, 21 and 5. The table lists planned modules. Only `profile_full.py`, `stage_a_audit.py`, `label_check.py`, `stage_b_clean_sample.py` and the check scripts are written so far. `stage_b_clean_sample.py` covers Stage B (cleaning and sampling). It ran on the real files on 2026-12-29 with PASS. `stage_c_split.py` covers Stage C (the 70/30 split). It ran on the real samples on 2026-12-29 with PASS. `stage_d_prepare.py` covers Stage D (median fill, scaler, PCA and SMOTE, fitted on training rows only). It ran on the real samples on 2026-12-29 with PASS. `stage_e_models.py` covers Stage E (five models trained on training rows; test scores saved, no metrics). It is tested on synthetic data and has not yet been run on the real samples.

| Module | Job | Fitted on |
|---|---|---|
| load.py | Read CSVs, strip spaces from column names, catch repeated header lines | nothing |
| clean.py | Replace +inf with NaN and keep the row (decision 15); drop repeated header and negative-duration rows (decisions 16, 17); drop identifier and constant columns (decisions 3, 21); drop the second Fwd Header Length copy after a full-row check (decision 20); count duplicates, remove none until reviewed (decision 19) | nothing (constant columns come from Stage A's full-data list) |
| sample.py | Per-class caps with a fixed seed: 10,000 attack and 10,000 benign per dataset (decision 6) | nothing |
| split.py | Stratified 70/30 on the full label (Benign plus each DDoS label), seed 42. CICDDoS2019 folders are combined first; no day-based split (decision 5). Saves row indices | nothing |
| transform.py | Training median fill, StandardScaler, PCA (25 components), SMOTE | training data only |
| models.py | The five classifiers with fixed hyperparameters | training data only |
| evaluate.py | Macro F1, attack-class precision and recall, PR-AUC, MCC, confusion matrix | test data only |
| hybrid.py | The proposed hybrid model (not started) | training data only |

Rule: nothing in `transform.py` or `hybrid.py` may see test rows.
