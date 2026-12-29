# src

Shared code. Every notebook imports these modules, so each dataset goes through the same steps. No code is written yet.

| Module | Job | Fitted on |
|---|---|---|
| load.py | Read CSVs, strip spaces from column names, catch repeated header lines | nothing |
| clean.py | Replace inf with NaN, drop NaN and duplicate rows, drop identifier and constant columns | constant columns decided on train |
| sample.py | Per-class caps with a fixed seed | nothing |
| split.py | Stratified 70/30; CICDDoS2019 day-based split. Saves row indices | nothing |
| transform.py | StandardScaler, PCA, SMOTE | training data only |
| models.py | The five classifiers with fixed hyperparameters | training data only |
| evaluate.py | Macro F1, attack-class precision and recall, PR-AUC, MCC, confusion matrix | test data only |
| hybrid.py | The proposed hybrid model (not started) | training data only |

Rule: nothing in `transform.py` or `hybrid.py` may see test rows.
