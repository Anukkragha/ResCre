# Comparison with the paper's reported figures

Status: draft for your review (2026-12-29). Not a Stage G output.

Source of our numbers: the Stage F run summary on the real samples (exit code 0, all checks PASS). The values are shown to four decimal places. They will be checked against `results\<dataset>\metrics_seed42.csv` when those files are received. Any change will be recorded here.

Source of the paper's numbers: Abiramasundari & Ramaswamy, *Scientific Reports* (2025) 15:13098, Tables 1 to 3 (article pages 8 to 10). Values were read from the PDF text layer. The paper prints each value to two decimal places.

## 1. What is compared

- **Like-for-like metric: accuracy.** The Stage G plan compares our accuracy with the paper's accuracy as printed. Differences are in percentage points (pp). The paper's values are rounded to 0.01, so differences below about 0.5 pp are within its rounding.
- **Secondary: attack precision, attack recall and attack F1.** The paper does not say which class its precision and recall refer to. We assume the DDoS (attack) class. Treat these as indicative only.
- **Not compared.** PR-AUC, macro F1 and MCC, because the paper does not report them.
- **The paper's text and tables disagree.** The Results text quotes higher accuracies than the printed tables. This comparison uses the printed tables. See section 5.

## 2. Accuracy: our results against the paper's printed values

| Dataset | Model | Ours (accuracy) | Paper (printed) | Difference (pp) |
|---|---|---|---|---|
| CICIDS2017 | KNN | 0.9975 | 0.98 | +1.75 |
| CICIDS2017 | LR | 0.9863 | 0.75 | +23.63 |
| CICIDS2017 | DT | 0.9978 | 0.98 | +1.78 |
| CICIDS2017 | RF | 0.9988 | 0.98 | +1.88 |
| CICIDS2017 | SVM | 0.9800 | 0.90 | +8.00 |
| CICIDS2018 | KNN | 0.9988 | 0.97 | +2.88 |
| CICIDS2018 | LR (O12 warning) | 0.9587 | 0.97 | -1.13 |
| CICIDS2018 | DT | 0.9990 | 0.96 | +3.90 |
| CICIDS2018 | RF | 0.9995 | 0.96 | +3.95 |
| CICIDS2018 | SVM | 0.9842 | 0.97 | +1.42 |
| CICDDoS2019 | KNN | 0.9913 | 0.98 | +1.13 |
| CICDDoS2019 | LR | 0.9770 | 0.86 | +11.70 |
| CICDDoS2019 | DT | 0.9935 | 0.98 | +1.35 |
| CICDDoS2019 | RF | 0.9952 | 0.98 | +1.52 |
| CICDDoS2019 | SVM | 0.9817 | 0.96 | +2.17 |

**Summary.** Our accuracy is higher than the paper's printed value for 14 of the 15 model and dataset pairs. It is lower for one pair: logistic regression on CICIDS2018 (-1.13 pp, the model with the O12 convergence warning). The largest gaps are logistic regression on CICIDS2017 (+23.63 pp), logistic regression on CICDDoS2019 (+11.70 pp) and SVM on CICIDS2017 (+8.00 pp). For the other models the gap is between about +1 and +4 pp.

**What this does and does not show.** It does not show that our method is better than the paper's. The two setups differ in several ways (section 4), and the paper does not give enough detail to rebuild its setup. The comparison is indicative, as the Stage G plan says.

## 3. Precision, recall and F1 (secondary; attack class assumed)

Ours shown as precision / recall / F1 for the attack class. Paper as printed. Differences in pp (ours minus paper).

| Dataset | Model | Ours (P / R / F1) | Paper (P / R / F1) | Difference (P / R / F1, pp) |
|---|---|---|---|---|
| CICIDS2017 | KNN | 0.9973 / 0.9977 / 0.9975 | 0.98 / 0.99 / 0.98 | +1.73 / +0.77 / +1.75 |
| CICIDS2017 | LR | 0.9743 / 0.9990 / 0.9865 | 0.82 / 0.63 / 0.71 | +15.43 / +36.90 / +27.65 |
| CICIDS2017 | DT | 0.9980 / 0.9977 / 0.9978 | 0.98 / 0.98 / 0.98 | +1.80 / +1.77 / +1.78 |
| CICIDS2017 | RF | 0.9993 / 0.9983 / 0.9988 | 0.98 / 0.99 / 0.98 | +1.93 / +0.83 / +1.88 |
| CICIDS2017 | SVM | 0.9621 / 0.9993 / 0.9804 | 0.87 / 0.94 / 0.94 | +9.21 / +5.93 / +4.04 |
| CICIDS2018 | KNN | 0.9983 / 0.9993 / 0.9988 | 0.99 / 0.96 / 0.97 | +0.83 / +3.93 / +2.88 |
| CICIDS2018 | LR (O12) | 0.9281 / 0.9943 / 0.9601 | 0.99 / 0.95 / 0.97 | -6.19 / +4.43 / -0.99 |
| CICIDS2018 | DT | 0.9993 / 0.9987 / 0.9990 | 0.95 / 0.96 / 0.96 | +4.93 / +3.87 / +3.90 |
| CICIDS2018 | RF | 1.0000 / 0.9990 / 0.9995 | 0.95 / 0.96 / 0.96 | +5.00 / +3.90 / +3.95 |
| CICIDS2018 | SVM | 0.9869 / 0.9813 / 0.9841 | 0.99 / 0.95 / 0.97 | -0.31 / +3.13 / +1.41 |
| CICDDoS2019 | KNN | 0.9900 / 0.9927 / 0.9913 | 0.98 / 0.98 / 0.98 | +1.00 / +1.27 / +1.13 |
| CICDDoS2019 | LR | 0.9887 / 0.9650 / 0.9767 | 0.84 / 0.90 / 0.87 | +14.87 / +6.50 / +10.67 |
| CICDDoS2019 | DT | 0.9924 / 0.9947 / 0.9935 | 0.98 / 0.98 / 0.98 | +1.24 / +1.47 / +1.35 |
| CICDDoS2019 | RF | 0.9960 / 0.9943 / 0.9952 | 0.98 / 0.98 / 0.98 | +1.60 / +1.43 / +1.52 |
| CICDDoS2019 | SVM | 0.9962 / 0.9670 / 0.9814 | 0.95 / 0.97 / 0.96 | +4.62 / -0.30 / +2.14 |

The paper's printed F1 for CICIDS2017 SVM (0.94) does not agree with its printed precision (0.87) and recall (0.94). Those two imply an F1 of about 0.90. The other printed F1 values agree with their precision and recall within rounding.

## 4. Why the numbers may differ (listed, not tested)

The paper gives too little detail to test most of these. Each item is a difference we know about, not a confirmed cause.

1. **Test-set class mix.** Our test sets are balanced: 3,000 DDoS and 3,000 benign rows per dataset. The paper does not state its test mix. Accuracy depends on the mix, so this alone can move the numbers.
2. **Sample.** Our reproduction uses 20,000 rows per dataset (10,000 DDoS and 10,000 benign, with the DDoS rows shared equally across labels). The paper does not say how many rows it used.
3. **Class imbalance.** The paper says it addressed class imbalance but not how. We use the sample balance above. SMOTE added 0 rows in all three datasets, because each training set already has 7,000 rows per class (observation O14). So the balancing step had no effect in our run.
4. **PCA.** The paper says PCA was applied "on test dataset", and does not give the number of components. We fit PCA on training rows only, with 25 components (decision 8, provisional). Fitting on the test rows would be leakage, so this difference matters.
5. **Feature count.** The paper says 79 features were reduced to 61. Our model inputs are 68 (CICIDS2017), 69 (CICIDS2018) and 67 (CICDDoS2019), after our drop rules (decisions 3, 20 and 21).
6. **Model settings.** The paper does not report its settings. We use scikit-learn defaults (decision 11). The paper's logistic regression accuracies (0.75 on CICIDS2017, 0.86 on CICDDoS2019) are far below ours. We do not know why. Our logistic regression on CICIDS2018 hit the 100-iteration limit (O12).
7. **Duplicate rows.** We keep duplicates (decision 19, option 1). 34% of CICDDoS2019 test rows match a training row (O10). The paper does not say how it handled duplicates, so its scores on such rows cannot be compared.
8. **Split.** We use a 70/30 split, stratified on the full label, with seed 42. The paper gives 70/30 but not the seed or whether it stratified.
9. **Rounding.** The paper prints two decimals. We report four.

## 5. The paper's text and tables disagree

The Results text quotes accuracies that do not match the printed tables at the tables' two-decimal precision. Examples:

| Dataset | Model | Paper text | Paper table (accuracy) | Ours (accuracy) |
|---|---|---|---|---|
| CICIDS2017 | RF | 98.9% | 0.98 | 0.9988 |
| CICIDS2017 | KNN | 98.7% | 0.98 | 0.9975 |
| CICIDS2017 | DT | 98.4% | 0.98 | 0.9978 |
| CICIDS2018 | SVM | 98.7% | 0.97 | 0.9842 |
| CICIDS2018 | KNN | 98.6% | 0.97 | 0.9988 |
| CICDDoS2019 | RF | 98.7% | 0.98 | 0.9952 |
| CICDDoS2019 | KNN | 98.7% | 0.98 | 0.9913 |
| CICDDoS2019 | DT | 98.1% | 0.98 | 0.9935 |

Under standard rounding, six of the eight text figures do not match their table values. The CICIDS2018 text figures (98.6% and 98.7%) are about 1.6 to 1.7 pp above the printed 0.97. This comparison uses the printed tables, as the Stage G plan asks. The text figures are shown for transparency. Recorded as observation O13.

## 6. What we cannot conclude

- We cannot say whether our results are better or worse than the paper's on a like-for-like basis. The test mix, sample, PCA step, settings and duplicate handling all differ, and the paper does not give enough detail to match them.
- We cannot reproduce the paper's exact numbers from the information it gives.
- Our scores are high for every model, and 34% of CICDDoS2019 test rows match a training row (O10). The matched/unmatched breakdown for CICDDoS2019 is a separate, approved step, and its result should be read alongside this comparison.

## 7. Observations recorded from this comparison

- **O13.** The paper's text and tables disagree (section 5).
- **O14.** SMOTE added no rows in any dataset, so the class-balance step had no effect in this reproduction (section 4, item 3).
- **O15.** Warning text is cut at 300 characters in the saved files (see `docs/decisions.md`).
