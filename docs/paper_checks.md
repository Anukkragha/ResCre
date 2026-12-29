# Paper checks

Paper: Abiramasundari, S. & Ramaswamy, V. (2025). DDoS attack detection using supervised machine learning algorithms. Scientific Reports 15:13098.
Page numbers are PDF pages.

1. **SVM F1 on CICIDS2017 does not match the paper's own numbers.** Table 1 (p.8) gives SVM precision 0.87 and recall 0.94, but F1 0.94. The harmonic mean of those two is about 0.90. The SVM confusion matrix (Fig. 2e, p.7) gives about 0.91 for the attack class.

2. **CICIDS2018 results disagree within the paper.** The abstract (p.1) and Results (p.6) give SVM 98.7% and KNN 98.6%. Table 2 (p.9) and Fig. 5 (p.10) give 0.97 for SVM and KNN. Fig. 7b (p.12) gives 0.98.

3. **CICDDoS2019 accuracies are rounded differently.** The text gives RF and KNN 98.7% (p.6). Table 3 (p.10) gives 0.98. Most gaps between the tables and the text come from rounding down (for example, the CICIDS2017 RF precision of 0.985 is shown as 0.98), so this one is minor. Item 2 is not.

4. **PCA was fitted on the test data.** Results (p.6) say PCA was applied "on test dataset". Fit it on training data only.

5. **Feature count.** Results (p.6) say each dataset has 79 features. The CICDDoS2019 files have 88 columns, including identifiers and the label. State exactly which columns were kept.

6. **Hyperparameters are not reported.** No value is given for KNN's k, the SVM kernel and C, the number of RF trees, or the LR solver. Record yours.

7. **Accuracy hides missed attacks.** On CICIDS2017, logistic regression has accuracy 0.75 (Table 1) but attack recall 0.63. It misses about 37% of attacks. Lead with macro F1 and attack-class recall.
