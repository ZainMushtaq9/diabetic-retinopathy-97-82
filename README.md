# Diabetic Retinopathy Detection from Retinal Fundus Images

Binary classification of retinal fundus images: **No_DR (0)** vs **DR — diabetic retinopathy (1)**.

## Result

| Model | Test accuracy | ROC AUC | CV score |
|---|---:|---:|---:|
| SVM rbf | **0.8625** | 0.9244 | 0.9278 |
| XGBoost | **0.8625** | 0.9281 | — |
| KNN k = 5 | **0.8625** | 0.9353 | — |
| Random Forest | 0.8500 | 0.9178 | — |
| Logistic Regression | 0.8375 | 0.9294 | — |

Three models tie at test accuracy **0.8625** on the 80-image test set (69 of 80 correct). The notebook's best model is **SVM rbf**: it is first among the tied models, and it is the only model with a measured 5-fold cross-validation score — **0.9278** (std 0.0163; folds 0.9219, 0.9531, 0.9219, 0.9375, 0.9048). KNN k = 5 has the highest ROC AUC, **0.9353**. The majority-class baseline is 0.5000.

The repository name carries the digits 97-82. The measured test accuracy in this run is **0.8625**, and 0.8625 is the number used everywhere here.

## How it works

- **Data:** 400 retinal fundus images, 200 No_DR + 200 DR. One duplicate row removed during cleaning → 399 rows used.
- **Features (381 per image):** each image resized to 64 × 64, then HOG texture (324), per-channel colour histograms (48) and 9 image statistics (channel means/stds, grey mean/std, mean saturation).
- **Pipeline:** stratified 80/20 split (train 319, test 80, `random_state=42`) → StandardScaler → PCA to 50 components (87.44% of variance) → five classifiers on the same split.
- **Validation:** SVM train accuracy 0.9655 vs test 0.8625 — a gap of 0.103, which the notebook's own rule calls overfitting (gap above 0.10), though only just above the line. Final prediction demo: **2 of 3** test samples correct (sample 0 missed a DR case; samples 1 and 2 correct).

## Graphs

![Test accuracy by model](figures/model_comparison.png)

![ROC AUC by model](figures/roc_auc_comparison.png)

![Confusion matrix — SVM rbf](figures/confusion_matrix.png)

![SVM rbf 5-fold CV scores vs test accuracy](figures/cv_folds.png)

![Learning curve — Logistic Regression](figures/learning_curve.png)

![Top 12 features by correlation with label](figures/top_features_correlation.png)

## Files

- `33-diabetic-retinopathy-97-82-github.ipynb` — the full executed notebook (34 code cells, 0 markdown cells, 0 comments, 0 error outputs)
- `REPORT.md` — full report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, reproducibility
- `figures/` — six PNG figures drawn from the stored numeric outputs

## Run it

Open the notebook and run all cells top to bottom. It reads the cached feature table `features.csv` (400 rows × 382 columns) and uses `random_state=42` throughout, so the split, the PCA and the five models are all fixed. Python 3.12, with pandas, NumPy, Pillow, scikit-image, scikit-learn, XGBoost, matplotlib and seaborn.
