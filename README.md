# Diabetic Retinopathy Detection — Small Verified Run
An ML notebook, with a full 30-cell EDA,
model training and validation.
The baseline is a DenseNet121 transfer-learning model on the full 3,664-image dataset, which needs a GPU. This run uses the documented small verified run instead: handcrafted features (HOG + colour histograms) + PCA + Logistic Regression / SVM on a stratified subsample of 400 images (200 No_DR, 200 DR). Everything reported here is measured on that subsample.
- **Dataset:** Diabetic Retinopathy 224x224 Gaussian Filtered — 3,664 images in 5 grades; subsample here is 200 No_DR + 200 DR (DR pools Mild, Moderate, Severe, Proliferate_DR)
- **Notebook:** `diabetic-retinopathy-97-82.ipynb` (42 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=80, seed 42)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **SVM (rbf)** | **0.8750** | 0.8750 | 0.8750 | 0.8750 | 0.9306 |
| Logistic Regression | 0.8250 | 0.8258 | 0.8250 | 0.8249 | 0.9231 |
Per class (SVM): No_DR: precision 0.875, recall 0.875, F1 0.875; DR: 0.875 / 0.875 / 0.875. Confusion matrix (test, n=80): [[35, 5], [5, 35]].
5-fold CV on the training set: SVM mean **0.9313**, std 0.0159; Logistic Regression mean **0.8969**, std 0.0159. Majority-class dummy baseline: 0.5000. Strongest features by correlation with the label: hog_81 (0.756), hog_0 (0.745), hog_315 (0.741).
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Sample images](outputs/figures/eda08_sample_images.png)
![PCA scatter](outputs/figures/eda21_pca_scatter.png)
![Confusion matrix](outputs/figures/confusion_matrix_svm_rbf.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `diabetic-retinopathy-97-82.ipynb` — clean notebook: 42 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), HOG + colour-histogram features, PCA, Logistic Regression and SVM, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/No_DR/` — 200 No_DR images (subsample)
- `data/DR/` — 200 DR images (subsample)
- `outputs/figures/` — 24 PNG charts
- `outputs/tables/` — 25 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 33-diabetic-retinopathy-97-82
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
diabetic-retinopathy-97-82.ipynb \
--output diabetic-retinopathy-97-82.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in about 8 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
