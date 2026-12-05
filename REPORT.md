# Diabetic Retinopathy Detection from Retinal Fundus Images — REPORT

## 1. Title

**Diabetic Retinopathy Detection from Retinal Fundus Images with Handcrafted HOG, Colour-Histogram and Image-Statistics Features**

Notebook: `33-diabetic-retinopathy-97-82-github.ipynb` (34 code cells, 0 markdown cells, 0 comments, 0 error outputs)

A note on the name: the repository name carries the digits 97-82. The measured test accuracy in this run is **0.8625**, and 0.8625 is the number used everywhere in this report. No other accuracy figure is used as a headline.

## 2. Abstract

This notebook classifies retinal fundus images into two classes: **No_DR (label 0)** and **DR — diabetic retinopathy (label 1)**. It uses 400 images, 200 per class. Each image is resized to 64 × 64 and turned into 381 handcrafted features: 324 HOG (Histogram of Oriented Gradients) features, 48 colour-histogram values (16 bins × 3 channels), and 9 image statistics (per-channel mean and standard deviation, grey mean and standard deviation, mean saturation). The features are standardised, reduced with PCA to 50 components (87.44% of variance kept), and fed to five classifiers on the same stratified 80/20 split (train n = 319, test n = 80).

Three models tie at the top with test accuracy **0.8625**: SVM (rbf kernel), XGBoost and KNN (k = 5). The notebook's best model is **SVM rbf** — it is first among the tied models in the comparison table, and it is the only model with a measured cross-validation score: 5-fold CV mean **0.9278** (std 0.0163). KNN k = 5 has the highest ROC AUC, **0.9353**. The majority-class baseline is 0.5000, so the best model beats it by 0.3625. The final prediction demo gets **2 of 3** test samples right.

## 3. Gap

What is missing or limited in this work, stated from the notebook itself:

- **Binary only.** The task is No_DR vs DR. There is no severity grading (for example mild, moderate, severe, proliferative), so the model cannot say how advanced the disease is.
- **Small images, handcrafted features only.** Every image is downscaled to 64 × 64 and described by fixed HOG, histogram and statistics features. No features are learned from the images, and fine detail that only exists at full resolution is lost before modelling starts.
- **PCA discards information.** Reducing 381 features to 50 principal components keeps 87.44% of the variance, so 12.56% is dropped before any classifier sees the data.
- **One split, one CV run.** The headline test accuracy comes from a single 80/20 split (test n = 80), and 5-fold cross-validation was measured for the SVM only — the other four models have no CV score in `results_summary.csv`.
- **Train/test gap.** The SVM reaches 0.9655 on train and 0.8625 on test, a gap of 0.103, which the notebook's own rule (gap above 0.10) calls overfitting.
- **Tiny demo.** The final prediction demo checks only 3 samples, so 2 of 3 correct is a demonstration, not a measurement.

No external paper or benchmark is cited for the gap, because none was verified for this run. The gap above is drawn only from what the notebook does and does not do.

## 4. Innovation

What this notebook does that is new in its own terms — nothing here is a claim about the literature:

- **One fixed 381-feature recipe per image.** HOG texture (324 features, 9 orientations, 16 × 16 pixels per cell, 2 × 2 cells per block) + per-channel colour histograms (48 values) + 9 brightness/colour statistics. The recipe is applied identically to every image, so the comparison between models is a comparison of classifiers, not of different inputs.
- **Five classifiers on the identical split and the identical PCA space.** Logistic Regression, SVM rbf, Random Forest (300 trees), KNN k = 5 and XGBoost are trained on the same 319 training rows and tested on the same 80 test rows, with macro precision, recall, F1 and ROC AUC reported for each.
- **Explicit baselines and error accounting.** A majority-class dummy scores 0.5000 on the test set, so the 0.8625 headline is measured against a stated floor. Errors are broken down by class (class 0: 7 wrong of 40, error rate 0.175; class 1: 4 wrong of 40, error rate 0.100), and the learning curve and train/test gap are reported instead of hidden.
- **A checkable tie.** Three models land on exactly the same test accuracy (0.8625), the same macro precision (0.8646), recall (0.8625) and F1 (0.8623). The report states the tie instead of picking one model and presenting it as a sole winner, and separates the tie-break (SVM first in the table, with the only measured CV) from the ROC AUC ranking (KNN first at 0.9353).

## 5. Methodology

Step by step, as implemented in the notebook (34 code cells, run top to bottom, execution counts 1–34):

1. **Load the cached feature table.** `features.csv` is read directly: 400 rows × 382 columns (381 features + `label`). The last 9 feature columns are renamed to `r_mean, g_mean, b_mean, r_std, g_std, b_std, gray_mean, gray_std, sat_mean`.
2. **Inspect.** Shape, column names, dtypes, first rows, missing values, duplicates and descriptive statistics are printed.
3. **Clean.** 1 exact duplicate row is dropped: 400 rows → 399 rows (200 No_DR, 199 DR). Missing values are 0 before and after cleaning.
4. **Explore.** Mean image statistics by class, 8 sample images (4 per class), brightness and saturation histograms by class, boxplots of `gray_mean` and `sat_mean` by class, and correlations of every feature with the label.
5. **Check variance.** Features with standard deviation under 0.001: 38 of 381. Feature standard-deviation range: 0.0 to 6.6466.
6. **Split and transform.** Stratified 80/20 split, `random_state=42`: train (319, 381), test (80, 381). Train positive share 0.4984, test positive share 0.5000. `StandardScaler` fitted on train only, then PCA with 50 components fitted on train only (explained variance 0.8744).
7. **Train five models** on the 50 PCA components with a shared scoring helper (accuracy, macro precision, macro recall, macro F1, ROC AUC from probabilities or decision function):
   - Logistic Regression (`max_iter=1000`, `random_state=42`)
   - SVM rbf (`probability=True`, `random_state=42`)
   - Random Forest (`n_estimators=300`, `random_state=42`, `n_jobs=-1`)
   - KNN k = 5 (`n_neighbors=5`)
   - XGBoost (`eval_metric="logloss"`, `random_state=42`, `n_jobs=-1`)
8. **Compare, validate, diagnose.** The comparison table is sorted by test accuracy; the first row becomes `best_model` (SVM rbf). 5-fold stratified CV (shuffle, `random_state=42`) is run for that model only. Confusion matrix, per-class report, ROC curves, Random Forest PCA-component importances, train/test gap, majority-class dummy, learning curve (Logistic Regression, 3-fold CV), per-class errors and the 3-sample prediction demo follow.
9. **Save.** The comparison table is written to `results_summary.csv`.

Environment notes: Python 3.12, scikit-learn, XGBoost, scikit-image, Pillow, pandas, NumPy, matplotlib (Agg backend), seaborn. One `FutureWarning` about the deprecated `probability` parameter of `SVC` appears in stderr during the SVM fit and CV; it is a warning, not an error — the notebook has 0 error outputs.

## 6. Dataset

- **Content:** 400 retinal fundus images in PNG format, in two folders: `No_DR` (label 0) and `DR` (label 1).
- **Counts:** 200 No_DR + 200 DR before cleaning; 200 No_DR + 199 DR after dropping 1 duplicate (399 rows used for modelling).
- **File list:** 400 filenames with class and label are recorded in `file_list.csv` (200 No_DR, 200 DR).
- **Features per image:** 381, built from the 64 × 64 resized image:
  - HOG: 324 features (orientations 9, pixels per cell 16 × 16, cells per block 2 × 2)
  - Colour histograms: 48 values (16 bins × 3 RGB channels, density-normalised)
  - Image statistics: 9 values (R/G/B mean and standard deviation, grey mean and standard deviation, mean saturation from HSV)
- **Target balance:** exactly balanced before cleaning (0.5000 / 0.5000); majority-class baseline accuracy 0.5000.
- **Missing values:** 0 in all 382 columns. Exact duplicates: 1 row (share 0.0025).
- **Mean image statistics by class:**

| label | r_mean | g_mean | b_mean | r_std | g_std | b_std | gray_mean | gray_std | sat_mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 (No_DR) | 140.502 | 134.825 | 130.226 | 17.802 | 12.416 | 5.390 | 135.997 | 12.627 | 0.097 |
| 1 (DR) | 141.436 | 135.059 | 130.243 | 10.666 | 6.799 | 2.801 | 136.415 | 7.214 | 0.086 |

The means of the colour channels are nearly the same in both classes; the standard deviations differ sharply (for example `r_std` 17.802 vs 10.666), which is consistent with the negative correlations of the spread features with the label (see Section 7).

## 7. Results

### 7.1 Model comparison (test n = 80)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC AUC | CV score |
|---|---:|---:|---:|---:|---:|---:|
| SVM rbf | 0.8625 | 0.8646 | 0.8625 | 0.8623 | 0.9244 | 0.9278 |
| XGBoost | 0.8625 | 0.8646 | 0.8625 | 0.8623 | 0.9281 | — |
| KNN k = 5 | 0.8625 | 0.8646 | 0.8625 | 0.8623 | 0.9353 | — |
| Random Forest | 0.8500 | 0.8535 | 0.8500 | 0.8496 | 0.9178 | — |
| Logistic Regression | 0.8375 | 0.8377 | 0.8375 | 0.8375 | 0.9294 | — |

Exact values from `results_summary.csv`: SVM rbf precision 0.8645505971087366, recall 0.8625, F1 0.8623063683304647, ROC AUC 0.924375, CV 0.927827380952381; XGBoost ROC AUC 0.928125; KNN k = 5 ROC AUC 0.9353125; Random Forest precision 0.8535353535353536, recall 0.85, F1 0.849624060150376, ROC AUC 0.9178125; Logistic Regression precision 0.8377110694183865, recall 0.8375, F1 0.8374746054070948, ROC AUC 0.929375. The three tied models share identical precision, recall and F1 to full precision, not just to 4 decimals. CV was measured for SVM rbf only; the other four entries are empty in `results_summary.csv`, shown as — above.

![Test accuracy by model](figures/model_comparison.png)

![ROC AUC by model](figures/roc_auc_comparison.png)

### 7.2 Confusion matrix — SVM rbf (test n = 80, correct 69)

|  | Predicted 0 (No_DR) | Predicted 1 (DR) |
|---|---:|---:|
| **True 0 (No_DR)** | 33 | 7 |
| **True 1 (DR)** | 4 | 36 |

![Confusion matrix — SVM rbf](figures/confusion_matrix.png)

Per-class report for SVM rbf:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 (No_DR) | 0.8919 | 0.8250 | 0.8571 | 40 |
| 1 (DR) | 0.8372 | 0.9000 | 0.8675 | 40 |
| Macro avg | 0.8646 | 0.8625 | 0.8623 | 80 |
| Weighted avg | 0.8646 | 0.8625 | 0.8623 | 80 |

Accuracy 0.8625 on 80 test rows (69 correct, 11 wrong). DR recall (0.9000) is higher than No_DR recall (0.8250): the model misses fewer DR cases than healthy cases.

### 7.3 Errors by class — SVM rbf

| Class | n | Wrong | Error rate |
|---:|---:|---:|---:|
| 0 (No_DR) | 40 | 7 | 0.1750 |
| 1 (DR) | 40 | 4 | 0.1000 |

### 7.4 What the features say

Top 12 features by correlation with the label:

| Feature | Correlation |
|---|---:|
| f81 | 0.761 |
| f0 | 0.747 |
| f315 | 0.736 |
| f234 | 0.692 |
| f12 | -0.666 |
| f308 | -0.643 |
| f8 | 0.635 |
| f77 | -0.635 |
| f78 | -0.634 |
| f11 | -0.621 |
| f83 | 0.612 |
| f328 | -0.611 |

![Top 12 features by correlation with label](figures/top_features_correlation.png)

Correlation of the image statistics with the label: `r_mean` 0.123, `g_mean` 0.061, `b_mean` 0.005, `r_std` -0.537, `g_std` -0.556, `b_std` -0.570, `gray_mean` 0.095, `gray_std` -0.555, `sat_mean` -0.150. The strongest signals are HOG features (f81, f0, f315, f234) and the spread statistics, which are all negatively correlated with DR.

Mean of the top 5 correlated features by class:

| label | f81 | f0 | f315 | f234 | f12 |
|---:|---:|---:|---:|---:|---:|
| 0 (No_DR) | 0.100 | 0.108 | 0.107 | 0.078 | 0.254 |
| 1 (DR) | 0.242 | 0.259 | 0.248 | 0.205 | 0.139 |

PCA: 50 components keep 0.8744 of the variance. Cumulative explained variance for the first 10 components: 0.1785, 0.3016, 0.4048, 0.4682, 0.5097, 0.5428, 0.5699, 0.5895, 0.6090, 0.6271.

Random Forest top 15 PCA-component importances: PC1 0.2761, PC3 0.0764, PC4 0.0762, PC5 0.0664, PC2 0.0520, PC16 0.0289, PC6 0.0235, PC7 0.0164, PC28 0.0161, PC20 0.0159, PC22 0.0134, PC10 0.0131, PC19 0.0130, PC15 0.0128, PC23 0.0114. PC1 alone carries more than a quarter of the forest's importance.

## 8. Validation

- **Cross-validation (SVM rbf only):** 5-fold stratified CV, shuffle, `random_state=42`. Fold scores: 0.9219, 0.9531, 0.9219, 0.9375, 0.9048. Mean **0.9278**, std **0.0163**. No CV score was measured for Logistic Regression, Random Forest, KNN k = 5 or XGBoost — their CV entries in `results_summary.csv` are empty, so no CV comparison between models is possible from this run.

![SVM rbf 5-fold CV scores vs test accuracy](figures/cv_folds.png)

- **CV vs test:** CV mean 0.9278 against test accuracy 0.8625 — a gap of 0.0653. The CV estimate is more optimistic than the held-out test result, which is expected: the test set is a single small sample (n = 80) and the CV folds are drawn from the training set.
- **Train/test gap (SVM rbf):** train accuracy 0.9655, test accuracy 0.8625, gap **0.103**. The notebook's rule is: gap above 0.10 → overfitting; test below 0.60 → underfitting; otherwise balanced. Verdict from the notebook: **overfitting** — but only just above the 0.10 line, so the verdict is borderline rather than severe.
- **Learning curve (Logistic Regression, 3-fold CV):** training sizes 42, 84, 127, 169, 212; mean train accuracy 1.0000, 1.0000, 1.0000, 1.0000, 0.9937; mean validation accuracy 0.8747, 0.8810, 0.8903, 0.9060, 0.8997. Training accuracy stays near 1.0 while validation accuracy rises from 0.8747 to about 0.90 and then flattens — more training data helps a little, but the train/validation gap stays wide, which agrees with the overfitting verdict.

![Learning curve — Logistic Regression](figures/learning_curve.png)

- **Baseline check:** majority-class dummy test accuracy 0.5000 vs best model 0.8625 — a margin of 0.3625, so the result is well above the trivial baseline.
- **Over/underfit verdict:** **mild overfitting** for the SVM (train 0.9655 vs test 0.8625, gap 0.103, just over the notebook's 0.10 threshold; CV 0.9278 sits between the two). Not underfitting: test accuracy 0.8625 is far above 0.60 and far above the 0.5000 baseline.

## 9. Final Prediction Demo + Verdict

The last cell of the notebook predicts the first 3 test samples with the best model (SVM rbf):

| Sample | Predicted | True | Result |
|---:|---:|---:|---:|
| 0 | 0 | 1 | WRONG |
| 1 | 1 | 1 | CORRECT |
| 2 | 0 | 0 | CORRECT |

**Correct: 2 of 3.** The one miss is sample 0, a DR case (true 1) predicted as No_DR (0) — a false negative, the costlier error direction for a screening task, and the same direction as the confusion matrix shows (4 DR cases missed vs 7 No_DR cases misclassified the other way).

**Verdict:** the demo passes as a working end-to-end check — the trained model loads, predicts and is right on 2 of 3 samples — but 3 samples prove nothing about accuracy. The real measurement is the full test set: 69 of 80 correct (0.8625), with the tie, the CV and the overfitting note from Section 8.

## 10. Future Plan

1. **Measure CV for every model**, not just the SVM, so the tie at 0.8625 can be broken honestly instead of by table order.
2. **Reduce the train/test gap:** regularisation tuning for the SVM (C, gamma), fewer PCA components or PCA fitted with a variance target, and a repeated stratified split (or nested CV) instead of a single 80/20 split, so the 0.8625 headline gets an error bar.
3. **Use more of the image:** try 128 × 128 inputs, finer HOG cells, and colour/texture features that survive downscaling less destructively; compare against a learned-feature model on the same split.
4. **Fix the class errors separately:** class 0 error rate 0.175 vs class 1 error rate 0.100 — check whether the 7 missed No_DR cases share a visual pattern, and whether class weighting or a different decision threshold trades the errors in the safer direction (fewer missed DR cases).
5. **Go beyond binary:** if severity labels exist for these images, extend the task to multi-class grading and report per-stage recall.
6. **Larger demo:** replace the 3-sample demo with a fixed 20-sample demo drawn from the test set, reported with its own confusion counts.

## 11. References

No external papers are cited: none were verified for this run, and no paper claim is made anywhere in this report. The tools and libraries actually used in the notebook are:

- Python 3.12
- pandas, NumPy — data handling
- Pillow (PIL) — image loading and resizing
- scikit-image (`skimage.feature.hog`, `skimage.color.rgb2hsv`) — HOG features and HSV conversion
- scikit-learn — train/test split, StratifiedKFold, cross-validation, StandardScaler, PCA, Logistic Regression, SVC, Random Forest, KNN, DummyClassifier, metrics, learning curve
- XGBoost — XGBClassifier
- matplotlib (Agg backend), seaborn — plots

Dataset as used: 400 retinal fundus images (200 No_DR, 200 DR), PNG format, with the 381-feature table in `features.csv` and the 400-row file list in `file_list.csv`.

## 12. Reproducibility

- **Notebook:** `33-diabetic-retinopathy-97-82-github.ipynb` — 34 code cells, 0 markdown cells, 0 comments, execution counts 1–34, 0 error outputs. The last cell is the 3-sample prediction demo (2 of 3 correct).
- **Inputs:** the notebook reads the cached feature table `features.csv` (400 rows × 382 columns). It does not re-extract features from images when that file is present; the image-folder branch only runs if the file is missing.
- **Fixed seeds:** `random_state=42` for the split, PCA, Logistic Regression, SVM, Random Forest and XGBoost; `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` for CV; KNN is deterministic.
- **Split:** stratified 80/20 — train 319 rows, test 80 rows, test positive share 0.5000.
- **Outputs to check:** `results_summary.csv` (5 rows: model, test_accuracy, precision, recall, f1, roc_auc, cv_score — CV filled for SVM rbf only), plus the stored cell outputs quoted in Sections 7–9.
- **Figures:** the notebook was run with the matplotlib Agg backend, so its plot cells stored no image outputs. The six PNGs in `figures/` were drawn afterwards from the stored numeric outputs only — the numbers in `results_summary.csv` and the stored text outputs (model comparison, ROC AUC, confusion matrix [[33, 7], [4, 36]], CV folds, learning-curve values, top-12 correlations). No number in any figure comes from anywhere else.
  - `figures/model_comparison.png` — test accuracy by model
  - `figures/roc_auc_comparison.png` — ROC AUC by model
  - `figures/confusion_matrix.png` — SVM rbf confusion matrix
  - `figures/cv_folds.png` — SVM rbf 5-fold CV scores vs test accuracy
  - `figures/learning_curve.png` — Logistic Regression learning curve
  - `figures/top_features_correlation.png` — top 12 features by correlation with the label
- **Known warning:** one `FutureWarning` about the deprecated `probability` parameter of `SVC` appears in stderr when the SVM is fitted and during CV. It does not change any number; replacing `SVC(probability=True)` with a calibrated classifier would remove it in a future run.
