# Diabetic Retinopathy Detection — Small Verified Run
## Complete Report
**Notebook:** `diabetic-retinopathy-97-82.ipynb` (42 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42
**What this run does:** the baseline is a DenseNet121 transfer-learning model trained on the full 3,664-image dataset, which needs a GPU and the full dataset. Neither is available here, so this run uses the documented small verified run instead: handcrafted features (HOG + colour histograms) + PCA + Logistic Regression / SVM on a stratified subsample of 400 images (200 No_DR, 200 DR). Everything in this report is measured on that subsample — the 97.82% figure is the two-class result from the baseline's own design (DenseNet121, DR vs No_DR), not a number this run measured, and it is not presented as verified here.
**No-markdown rebuild (2 December 2026, user rule):** the notebook is 42 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the best verified test accuracy is 0.8750 (SVM rbf, n=80).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Diabetic Retinopathy 224x224 Gaussian Filtered — 3,664 images in 5 grades (No_DR 1,805; Moderate 999; Mild 370; Proliferate_DR 295; Severe 193) |
| Subsample used here | **400 images**: 200 No_DR + 200 DR (DR = all four non-No_DR grades pooled, 50 per grade), drawn with seed 42 |
| Models | HOG + colour-histogram features → StandardScaler → PCA (50 components, fitted on train only) → Logistic Regression and SVM (rbf) |
| Split | 80/20 stratified, seed 42 → train 320 (160/160), test 80 (40/40) |
| Features | HOG on 64x64 grayscale (9 orientations, 16x16 cells, 324 features) + 16-bin colour histograms × 3 channels (48 features) = 372 features |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Local copy in this repo | `data/No_DR/` (200 images) and `data/DR/` (200 images) — the subsample only, 39 MB |
| Full dataset | 3,664 images, 454 MB zip (downloaded once as a single file; only the subsample was kept, the rest deleted) |
| Rows | **400 images** |
| Target | `label`: **No_DR (200, 50%)**, **DR (200, 50%)** — DR pools Mild, Moderate, Severe and Proliferate_DR |
| Duplicated filenames | 0 |
| Unreadable images | 0 |
| Train / test split | 80/20 stratified, seed 42 → train **320**, test **80** (test: 40 No_DR, 40 DR) |
| Image size | 224x224 RGB on disk; resized to 64x64 RGB for feature extraction |
| Pixel value range | 0–255 |
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data, so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Image list shape and columns | Shape, columns, dtypes | 400 images; feature matrix 400 × 372 |
| 2 | First 10 images | File table head | Mixed No_DR and DR files, ~100 KB each |
| 3 | Last 10 images | File table tail | Nothing unusual at the end of the list |
| 4 | File-size and feature statistics | `describe()` | Mean file size 97.8 KB; HOG features in 0–0.5 |
| 5 | Target balance | Counts, % and pie chart | 200 No_DR (50%) vs 200 DR (50%) |
| 6 | Missing values | Missing paths/labels, unreadable images | 0 missing, 0 unreadable |
| 7 | Duplicates | Duplicated filepaths/filenames | 0 duplicates |
| 8 | Sample images | 12-image montage | Retinal fundus photos, Gaussian-filtered, dark with visible vessels |
| 9 | Mean image by class | Mean image per class | Both mean images look similar — a dark disc with a bright centre |
| 10 | Std image by class | Std image per class | Variation is concentrated in the centre of the image |
| 11 | Channel means by class | Mean R/G/B per class | Nearly identical: R 140.5 vs 141.5, G 134.8 vs 135.1, B 130.2 vs 130.2 |
| 12 | Brightness by class | Distributions + table | DR mean 135.59 vs No_DR 135.18 — brightness does not separate the classes |
| 13 | Red channel histogram | Histograms by class | Red distributions overlap almost completely |
| 14 | Green channel histogram | Histograms by class | Green distributions overlap almost completely |
| 15 | Blue channel histogram | Histograms by class | Blue distributions overlap almost completely |
| 16 | Image dimensions | Resized shape, pixel range | All resized to 64x64 RGB; pixels 0–255 |
| 17 | File size by class | Distributions + table | DR mean 101.3 KB vs No_DR 94.3 KB |
| 18 | HOG feature statistics | `describe()` of 324 HOG features | HOG values 0–0.5, mostly near 0 |
| 19 | Colour histogram statistics | `describe()` of 48 histogram features | Histogram densities peak in mid bins |
| 20 | PCA variance | Cumulative explained variance | PC1 17.3%, first 5 components 50.5%, first 50 components 86.3% |
| 21 | PCA scatter | First 2 components by class | Two overlapping clouds; PC1/PC2 alone do not separate the classes |
| 22 | Mean HOG vector by class | Line chart | Mean HOG curves differ clearly between classes at several indices |
| 23 | Mean colour histogram by class | Line charts per channel | Colour histograms are nearly identical between classes |
| 24 | Brightness vs contrast | Scatter by class | DR images cluster at lower contrast; No_DR spreads wider |
| 25 | Feature correlation with label | Top 15 ranked | hog_81 (0.756), hog_0 (0.745), hog_315 (0.741) — HOG carries the signal |
| 26 | Split counts | Train/test counts | Train 320 (160/160), test 80 (40/40) |
| 27 | Brightness percentiles | Quantiles by class | Medians nearly equal (DR 135.5 vs No_DR 135.9) |
| 28 | Edge density by class | Mean gradient magnitude | DR mean 3.06 vs No_DR 5.84 — DR images are much smoother (fewer edges) |
| 29 | Saturation and value by class | HSV statistics | Saturation DR 0.086 vs No_DR 0.097; value ~0.558 both |
| 30 | Dataset overview | Summary table | 400 images, 372 features, mean brightness 135.39, mean file size 97.8 KB |
**Main EDA conclusions:** colour does not separate the classes at all — channel means, brightness, and colour histograms are nearly identical for DR and No_DR. The signal is in texture: HOG features correlate with the label up to 0.76, and edge density differs sharply (DR 3.06 vs No_DR 5.84), i.e. the Gaussian-filtered DR images are smoother and have fewer strong edges. That is why the HOG-based models work while a colour-only model would not.
---
## 4. Models
| Step | Settings (small verified run) |
|---|---|
| Images | Resized to 64x64 RGB on load |
| Features | HOG (grayscale, 9 orientations, 16x16 pixels per cell, 2x2 cells per block) + 16-bin colour histograms per channel |
| Scaling | `StandardScaler` fitted on the training set |
| Dimensionality | `PCA(n_components=50, random_state=42)` fitted on the training set only (50 components explain 86.3% of the variance) |
| Logistic Regression | `LogisticRegression(max_iter=1000, random_state=42)` on the 50 PCA components |
| SVM | `SVC(kernel="rbf", random_state=42)` on the 50 PCA components |
| Split | 80/20 stratified, `random_state=42` → train 320, test 80 |
| Deep learning | Not run — no GPU here. The baseline's DenseNet121 model is not part of this run. |
---
## 5. Results accuracy
"Verified" column is what this project measured by running the code on the 400-image subsample (test set n=80, seed 42). **The best verified test accuracy is 0.8750 (SVM rbf, 70/80).** The majority-class dummy baseline is 0.5000 (the subsample is balanced).
| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **SVM (rbf)** | **0.8750** | 0.8750 | 0.8750 | 0.8750 | 0.9306 |
| Logistic Regression | 0.8250 | 0.8258 | 0.8250 | 0.8249 | 0.9231 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, SVM rbf (test set, n=80):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No_DR | 0.875 | 0.875 | 0.875 | 40 |
| DR | 0.875 | 0.875 | 0.875 | 40 |
Full table: `outputs/tables/classification_report.csv`.
The SVM beats Logistic Regression by 5 points (0.8750 vs 0.8250). Both classes score identically (0.875 each way), so the model is not favouring either class. These numbers are for the 400-image subsample with handcrafted features — they are not the baseline's DenseNet121 numbers and are not presented as such.
---
## 6. Model validation
### 6.1 5-fold cross-validation (on the training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `cross_val_score` on the training set (n=320), full pipeline (scaler + PCA + model) refit per fold. Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| LogReg accuracy | 0.8906 | 0.8750 | 0.9219 | 0.8906 | 0.9063 |
| SVM accuracy | 0.9063 | 0.9375 | 0.9375 | 0.9531 | 0.9219 |
**LogReg mean 0.8969, std 0.0159. SVM mean 0.9313, std 0.0159.** The CV means are higher than the test accuracies (0.8250 and 0.8750), which is expected with a small test set of 80 images — one image is 1.25 points, so the test numbers carry roughly ±4 points of noise.
### 6.2 Confusion matrix (SVM rbf, test set, n=80; rows = true, columns = predicted)
| | Predicted No_DR | Predicted DR |
|---|---|---|
| **True No_DR** | **35** | 5 |
| **True DR** | 5 | **35** |
Chart: `outputs/figures/confusion_matrix_svm_rbf.png`.
Errors are perfectly symmetric: 5 No_DR images called DR and 5 DR images called No_DR.
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| SVM (rbf) | **0.9306** |
| Logistic Regression | 0.9231 |
Chart: `outputs/figures/roc_curve.png`. Both models rank images well above chance (0.5).
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average precision/recall/F1 for the SVM are all 0.8750.
### 6.5 Most correlated features (HOG)
Full table: `outputs/tables/eda25_feature_target_corr.csv`.
Chart: `outputs/figures/eda25_feature_target_corr.png`.
| Rank | Feature | Correlation with label |
|---|---|---|
| 1 | hog_81 | 0.756 |
| 2 | hog_0 | 0.745 |
| 3 | hog_315 | 0.741 |
| 4 | hog_234 | 0.701 |
| 5 | hog_77 | −0.661 |
The top 15 correlated features are all HOG features; the strongest colour-histogram feature (hist_ch0_bin4, −0.612) ranks 12th. Texture, not colour, drives the classification.
### 6.6 Learning curve (SVM rbf, accuracy, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training accuracy | Validation accuracy |
|---|---|---|
| 99 | 0.9731 | 0.9063 |
| 156 | 0.9765 | 0.9188 |
| 213 | 0.9703 | 0.9219 |
Validation accuracy rises slowly with more data (0.9063 → 0.9219) while training accuracy stays near 0.97 — the model is slightly overfitting and more labelled images would help a little. (The 42-example row could not be computed: PCA with 50 components needs at least 50 training images.)
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (120 dpi); tables are CSV.
### Figures — `outputs/figures/` (24 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Label pie chart (200 vs 200) |
| `eda08_sample_images.png` | 12-image sample montage |
| `eda09_mean_image_by_class.png` | Mean image per class |
| `eda10_std_image_by_class.png` | Std image per class |
| `eda11_channel_means.png` | Mean channel values by class |
| `eda12_brightness.png` | Brightness distribution by class |
| `eda13_red_hist.png` | Red channel histogram by class |
| `eda14_green_hist.png` | Green channel histogram by class |
| `eda15_blue_hist.png` | Blue channel histogram by class |
| `eda17_file_size.png` | File size (KB) by class |
| `eda20_pca_variance.png` | PCA cumulative explained variance |
| `eda21_pca_scatter.png` | PCA scatter (first 2 components) |
| `eda22_mean_hog.png` | Mean HOG vector by class |
| `eda23_mean_colour_hist.png` | Mean colour histogram by class |
| `eda24_brightness_vs_contrast.png` | Brightness vs contrast by class |
| `eda25_feature_target_corr.png` | Top 15 features by correlation with label |
| `eda27_brightness_box.png` | Brightness boxplot by class |
| `eda28_edge_density.png` | Edge density by class |
| `eda29_hsv.png` | Saturation and value by class |
| `eda30_final_counts.png` | Final image counts by class |
| `confusion_matrix_logistic_regression.png` | Confusion matrix, Logistic Regression (test set, n=80) |
| `confusion_matrix_svm_rbf.png` | Confusion matrix, SVM rbf (test set, n=80) |
| `roc_curve.png` | ROC curves, both models |
| `learning_curve.png` | Learning curve, SVM rbf (accuracy) |
### Tables — `outputs/tables/` (25 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | File-size statistics |
| `target_distribution.csv` | Label counts and percentages |
| `missing_zero_counts.csv` | Missing paths/labels, unreadable images |
| `eda01_file_list.csv` | Image file list (path, label, size) |
| `eda07_duplicates.csv` | Duplicated filepaths/filenames |
| `eda11_channel_means.csv` | Mean R/G/B per class |
| `eda12_brightness_by_class.csv` | Brightness statistics by class |
| `eda16_image_dimensions.csv` | Resized dimensions and pixel range |
| `eda17_file_size_by_class.csv` | File-size statistics by class |
| `eda18_hog_stats.csv` | HOG feature statistics |
| `eda19_colour_hist_stats.csv` | Colour-histogram feature statistics |
| `eda20_pca_variance.csv` | PCA explained variance per component |
| `eda25_feature_target_corr.csv` | Top 15 features by correlation with label |
| `eda26_split_counts.csv` | Train/test counts |
| `eda27_brightness_percentiles.csv` | Brightness quantiles by class |
| `eda28_edge_density.csv` | Edge-density statistics by class |
| `eda29_hsv_stats.csv` | Saturation/value statistics by class |
| `eda30_dataset_overview.csv` | Dataset overview |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — both models |
| `cv_table.csv` | 5-fold CV accuracy per fold (train set) |
| `classification_report.csv` | Precision, recall, F1 per class (SVM) |
| `learning_curve.csv` | Training / validation accuracy by training-set size |
| `roc_auc.csv` | ROC-AUC per model |
| `confusion_matrix.csv` | Confusion matrix counts (SVM) |
| `dummy_baseline.csv` | Majority-class dummy accuracy |
### Other files in this folder
| File | Content |
|---|---|
| `diabetic-retinopathy-97-82.ipynb` | **The new notebook** — 42 code cells, 0 markdown cells, executed, no errors |
| `data/No_DR/` | 200 No_DR images (subsample) |
| `data/DR/` | 200 DR images (subsample) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Small subsample.** Only 400 of the 3,664 images are used (200 per class). The test set has 80 images, so one image is worth 1.25 points — the 0.8750 test accuracy carries roughly ±4 points of noise, and the 5-fold CV means (LogReg 0.8969, SVM 0.9313) are the more stable estimates.
2. **Handcrafted features, not deep learning.** HOG + colour histograms cannot match a DenseNet121 transfer-learning model on the full dataset. The 0.8750 here is a small-run number, not the baseline's number.
3. **Binary labels only.** The five DR grades are pooled into DR vs No_DR. The model cannot grade severity, and the baseline's own finding — that grade prediction is much harder than DR detection — is not tested here.
4. **Single 80/20 split.** All headline numbers come from one stratified split (seed 42). The CV means agree in direction but sit above the test numbers, which reflects test-set noise.
5. **No clinical use.** This is a learning / portfolio notebook. It must not be used to screen or diagnose diabetic retinopathy.
6. **Preprocessing.** Images are resized to 64x64 for features; fine vessel detail visible at 224x224 is lost, which likely costs accuracy.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 33-diabetic-retinopathy-97-82
# 2. Use the project Python environment (scikit-image, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
diabetic-retinopathy-97-82.ipynb \
--output diabetic-retinopathy-97-82.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads the images in `data/No_DR/` and `data/DR/` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is about 8 minutes on a shared VM (HOG extraction on 400 images is the slowest part).
---
