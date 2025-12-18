# Wine Quality Prediction with Classic ML

This project trains classic machine learning models (Linear Regression, k-NN, Decision Trees) on the UCI Wine Quality dataset. The goal is to build clean baselines, understand model behavior, and evaluate performance on a noisy, subjective target.

**Dataset:** 6,497 wines with 11 physicochemical features + wine type
**Best Result:** k-NN (k=3) achieves 0.53 MAE with 5-fold cross-validation

---

## Setup

```bash
source venv/bin/activate
pip install -r requirements-lock.txt
python src/run_experiment.py
```

This trains all models with cross-validation, generates diagnostic plots in `reports/figures/`, and saves metrics to `reports/metrics/`.

---

## Project Structure

```
.
├── data/raw/
│   ├── winequality-red.csv
│   └── winequality-white.csv
├── src/
│   ├── config.py          # paths, hyperparameters, CV settings
│   ├── data_io.py         # data loading and splitting
│   ├── preprocess.py      # feature scaling and encoding
│   ├── models.py          # model training functions
│   ├── evaluate.py        # metrics and plotting
│   └── run_experiment.py  # main pipeline
├── reports/
│   ├── figures/           # diagnostic plots
│   └── metrics/           # results CSVs
└── requirements-lock.txt  # pinned dependencies
```

---

## Methodology

**Data**
Combined red and white wine datasets from UCI. 11 numeric features (acidity, sugar, alcohol, etc.) plus wine type. Quality scores range from 3-9, assigned by human tasters. Also created a binary target: high quality if score ≥ 7.

**Preprocessing**
StandardScaler for numeric features, one-hot encoding for wine type. Single ColumnTransformer fit on training data only. 80/20 train/validation split.

**Models**

Regression:
- Linear Regression
- k-NN Regressor (k = 3, 5, 11, 21)
- Decision Tree (max depth 6, min samples per leaf 5)

Classification:
- Logistic Regression
- k-NN Classifier (k = 3, 5, 11, 21)
- Decision Tree (max depth 6, min samples per leaf 5)

**Evaluation**
5-fold cross-validation for all regression models. MAE is the primary metric since quality labels are subjective and noisy.

---

## Results

**Regression (MAE, lower is better)**

| Model | Validation MAE | CV MAE (5-fold) |
|-------|----------------|-----------------|
| k-NN (k=3) | 0.51 | 0.53 ± 0.01 |
| Linear Regression | 0.57 | 0.57 ± 0.01 |
| Decision Tree | 0.57 | 0.58 ± 0.01 |

**Classification (quality ≥ 7)**

| Model | F1 | Precision | Recall |
|-------|-----|-----------|--------|
| k-NN (k=3) | 0.54 | 0.60 | 0.49 |
| Logistic Regression | 0.38 | 0.63 | 0.27 |
| Decision Tree | 0.47 | 0.58 | 0.40 |

All models perform best in the mid-range (quality 5-7) and struggle with extreme scores. The ~0.53 MAE ceiling is consistent across cross-validation folds, indicating it reflects data limitations rather than poor modeling.

---

## Outputs

The pipeline generates diagnostic plots for each model:
- Predicted vs actual scatter plots
- Residual distributions and residual vs predicted plots
- Feature distributions across quality scores
- Confusion matrices for classification
- Coefficient plots for logistic regression

All saved to `reports/figures/` with descriptive filenames.

---

## Dependencies

Python 3.13 with scikit-learn, pandas, numpy, matplotlib, seaborn. See `requirements-lock.txt` for exact versions.
