# IMDB Top 1000 Movies — Data Mining & Predictive Analytics Project

This repository contains a complete Data Mining & Machine Learning pipeline for analyzing and predicting IMDB scores and movie rating classes on the **Top 1000 IMDB Movies** dataset.

---

## 📁 Project Structure

```text
IMDB_ML_Analysis/
├── data/
│   └── top_1000.txt                    # Raw dataset (1000 movies)
├── scripts/
│   ├── imdb_analysis.R                 # Original R regression script
│   ├── imdb_analysis.py                # Part 1: Data cleaning & Linear Regression
│   ├── imdb_part2_pipeline.py          # Part 2: Full ML Pipeline (Regression & Classification)
│   └── serve_dashboard.py              # Localhost server script for HTML dashboard
├── outputs/
│   └── plots/                          # Saved plots & visual outputs (PNG format)
│       ├── actual_vs_predicted_model3.png
│       ├── classification_leaderboard.png
│       ├── confusion_matrix.png
│       ├── cross_validation.png
│       ├── feature_importance.png
│       ├── genre_vs_imdb.png
│       ├── imdb_score_distribution.png
│       ├── mae_comparison.png
│       ├── master_leaderboard.png
│       ├── regression_leaderboard.png
│       ├── rmse_comparison.png
│       └── roc_curves.png
├── dashboard.html                      # Interactive web dashboard
└── README.md                           # Documentation
```

---

## 🚀 Getting Started

### 1. Requirements
Ensure Python 3.8+ is installed with the following packages:
```bash
pip install pandas scikit-learn matplotlib seaborn numpy
```

### 2. Running the Dashboard
To start the interactive web dashboard on `localhost`:
```bash
python scripts/serve_dashboard.py
```
Open your browser and navigate to: [http://localhost:8080/dashboard.html](http://localhost:8080/dashboard.html)

### 3. Running Analysis Scripts Manually
- **Part 1 (Linear Regression Models)**:
  ```bash
  python scripts/imdb_analysis.py
  ```
- **Part 2 (Full ML Pipeline & Cross-Validation)**:
  ```bash
  python scripts/imdb_part2_pipeline.py
  ```

---

## 📊 Summary of Results

### 1. Regression (Target: IMDB Score)
| Model | RMSE | MAE | Status |
|---|---|---|---|
| **Lasso Regression** | **0.2442** | 0.1931 | 🏆 Best RMSE |
| **Random Forest Regressor** | 0.2447 | **0.1898** | 🏆 Best MAE |
| **Ridge Regression** | 0.2454 | 0.1946 | Regularized |
| **Linear (Numeric only)** | 0.2456 | 0.1929 | Baseline |
| **kNN Regressor (k=15)** | 0.2515 | 0.2002 | Distance-based |
| **Decision Tree Regressor** | 0.2547 | 0.1969 | Tree-based |

### 2. Classification (Target: IMDB Rating ≥ 8.0)
| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| **Decision Tree (depth=5)** | 58.0% | 0.503 | **0.717** | **0.591** (Best F1) |
| **Random Forest (depth=10)** | **64.0%** | **0.573** | 0.591 | 0.581 |
| **Logistic Regression** | **64.0%** | 0.575 | 0.575 | 0.575 |
| **kNN Classifier (k=11)** | 60.0% | 0.526 | 0.551 | 0.539 |

---

## 💡 Key Takeaways
1. **Critical Reception & Box Office Matter Most**: `Meta_score` (budget proxy) and `Gross` earnings are the strongest predictors of IMDB rating.
2. **Regularization Helps**: Lasso regression eliminates noisy one-hot features (minor genres/certificates), achieving the best RMSE.
3. **High Recall with Decision Trees**: The Decision Tree classifier achieves **71.7% Recall** on high-scoring movies (IMDB ≥ 8.0).
