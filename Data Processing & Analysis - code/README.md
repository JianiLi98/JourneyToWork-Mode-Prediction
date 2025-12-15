# Journey to Work Travel Mode Prediction for Victoria Workforce
## Overview

This project investigates factors influencing main journey mode choice (categorised into Active, Private, Public) using the VISTA 2023–2024 dataset.

We performed:
- Data Preprocessing (cleaning, feature engineering, encoding)
- Correlation & Feature Selection (redundancy removal, Pearson, Cramér’s V, Mutual Information, ANOVA)
- Baseline Models (Zero-R) and Supervised Learning (Decision Trees with full features and Top-K selection, Logistic Regression).
- Unsupervised learning (pca) and Clustering.
- Visualisation and Evaluation (confusion matrices, feature importance, metrics)
## Methodology

1. **Data Preprocessing**
    - Merged person-level and journey-level datasets.
    - Removed duplicates and handled missing values.
    - Encoded categorical variables (ordinal, one-hot, multi-label binarization).
    - Standardized numerical features.

2. **Feature Selection**
    - Performed correlation analysis using Mutual Information, ANOVA F-value, and Chi-Square tests.
    - Selected top 19 demographic features most predictive of journey mode.

3. **Supervised Learning**
    - Implemented **Zero-R**, **Random Forest (RF)**, **Decision Tree (DT)**, and **Logistic Regression (LR)** classifiers.
    - Evaluated models using **Accuracy**, **Macro-F1**, and **Weighted-F1** scores.
    - RF achieved highest overall performance; DT and LR were fairer to minority classes.

4. **Clustering and Profiling**
    - Applied **robust scaling** and **PCA** for dimensionality reduction.
    - Used **Elbow Method** and **K-Means** clustering.
    - Identified three key worker profiles based on WFH patterns, occupation, income, and residential location.

Our code is reproducible and outputs CSV summaries and plots into model_outputs/.

---

## Key Findings

- **Top Predictors**: Age, income, WFH patterns, license possession, occupation, and geographic location.
- **Travel Patterns**:
    - Outer-suburb residents with high vehicle ownership tend to use **Private** transport.
    - Inner-city, younger workers with flexible occupations prefer **Active** or **Public** transport.
    - WFH frequency reduces reliance on commuting.
- **Policy Implications**:
    - Investment in suburban public transport and local employment hubs can reduce Private transport reliance.
    - Hybrid work arrangements can help mitigate peak-hour congestion.

---

## Code Structure
```
code/
├── preprocessing2.py              # Data cleaning + encoding
├── correlation analysis3.py       # Correlation & feature ranking
├── train_baseline_zeror.py        # Zero-R baseline model
├── train_decision_tree_model.py   # Decision Tree (all features)
├── train_dt_model_topk.py         # Decision Tree (Top-K features)
├── logreg_pipeline_numpy.py       # Logistic Regression baseline
├── task3.py                       # (Extra supervised/unsupervised task)
├── model_outputs/                 # Folder where outputs are saved
└── README.md                      # This file
```

## Data inputs
```
person_vista_2023_2024.csv
journey_to_work_vista_2023_2024.csv
```
These are the provided VISTA extracts. We use only the columns listed in preprocessing.py.

## How to Run and Expected Outputs
### 1. Preprocessing

Outputs:
- person_demographics_travelmode_clean.csv
- person_demographics_travelmode_encoded.csv
- encoding_codebook.json

### 2. Correlation Analysis

Outputs:
- feature_scores.csv
- topk_fused_score.png
- numeric_corr_kept.png

### 3. Baseline Zero-R

Outputs:
- baseline_zeror_confusion_matrix.png
- baseline_zeror_summary.csv

### 4. Decision Tree (all features)

Outputs:

- dt_confusion_matrix.png
- dt_feature_importance.csv
- dt_feature_importance_top20.png
- dt_tree_depth3.png
- dt_summary.csv

### 5. Decision Tree (Top-K features)
Run:
```
python train_DT_topk.py --k 10 # for top-10 selection
python train_DT_topk.py --k 20
```

Outputs:

- dt_topk{K}_confusion_matrix.png
- dt_topk{K}_feature_importance.csv
- dt_topk{K}_tree_depth3.png
- dt_topk{K}_summary.csv

### 6. Logistic Regression and Random Forest
To run for all-feature and top-k same as DT.
Outputs:
- lr_model_outputs/lr_summary.csv
- lr_model_outputs/lr_confusion_matrix_normalised.csv
- lr_model_outputs/lr_confusion_matrix.png