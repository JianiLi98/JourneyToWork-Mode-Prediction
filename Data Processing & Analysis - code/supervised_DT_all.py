# Decision Tree training on encoded dataset
# Input: person_journey_clean_encoded.csv


import pandas as pd
import numpy as np
from pathlib import Path
import json

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt


RANDOM_STATE = 42
TEST_SIZE = 0.20

ENC_FILE = Path("person_demographics_travelmode_encoded.csv")

# Target label - already 3 classes: "Private", "Public", "Active"
TARGET = "main_journey_mode_le"

# save all output to...
OUT_DIR = Path("dt_model_outputs1")
OUT_DIR.mkdir(exist_ok=True)


# ----------------- 1. Load data --------------------
df = pd.read_csv(ENC_FILE, low_memory=False)

if TARGET not in df.columns:
    raise ValueError(f"Target '{TARGET}' not found in {ENC_FILE}. "
                     "Make sure preprocessing2.py wrote the label-encoded target.")

#  build label y and features X
y = df[TARGET].astype(int)
X = df.drop(columns=[TARGET])


# ----------- build label_names ------------------
# Build human-readable class names to use everywhere to show classes
label_names = None
try:
    with open("encoding_codebook.json", "r", encoding="utf-8") as f:
        codebook = json.load(f)
    mapping = codebook["label"]["main_journey_mode_le"]["mapping"]  # e.g. {"Active":0,"Private":1,"Public":2}
    inv = {v: k for k, v in mapping.items()}                         # {0:"Active", 1:"Private", 2:"Public"}
    label_names = [inv[i] for i in sorted(inv)]                      # ["Active","Private","Public"]
except Exception:
    label_names = [str(c) for c in sorted(y.unique())]               # fallback to stringified ints



# ----------------- 2. Safety checks: leakage/IDs/numerics --------------------
# 2a. remove potential leakage columns
leaky_cols = [c for c in X.columns
              if c.startswith("mainmode_") or c.endswith("_mode") or c.startswith("leg_")]
if leaky_cols:
    X = X.drop(columns=leaky_cols, errors="ignore")
    print(f"Dropped leaky columns: {len(leaky_cols)}")

# 2b. drop identifiers (ensure model doesn’t see IDs)
id_cols = ["persid", "personid", "person_id",
           "hhid", "householdid", "household_id",
           "journeyid", "tripid", "jid", "id"]
X = X.drop(columns=[c for c in id_cols if c in X.columns], errors="ignore")

# 2c. keep only numeric columns; fill missing values (DT can’t take NaN)
#     (Encoded file should already be numeric; this enforces it.)
non_numeric_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
if non_numeric_cols:
    print("Non-numeric columns found (dropping for the model):", non_numeric_cols)
    X = X.drop(columns=non_numeric_cols, errors="ignore")
X = X.fillna(0)

# Sanity check: all numeric now
still_non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
assert len(still_non_numeric) == 0, f"Still have non-numeric columns: {still_non_numeric}"


"""We removed identifier columns (e.g., persid) and ensured all features were 
numeric (one-hot encoded) with no missing values before model fitting. Extremely 
rare classes were filtered so that stratified splitting and CV were feasible. 
We report Accuracy, Macro-F1, Weighted-F1 and a row-normalised confusion
 matrix on the held-out test set. """



# -------------------- 3. Split train/test --------------------
# split train 80% and test 20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)


# -------------------- 4) Build base DT --------------------
# buildt DT and chooses splits with entropy/IG
dt = DecisionTreeClassifier(
    criterion="entropy",       # use IG for splits
    class_weight="balanced",   # handle imbalanced classes
    random_state=RANDOM_STATE
)


# -------------------- 5) 5-fold CV hyperparameter tuning --------------------
# use 5-fold stratified CV to pick hyperparameters
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

param_grid = {
    "max_depth": [6, 10, 14],
    "min_samples_leaf": [1,5,10],
    "min_samples_split": [2, 5, 10],
    "max_features": [None, "sqrt"],
    "ccp_alpha": [0, 1e-4, 5e-4],
}

# Evaluate on multiple metrics; refit using weighted-F1 for imbalance
scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro",
    "f1_weighted": "f1_weighted"
}

search = GridSearchCV(
    estimator=dt,
    param_grid=param_grid,
    scoring=scoring,
    refit="f1_weighted",   # keep the model with best weighted-F1 in CV
    cv=cv,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train)

best_dt = search.best_estimator_
print("Best params:", search.best_params_)
print("CV best (weighted-F1):", round(search.best_score_, 4))


# -------------------- 6) Evaluate on the held-out test set --------------------
y_pred = best_dt.predict(X_test)

acc = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")

print("\nTEST metrics")
print("Accuracy    :", round(acc, 3))
print("Macro-F1    :", round(f1_macro, 3))
print("Weighted-F1 :", round(f1_weighted, 3))

# define labels (but here its numeric)
labels_in_order = sorted(y_train.unique())

print("\nClassification report:")
print(classification_report(
    y_test, y_pred,
    labels=labels_in_order,         # numeric order
    target_names=label_names,       # readable names in the same order
    digits=3
))


# -------------------- 7) Confusion matrix (row-normalised) --------------------
cm = confusion_matrix(y_test, y_pred, labels=labels_in_order, normalize="true")
cm_df = pd.DataFrame(cm, index=labels_in_order, columns=labels_in_order).round(3)
print("\nRow-normalised confusion matrix:")
print(cm_df)

# plot + save
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
fig, ax = plt.subplots(figsize=(7, 7))
disp.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
ax.set_title("DT Confusion Matrix (row-normalised)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(OUT_DIR / "dt_confusion_matrix.png", dpi=200)
plt.show()


# -------------------- 8) Feature importance (top-20) --------------------
importances = pd.Series(best_dt.feature_importances_, index=X.columns)
importances = importances.sort_values(ascending=False)

print("\nTop 20 features (tree split importances):")
print(importances.head(10))

# save csv
importances.to_csv(OUT_DIR / "dt_feature_importance.csv")

# plot top-20
top = importances.head(10)[::-1]  # reverse for horizontal bars (smallest at bottom)
plt.figure(figsize=(8, 6))
plt.barh(top.index, top.values)
plt.xlabel("Importance (split-based)")
plt.title("DT Feature Importance (Top 10)")
plt.tight_layout()
plt.savefig(OUT_DIR / "dt_feature_importance_top10.png", dpi=200)
plt.show()

# -------------------- 9) Small interpretable tree (depth≤3) --------------------
viz_dt = DecisionTreeClassifier(
    criterion="entropy",
    class_weight="balanced",
    random_state=RANDOM_STATE,
    max_depth=3  # keep it small for interpretation
)
viz_dt.fit(X_train, y_train)

# Bigger figure, high DPI for sharper text
plt.figure(figsize=(18, 10), dpi=150)

plot_tree(
    viz_dt,
    feature_names=list(X_train.columns),
    class_names=label_names,
    filled=True,
    rounded=True,
    proportion=True,
    fontsize=14,      # make text larger
    precision=2
)

plt.title("Decision Tree (max_depth=3) — Entropy/Information Gain", fontsize=18, pad=20)
plt.tight_layout()
plt.savefig(OUT_DIR / "dt_tree_depth3.png", dpi=300, bbox_inches="tight")
plt.show()


# -------------------- Save a compact summary row for Results table --------------------
pd.DataFrame([{
    "best_params": search.best_params_,
    "cv_refit_metric": "f1_weighted",
    "cv_best_score": search.best_score_,
    "test_acc": acc,
    "test_f1_macro": f1_macro,
    "test_f1_weighted": f1_weighted
}]).to_csv(OUT_DIR / "dt_summary.csv", index=False)

print("\nSaved outputs to:", OUT_DIR.resolve())