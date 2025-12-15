# Use of baseline:
# We predict the training-set majority label for all instances. This ignores 
# features and reflects the class distribution. We use it to set a minimum 
# performance bar; models should exceed Zero-R, particularly on Macro-F1 to 
# show better minority-class performance.

import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
)
import matplotlib.pyplot as plt

RANDOM_STATE = 42
TEST_SIZE = 0.20
ENC_FILE = "person_demographics_travelmode_encoded.csv"
TARGET = "main_travel_method_le"

OUT_DIR = Path("zeror_model_outputs"); OUT_DIR.mkdir(exist_ok=True)

# 1) Load encoded data (same as DT)
df = pd.read_csv(ENC_FILE, low_memory=False)
y = df[TARGET].astype(str)
X = df.drop(columns=[TARGET])

# Drop leakage/IDs/non-numerics (same rules as DT)
leaky = [c for c in X.columns if c.startswith("mainmode_") or c.endswith("_mode") or c.startswith("leg_")]
if leaky:
    X = X.drop(columns=leaky)
id_cols = ["persid","personid","person_id","hhid","householdid","household_id","journeyid","tripid","jid","id"]
X = X.drop(columns=[c for c in id_cols if c in X.columns], errors="ignore")
nonnum = X.select_dtypes(exclude=["number"]).columns
if len(nonnum):
    X = X.drop(columns=nonnum)
X = X.fillna(0)

# 2) Stratified train/test split (match DT)
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)

# 3) Zero-R: predict the TRAIN majority class for every TEST row
majority_class = y_tr.value_counts().idxmax()
y_pred = np.full(shape=len(y_te), fill_value=majority_class, dtype=object)

# Metrics
acc  = accuracy_score(y_te, y_pred)
f1m  = f1_score(y_te, y_pred, average="macro")
f1w  = f1_score(y_te, y_pred, average="weighted")

print("\n=== Zero-R (majority class) ===")
print("Majority class (from TRAIN):", majority_class)
print(f"TEST  Acc={acc:.3f}  Macro-F1={f1m:.3f}  Weighted-F1={f1w:.3f}")

# classification report with zero_division=0 to avoid warnings
print(classification_report(y_te, y_pred, digits=3, zero_division=0))

# Per-class PRF if you want them:
prec, rec, f1, sup = precision_recall_fscore_support(
    y_te, y_pred, labels=sorted(y_tr.unique()), average=None, zero_division=0
)

# Confusion matrix (row-normalised)
labels_in_order = sorted(y_tr.unique())
cm = confusion_matrix(y_te, y_pred, labels=labels_in_order, normalize="true")
ConfusionMatrixDisplay(cm, display_labels=labels_in_order).plot(
    cmap="Blues", values_format=".2f", colorbar=False
)
plt.title("Zero-R Confusion Matrix (row-normalised)")
plt.tight_layout()
plt.savefig(OUT_DIR / "baseline_zeror_confusion_matrix.png", dpi=200)
plt.show()

# Save a tiny summary for your results table
pd.DataFrame([{
    "majority_class": majority_class,
    "test_acc": acc,
    "test_f1_macro": f1m,
    "test_f1_weighted": f1w
}]).to_csv(OUT_DIR / "baseline_zeror_summary.csv", index=False)

# (Optional) Show class proportions in TEST to explain the accuracy
print("\nTest class distribution (proportions):")
print(y_te.value_counts(normalize=True).round(3))
